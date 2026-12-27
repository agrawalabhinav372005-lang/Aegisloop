"""Phase 4.3 matched, frozen development-validation evaluation."""

import csv
import platform
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.special import logsumexp, ndtr, ndtri, softmax, xlogy
from scipy.stats import norm

from aegisloop import baselines, complementarity as phase, gate_freeze as freeze
from aegisloop.calibration import GaussianBaseline
from aegisloop.complementarity_results import rolling, score_row
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.gaussian import gaussian_scores, interval_scores
from aegisloop.mixture import GaussianPair
from aegisloop.mlp_screen import digest, read, save
from aegisloop.model_ready import ClientScaler, gate_features
from aegisloop.run_logging import create_run_dir
from aegisloop.torch_mixture import TorchGaussianPair
from aegisloop.windows import write_table

CONFIG = Path("configs/gate_evaluation.json")
PROTOCOL_SHA = "49e7460e291701f1a0814de502fb654e4c16c2f63823d6ec748a14c7e67993c3"
NAIVE = Path("runs/baseline-calibration-20261217T160337Z-ff3848d2a450422cb512157272d5b7ee")
STATIC = {"ridge": 1., "mlp": 0., "uniform": .5}
HISTORICAL = {"ridge": "ridge", "mlp": "mlp", "uniform": "uniform", "phase34_constant": "constant"}
METRICS = ("crps_z", "nll_z", "normalized_MAE", "normalized_RMSE", "normalized_bias",
           "picp50", "picp90", "width50_z", "width90_z")


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def check_alignment(t, origins, reference_t, reference_origins):
    """Require identical ordered rows instead of intersecting available timestamps."""
    if (len(t) != freeze.COUNT or not np.array_equal(t, reference_t)
            or not np.array_equal(origins, reference_origins) or np.any(t - origins != phase.STEP)
            or np.any(np.diff(t) != phase.STEP)):
        raise ValueError("Forecast alignment mismatch")


def constant_weights(plan: dict) -> dict:
    """Use the accepted fitted weights from their original records."""
    training = table(freeze.TRAINING_RUN / "baseline_scores.csv")
    static = table(phase.ACCEPTED_RUN / "constant_weights.csv")
    frozen = read(phase.ACCEPTED_RUN / "frozen.json")
    result = {}
    for c in plan["clients"]:
        inner = [r for r in training if r["client"] == c and r["partition"] == "train" and r["model"] == "constant"]
        full = [r for r in static if r["client"] == c]
        if (len(inner) != 1 or len(full) != 1 or int(inner[0]["count"]) != 1667
                or int(full[0]["count"]) != 2381):
            raise ValueError("Invalid constant comparator fitting record")
        w1, w2 = float(inner[0]["ridge_weight"]), float(full[0]["ridge_weight"])
        if (w1 != plan["inner_constant"][c] or w2 != plan["phase34_constant"][c]
                or w2 != frozen[c]["ridge_weight"] or float(full[0]["mlp_weight"]) != 1 - w2):
            raise ValueError("Constant weight mismatch")
        result[c] = dict(**STATIC, inner_constant=w1, phase34_constant=w2)
    return result


def _issue(out, client, frozen, weights, scaler, info):
    """Issue the additional forecasts using completed histories only."""
    archive = phase.SOURCE / info["artifact"]["path"]
    t, origins, x = [phase.bounded(archive, key, *freeze.BOUNDS)
                     for key in ("target_timestamps", "forecast_origins", "X_raw")]
    check_alignment(t, origins, frozen["target_timestamps"], frozen["forecast_origins"])
    if (not np.array_equal(gate_features(scaler.normalize(x)).astype("float32"), frozen["gate_features"])
            or not np.array_equal(x[:, -1] == 0, frozen["last_zero"])
            or not np.array_equal((x[:, -6:] == 0).all(1), frozen["last_six_zero"])):
        raise ValueError("History alignment mismatch")
    data = dict(client=client, target_timestamps=t, forecast_origins=origins)
    means, scales = frozen["means_z"], frozen["scales_z"]
    for name, w in weights.items():
        pair = GaussianPair(means, scales, [w, 1-w])
        mean, var = pair.moments()
        data[name+"_mean_z"] = mean
        data[name+"_variance_z"] = var
        data[name+"_quantiles_z"] = np.column_stack([pair.quantile(p) for p in freeze.PROBABILITIES])
    ridge = read(phase.RIDGE / f"{client}_gaussian.json")
    references = {}
    for name in baselines.MODELS:
        reference = ridge["baseline_sources"][name]
        path = NAIVE / f"{client}_{name}.json"
        if fingerprint(path, PAYLOAD_LIMIT) != reference:
            raise ValueError("Naive calibration fingerprint mismatch")
        baseline = GaussianBaseline.load(path)
        record = read(path)
        if ((baseline.client_id, baseline.baseline_id) != (client, name)
                or record["manifest"] != ridge["manifest"] or record["archive"] != info["artifact"]
                or record["training_sd_kw"] != scaler.sd or record["lookback_hours"] != 48
                or record["horizon_hours"] != 1):
            raise ValueError("Naive baseline identity mismatch")
        mean_kw, sd_kw = baseline.predict(x)
        mu, sigma = scaler.normalize(mean_kw), sd_kw / scaler.sd
        data[name+"_mean_z"] = mu
        data[name+"_sd_z"] = sigma
        data[name+"_quantiles_z"] = mu[:, None] + sigma[:, None] * ndtri(freeze.PROBABILITIES)
        references[str(path)] = reference["sha256"]
    np.savez_compressed(out / f"{client}_comparators.npz", **data)
    return references


def _scores(name, z, frozen, comparators, weights):
    """Score original issued distributions and reconcile independent numerical paths."""
    m, sd = frozen["means_z"], frozen["scales_z"]
    if name in baselines.MODELS:
        mu, sigma = comparators[name+"_mean_z"], comparators[name+"_sd_z"]
        q = comparators[name+"_quantiles_z"]
        nll, crps = gaussian_scores(z, mu, sigma)
        _close(nll, -norm.logpdf(z, mu, sigma))
        _close(ndtr((q-mu[:, None])/sigma[:, None]), np.broadcast_to(freeze.PROBABILITIES, q.shape))
        return mu, q, nll, crps
    if name == "dynamic":
        mu, var, q = frozen["mean_z"], frozen["variance_z"], frozen["quantiles_z"]
        w = frozen["weights"]
        _close(w, softmax(frozen["logits"], axis=1))
        pair = TorchGaussianPair(*(torch.from_numpy(frozen[k]) for k in ("means_z", "scales_z", "logits")))
        nll, crps = [v.numpy() for v in pair.scores(torch.from_numpy(z))]
        # The reference accepts one shared weight vector per call.
        reference = np.array([GaussianPair(a[None], b[None], p).scores(np.array([y]))
                              for a,b,p,y in zip(m,sd,w,z)])[:, :, 0]
        _close(nll, reference[:, 0])
        _close(crps, reference[:, 1])
    else:
        mu, var, q = [comparators[name+"_"+key] for key in ("mean_z","variance_z","quantiles_z")]
        weight = weights[name]
        w = np.broadcast_to([weight, 1-weight], m.shape)
        pair = GaussianPair(m, sd, [weight, 1-weight])
        nll, crps = pair.scores(z)
        if name in phase.ORDER:
            j = phase.ORDER.index(name)
            ref_nll, ref_crps = gaussian_scores(z, m[:, j], sd[:, j])
            _close(nll, ref_nll)
            _close(crps, ref_crps)
    _close(mu, np.sum(w*m, axis=1))
    _close(var, np.sum(w*(m*m + sd*sd), axis=1) - mu*mu)
    with np.errstate(divide="ignore"):
        _close(nll, -logsumexp(np.log(w) + norm.logpdf(z[:, None], m, sd), axis=1))
    cdf = np.sum(w[:, :, None]*ndtr((q[:, None, :] - m[:, :, None])/sd[:, :, None]), axis=1)
    _close(cdf, np.broadcast_to(freeze.PROBABILITIES, q.shape))
    return mu, q, nll, crps


def _intervals(q):
    return {50: (q[:, 1], q[:, 2]), 90: (q[:, 0], q[:, 3])}


def _health(weights):
    ridge = weights[:, 0]
    entropy = -xlogy(weights, weights).sum(axis=1)
    saturated = weights.max(axis=1) >= .99
    result = dict(count=len(ridge), entropy=entropy.mean(), saturated=int(saturated.sum()),
                  saturation=saturated.mean(), ridge_majority=int((ridge > .5).sum()),
                  mlp_majority=int((ridge < .5).sum()), ties=int((ridge == .5).sum()))
    for name, values in zip(phase.ORDER, weights.T):
        result[name+"_mean"] = values.mean()
        result[name+"_sd"] = values.std()
        for p in (0, 5, 25, 50, 75, 95, 100):
            result[f"{name}_p{p}"] = np.percentile(values, p)
    return result


def _groups(client, frozen, raw):
    w = frozen["weights"]
    sat = w.max(axis=1) >= .99
    masks = dict(ridge_majority=w[:,0]>.5, mlp_majority=w[:,0]<.5, equal=w[:,0]==.5,
                 saturated=sat, below_saturation=~sat)
    if client == "MT_131":
        zero = frozen["last_zero"]
        masks.update(last_zero=zero, last_positive=~zero, last_six_zero=frozen["last_six_zero"],
                     retrospective_restart=zero & (raw > 0))
    return masks


def _evaluate_client(out, plan, client, raw, scaler, frozen, weights, tables):
    from aegisloop.gate_evaluation_figures import plot_client
    t, origins = frozen["target_timestamps"], frozen["forecast_origins"]
    z = scaler.normalize(raw)
    if z.shape != (freeze.COUNT,) or not np.isfinite(z).all():
        raise ValueError("Invalid authorized targets")
    _close(scaler.inverse_mean(frozen["means_z"]), frozen["means_kw"])
    _close(scaler.inverse_sd(frozen["scales_z"]), frozen["scales_kw"])
    _close(scaler.inverse_mean(frozen["mean_z"]), frozen["mean_kw"])
    _close(scaler.inverse_variance(frozen["variance_z"]), frozen["variance_kw2"])
    _close(scaler.inverse_mean(frozen["quantiles_z"]), frozen["quantiles_kw"])
    w = frozen["weights"]
    tables["gate_health"].append(dict(client=client, **_health(w)))
    masks = _groups(client, frozen, raw)
    results, curves = {}, {}
    with np.load(out / f"{client}_comparators.npz", allow_pickle=False) as comp:
        check_alignment(t, origins, comp["target_timestamps"], comp["forecast_origins"])
        if comp["client"].item() != client:
            raise ValueError("Comparator client mismatch")
        for name in plan["methods"]:
            mu, q, nll, crps = _scores(name, z, frozen, comp, weights)
            mean, bounds = scaler.inverse_mean(mu), scaler.inverse_mean(q)
            intervals = _intervals(bounds)
            stats = score_row(raw, mean, nll, crps, intervals, scaler)
            for level, interval in intervals.items():
                coverage, width = interval_scores(raw, *interval)
                _close([coverage, width], [stats[f"picp{level}"], stats[f"width{level}_kw"]])
            results[name] = stats
            tables["client_metrics"].append(dict(client=client, model=name, **stats))
            for label, mask in masks.items():
                group = dict(client=client, model=name, group=label, count=int(mask.sum()))
                if mask.any():
                    group.update(score_row(raw[mask], mean[mask], nll[mask], crps[mask],
                                           _intervals(bounds[mask]), scaler))
                    group.update(ridge_share=w[mask,0].mean())
                tables["conditional_metrics"].append(group)
            curve, counts = rolling(t, crps)
            curves[name] = curve
            for i, stamp in enumerate(t):
                tables["scores"].append(dict(client=client, model=name, forecast_origin=str(origins[i]),
                    target_timestamp=str(stamp), actual_kw=raw[i], mean_kw=mean[i], crps_z=crps[i],
                    nll_z=nll[i], ridge_share=w[i,0] if name=="dynamic" else weights.get(name, ""),
                    lower50_kw=bounds[i,1], upper50_kw=bounds[i,2], lower90_kw=bounds[i,0], upper90_kw=bounds[i,3],
                    rolling_crps_z=curve[i], rolling_count=counts[i]))
    plot_client(out, client, raw, frozen, results, curves, counts)


def aggregate(rows, clients, methods):
    """Macro mean of client metrics, rejecting missing and duplicate pairs."""
    if len(rows) != len(clients)*len(methods) or {(r["client"],r["model"]) for r in rows} != {
            (client, name) for client in clients for name in methods}:
        raise ValueError("Incomplete comparison")
    output = []
    for scope, included in (("all", clients), ("excluding_MT_131", [c for c in clients if c != "MT_131"])):
        for name in methods:
            group = [r for r in rows if r["client"] in included and r["model"] == name]
            output.append(dict(scope=scope, model=name, clients=len(group),
                               **{k: np.mean([r[k] for r in group]) for k in METRICS}))
    return output


def differences(rows, macro):
    comparisons = []
    for scope, records in (("client", rows), ("macro", macro)):
        dim = "client" if scope == "client" else "scope"
        dynamic = {r[dim]: r for r in records if r["model"] == "dynamic"}
        for base in records:
            if base["model"] == "dynamic":
                continue
            gate = dynamic[base[dim]]
            delta = gate["crps_z"] - base["crps_z"]
            comparisons.append(dict(scope=base[dim], comparator=base["model"], delta_crps_z=delta,
                                    relative_crps_pct=100*delta/base["crps_z"] if base["crps_z"] else None,
                                    delta_nll_z=gate["nll_z"]-base["nll_z"],
                                    contribution_to_macro=delta/4 if scope == "client" else None))
    return comparisons


def reconcile(rows, macro, history):
    """Compare all shared metrics with full-precision Phase 3.4 records."""
    checks = []
    for r in rows + [m for m in macro if m["scope"] == "all"]:
        name = HISTORICAL.get(r["model"])
        if name is None:
            continue
        matches = [h for h in history if h["partition"] == freeze.PARTITION and h["model"] == name
                   and h.get("client") == r.get("client")]
        if len(matches) != 1:
            raise ValueError("Missing or duplicate historical record")
        ref = matches[0]
        for metric in METRICS:
            old, new = float(ref[metric]), r[metric]
            _close(new, old)
            checks.append(dict(scope=r.get("client", "all"), model=r["model"], metric=metric,
                               reference=old, observed=new, difference=new-old))
    return checks


def _write(out, name, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    write_table(out / f"{name}.csv", [fields | row for row in rows])


def run() -> Path:
    if digest(CONFIG) != PROTOCOL_SHA:
        raise ValueError("Evaluation protocol changed")
    plan = read(CONFIG)
    source = Path(plan["freeze"])
    if digest(source / freeze.RECORD) != plan["freeze_sha256"]:
        raise ValueError("Accepted trained-gate freeze mismatch")
    torch.set_num_threads(1)
    record = freeze.verify_gate_freeze(source)
    if (plan["rows"] != record["rows"] or plan["partition"] != record["partition"]
            or plan["clients"] != list(freeze.ACCEPTED) or plan["expert_order"] != record["expert_order"]
            or plan["count_per_client"] != freeze.COUNT):
        raise ValueError("Wrong evaluation contract")
    weights = constant_weights(plan)
    manifest = read(phase.SOURCE / "manifest.json")
    inventory = phase._inventory()
    history = []
    references = {}
    for name in ("individual_expert_metrics.csv", "mixture_metrics.csv", "macro.csv"):
        path = phase.ACCEPTED_RUN / name
        if digest(path) != inventory[name]:
            raise ValueError("Historical reference mismatch")
        references[str(path)] = inventory[name]
        history.extend(table(path))
    out = create_run_dir(Path("runs"), "gate-evaluation")
    shutil.copyfile(CONFIG, out / "protocol.json")
    save(out / "metadata.json", dict(run_id=out.name, protocol_sha256=PROTOCOL_SHA,
         freeze=source.name, freeze_sha256=plan["freeze_sha256"], training_run=record["training_run"],
         python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
         scipy=scipy.__version__, command="python -m aegisloop.gate_evaluation"))
    inputs = {}
    for client in plan["clients"]:
        path = source / f"{client}_issued.npz"
        if digest(path) != record["forecasts"][client]:
            raise ValueError("Forecast fingerprint mismatch")
        with np.load(path, allow_pickle=False) as f:
            frozen = dict(f)
        info = manifest["clients"][client]
        scaler = ClientScaler(**info["scaler"])
        references.update(_issue(out, client, frozen, weights[client], scaler, info))
        inputs[client] = (frozen, scaler)
    issued = {p.name: digest(p) for p in out.glob("*_comparators.npz")}
    if len(issued) != 4:
        raise ValueError("Incomplete comparison issuance")
    save(out / "provenance.json", dict(freeze=record, comparators=issued, references=references,
                                      evaluator_sha256=digest(Path(__file__))))
    tables = defaultdict(list)
    for client, (frozen, scaler) in inputs.items():
        if digest(out / f"{client}_comparators.npz") != issued[f"{client}_comparators.npz"]:
            raise ValueError("Changed comparator forecasts")
        raw = freeze.validation_targets(source, client)
        _evaluate_client(out, plan, client, raw, scaler, frozen, weights[client], tables)
    rows = tables["client_metrics"]
    macro = aggregate(rows, plan["clients"], plan["methods"])
    tables["macro"] = macro
    tables["differences"] = differences(rows, macro)
    tables["reconciliation"] = reconcile(rows, macro, history)
    if any(digest(Path(p)) != h for p, h in references.items()):
        raise ValueError("Changed comparator source")
    for name, records in tables.items():
        _write(out, name, records)
    return out


if __name__ == "__main__":
    print(run())
