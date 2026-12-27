"""Phase 4.2 trained-gate issuance and fail-closed validation access.

Only verified, target-free Phase 3.4 distributions are used for issuance.
The target accessor is separate and is never called by the issuing command.
"""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr, ndtri

from aegisloop import baselines, complementarity as phase, gate_training as training
from aegisloop.gate import load_checkpoint
from aegisloop.gate_data import SELECTION, TRAIN, FeatureScaler
from aegisloop.mlp_screen import digest, read, save
from aegisloop.model_ready import EPSILON, FEATURES, WIDTH, ClientScaler
from aegisloop.npz_rows import read_rows
from aegisloop.run_logging import create_run_dir
from aegisloop.torch_mixture import TorchGaussianPair

TRAINING_RUN = Path("runs/gate-training-20261226T170645Z-441b758d55b54aba9dda7122c58cf857")
TRAINING_SHA = "48af212f60bf66e3068474eb95fd86c17cbb1762dc917af7508a5cb5e09645c3"
ACCEPTED = {"MT_313": ("linear", 100), "MT_306": ("nonlinear", 57),
            "MT_161": ("nonlinear", 47), "MT_131": ("nonlinear", 32)}
PARTITION = "development_validation"
BOUNDS = (19573, 20625)
COUNT = BOUNDS[1] - BOUNDS[0]
PROBABILITIES = (.05, .25, .75, .95)
RECORD = "gate_freeze.json"
SOURCE_KEYS = {"client", "partition", "forecast_origins", "target_timestamps", "gate_features",
               "means_z", "scales_z", "means_kw", "scales_kw", "last_zero", "last_six_zero"}


def _tree_hash(root: Path) -> str:
    """Hash sorted relative paths and file digests, independent of the checkout path."""
    files = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}
    listing = "".join(f"{name} {files[name]}\n" for name in sorted(files))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def _table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _training_records() -> tuple[dict, dict]:
    """Reconstruct the winning panels from the pinned evidence, without fitting."""
    root = TRAINING_RUN
    if _tree_hash(root) != TRAINING_SHA:
        raise ValueError("Training inventory mismatch")
    plan = training.verify_plan(root / "gate_training.yaml")
    if training.verify_plan(Path("configs/gate_training.yaml")) != plan:
        raise ValueError("Training configuration changed")
    meta = read(root / "metadata.json")
    if (meta["phase"] != "4.1C" or meta["run_id"] != root.name or meta["protocol"] != plan
            or meta["settings_sha256"] != training.PLAN_SHA or meta["source_run"] != phase.ACCEPTED_RUN.name
            or meta["epoch_zero"] != "eligible" or plan["deployment_seed"] != 7
            or plan["development_validation"] != list(BOUNDS) or plan["expert_order"] != ["ridge", "mlp"]):
        raise ValueError("Training identity or protocol mismatch")
    sources = training._inputs()
    if len(sources) != 35 or read(root / "provenance.json") != sources:
        raise ValueError("Training provenance mismatch")
    rows = _table(root / "run_summary.csv")
    panels = _table(root / "seed_comparison.csv")
    selected = _table(root / "selected.csv")
    expected = [s for c in ACCEPTED for s in training._settings(c, plan)]
    if (len(rows) != 96 or len(expected) != 96
            or len(panels) != 32 or [r["client"] for r in selected] != list(ACCEPTED)):
        raise ValueError("Incomplete candidate grid")
    for row, spec in zip(rows, expected):
        for key in ("lr", "decay", "selection_crps"):
            row[key] = float(row[key])
        for key in ("seed", "best_epoch", "stop_epoch"):
            row[key] = int(row[key])
        folder = root / spec["client"] / training._name(spec)
        if (row["status"] != "ok" or not np.isfinite(row["selection_crps"])
                or any(row[k] != v for k, v in spec.items()) or read(folder / "settings.json") != spec
                or Path(row["checkpoint"]) != folder / "best.pt" or digest(folder / "best.pt") != row["sha256"]):
            raise ValueError("Candidate identity or checkpoint mismatch")
        history = _table(folder / "epochs.csv")
        scores = [float(h["selection_crps"]) for h in history]
        if (not scores or not np.isfinite(scores).all() or [int(h["epoch"]) for h in history] != list(range(len(scores)))
                or len(scores) - 1 != row["stop_epoch"] or scores.index(min(scores)) != row["best_epoch"]
                or min(scores) != row["selection_crps"]):
            raise ValueError("Candidate epoch mismatch")
    records = {}
    for record in selected:
        client = record["client"]
        group = [r for r in rows if r["client"] == client]
        ranked, best = training.select_configuration(group, plan)
        reported = [r for r in panels if r["client"] == client]
        if (len(reported) != 8 or any({k: str(v) for k, v in a.items()} != b
                                      for a, b in zip(ranked, reported))
                or {k: str(v) for k, v in best.items()} != record
                or (best["architecture"], best["best_epoch"]) != ACCEPTED[client]
                or (best["lr"], best["decay"], best["seed"]) != (.01, 0., 7)):
            raise ValueError("Selected gate disagrees with accepted panel")
        records[client] = best
    return records, sources


def _source(client: str, demand: ClientScaler, expected_sha: str) -> dict:
    """Load only the allowlisted, previously issued Phase 3.4 forecast members."""
    path = phase.ACCEPTED_RUN / f"{client}_{PARTITION}.npz"
    if digest(path) != expected_sha:
        raise ValueError("Source forecast fingerprint mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != SOURCE_KEYS or len(archive.files) != len(SOURCE_KEYS):
            raise ValueError("Unexpected source forecast schema")
        fields = {k: archive[k] for k in archive.files}
    if (fields["client"].shape != () or fields["client"].item() != client
            or fields["partition"].shape != () or fields["partition"].item() != PARTITION):
        raise ValueError("Source client or partition mismatch")
    for key in ("forecast_origins", "target_timestamps"):
        if fields[key].shape != (COUNT,) or fields[key].dtype != np.dtype("datetime64[s]"):
            raise ValueError("Unexpected timestamp layout")
    t = fields["target_timestamps"]
    phase.align(t, fields["forecast_origins"], t)
    if (np.isnat(t).any() or t[0] != np.datetime64("2013-04-12T19:00:00")
            or t[-1] != np.datetime64("2013-05-26T14:00:00") or np.any(np.diff(t) != phase.STEP)):
        raise ValueError("Unexpected validation calendar")
    for key in ("means_z", "scales_z", "means_kw", "scales_kw"):
        if fields[key].shape != (COUNT, 2) or fields[key].dtype != np.float64 or not np.isfinite(fields[key]).all():
            raise ValueError("Invalid component array")
    if (np.any(fields["scales_z"] <= 0) or np.any(fields["scales_kw"] <= 0)
            or not np.array_equal(demand.inverse_mean(fields["means_z"]), fields["means_kw"])
            or not np.array_equal(demand.inverse_sd(fields["scales_z"]), fields["scales_kw"])):
        raise ValueError("Component units or scales disagree")
    if fields["gate_features"].shape != (COUNT, len(FEATURES)) or fields["gate_features"].dtype != np.float32:
        raise ValueError("Unexpected feature layout")
    for key in ("last_zero", "last_six_zero"):
        if fields[key].shape != (COUNT,) or fields[key].dtype != np.bool_:
            raise ValueError("Unexpected history flags")
    return fields


def quantiles(means: np.ndarray, scales: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Row-wise version of GaussianPair.quantile with a different weight pair per row."""
    p = np.asarray(PROBABILITIES)
    bounds = means[:, :, None] + scales[:, :, None] * ndtri(p)
    lo, hi = bounds.min(axis=1), bounds.max(axis=1)
    for _ in range(56):
        mid = (lo + hi) * .5
        cdf = (weights[:, :, None] * ndtr((mid[:, None, :] - means[:, :, None]) / scales[:, :, None])).sum(1)
        lo, hi = np.where(cdf < p, mid, lo), np.where(cdf < p, hi, mid)
    return (lo + hi) * .5


@torch.inference_mode()
def _forecast(client: str, selected: dict, demand: ClientScaler, source_sha: str) -> dict:
    gate, scaler = load_checkpoint(Path(selected["checkpoint"]))
    stored = FeatureScaler.load(TRAINING_RUN / client / "scaler.json")
    if (scaler != stored or scaler.client != client or scaler.rows != TRAIN or scaler.names != FEATURES
            or gate.seed != 7 or gate.architecture != selected["architecture"]):
        raise ValueError("Gate or training scaler mismatch")
    source = _source(client, demand, source_sha)
    features = torch.from_numpy(scaler.transform(source["gate_features"]))
    logits = gate.eval()(features)
    pair = TorchGaussianPair(torch.from_numpy(source["means_z"]), torch.from_numpy(source["scales_z"]), logits)
    mean, variance = pair.moments()
    weights = pair.weights.numpy()
    q = quantiles(source["means_z"], source["scales_z"], weights)
    if (np.any(variance.numpy() <= 0) or not np.isfinite(q).all() or np.any(np.diff(q, axis=1) <= 0)
            or not np.allclose(weights.sum(1), 1., rtol=0, atol=1e-15)):
        raise ValueError("Invalid mixture distribution")
    return dict(**source, expert_order=np.asarray(phase.ORDER), logits=logits.numpy(), weights=weights,
                mean_z=mean.numpy(), variance_z=variance.numpy(), quantile_levels=np.asarray(PROBABILITIES),
                quantiles_z=q, mean_kw=demand.inverse_mean(mean.numpy()),
                variance_kw2=demand.inverse_variance(variance.numpy()), quantiles_kw=demand.inverse_mean(q))


def _evidence() -> tuple[dict, dict]:
    selected, inputs = _training_records()
    inventory = phase._inventory()
    protocol = read(phase.ACCEPTED_RUN / "protocol.json")
    manifest = read(phase.SOURCE / "manifest.json")
    phase._check_protocol(protocol, manifest)
    if any(protocol["rows"][c][PARTITION] != list(BOUNDS) for c in ACCEPTED):
        raise ValueError("Unexpected validation split")
    static = {}
    for name in ("protocol.json", "frozen.json", "constant_weights.csv", "metadata.json",
                 *(f"{c}_{PARTITION}.npz" for c in ACCEPTED)):
        if digest(phase.ACCEPTED_RUN / name) != inventory[name]:
            raise ValueError("Unverified Phase 3.4 evidence")
        static[name] = inventory[name]
    meta = read(phase.ACCEPTED_RUN / "metadata.json")
    if meta["model_order"] != phase.ORDER or meta["manifest_sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("Static expert order or manifest mismatch")
    sources = {}
    for client, record in selected.items():
        info = manifest["clients"][client]
        demand = ClientScaler(**info["scaler"])
        if demand.client_id != client:
            raise ValueError("Wrong client scaler")
        sources[client] = (record, demand, static[f"{client}_{PARTITION}.npz"])
    modules = ("gate.py", "gate_data.py", "gate_training.py", "gate_freeze.py", "model_ready.py",
               "npz_rows.py", "complementarity.py", "mixture.py", "torch_mixture.py", "gaussian.py",
               "metrics.py", "ridge_calibration.py", "mlp_calibration.py", "baselines.py")
    bindings = dict(training_run=TRAINING_RUN.name, training_inventory_sha256=TRAINING_SHA,
                    training_protocol_sha256=training.PLAN_SHA, selection=selected,
                    training_records={k: digest(TRAINING_RUN / k) for k in
                                      ("metadata.json", "selected.csv", "run_summary.csv", "seed_comparison.csv",
                                       "provenance.json")},
                    feature_scalers={c: digest(TRAINING_RUN / c / "scaler.json") for c in ACCEPTED},
                    source_run=phase.ACCEPTED_RUN.name, static_artifacts=static, provenance=inputs,
                    dataset_manifest_sha256=baselines.MANIFEST_SHA, expert_order=phase.ORDER,
                    feature_order=list(FEATURES), lookback_hours=WIDTH, horizon_hours=1, ratio_epsilon=EPSILON,
                    inner_training=list(TRAIN), inner_selection=list(SELECTION), partition=PARTITION,
                    rows=list(BOUNDS), count_per_client=COUNT, start=protocol["fit_end_exclusive"],
                    end_exclusive=protocol["gate_end_exclusive"], quantile_levels=list(PROBABILITIES),
                    code={name: digest(Path(__file__).with_name(name)) for name in modules})
    return bindings, sources


def _record(out: Path, bindings: dict) -> dict:
    return dict(version=1, kind="trained_gate", phase="4.2", run_id=out.name, **bindings,
                forecasts={c: digest(out / f"{c}_issued.npz") for c in ACCEPTED})


def _canonical(record: dict) -> str:
    """Preserve scalar types when comparing records, including integer versus bool."""
    return json.dumps(record, sort_keys=True, allow_nan=False)


def verify_gate_freeze(out: Path) -> dict:
    """Verify all four clients against the accepted training run before any target read."""
    out = Path(out)
    try:
        record = read(out / RECORD)
        if (not isinstance(record, dict) or type(record.get("version")) is not int
                or record["version"] != 1 or record.get("phase") != "4.2"
                or record.get("kind") != "trained_gate" or record.get("run_id") != out.name):
            raise ValueError("Unexpected trained-gate record identity")
        if {p.name for p in out.glob("*.npz")} != {f"{c}_issued.npz" for c in ACCEPTED}:
            raise ValueError("Incomplete or unexpected forecast bundle")
        bindings, sources = _evidence()
        if _canonical(record) != _canonical(_record(out, bindings)):
            raise ValueError("Freeze bindings or fingerprints differ")
        for client, source in sources.items():
            expected = _forecast(client, *source)
            with np.load(out / f"{client}_issued.npz", allow_pickle=False) as issued:
                if set(issued.files) != set(expected) or len(issued.files) != len(expected):
                    raise ValueError("Unexpected issued schema")
                for key, value in expected.items():
                    actual = issued[key]
                    if actual.dtype != value.dtype or not np.array_equal(actual, value):
                        raise ValueError(f"{client} {key} disagrees with accepted forecast")
        return record
    except (OSError, KeyError, TypeError, ValueError, OverflowError, EOFError, RuntimeError,
            zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid trained-gate freeze: {exc}") from exc


def validation_targets(out: Path, client: str) -> np.ndarray:
    """Read only the verified client's raw kW targets. No caller-controlled row bounds."""
    if type(client) is not str or client not in ACCEPTED:
        raise ValueError("Unauthorized validation client")
    record = verify_gate_freeze(out)
    path = phase.SOURCE / f"{client}.npz"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["provenance"][str(path)]:
            raise ValueError("Dataset changed after verification")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            raw = read_rows(archive, "y_raw", *BOUNDS)
    if raw.shape != (COUNT,) or raw.dtype != np.float64 or not np.isfinite(raw).all():
        raise ValueError("Unexpected validation targets")
    return raw


def issue_freeze() -> Path:
    """Create a unique, target-free issuance and verify its saved forecasts."""
    torch.set_num_threads(1)
    bindings, sources = _evidence()
    out = create_run_dir(Path("runs"), "gate-freeze")
    for client, source in sources.items():
        np.savez_compressed(out / f"{client}_issued.npz", **_forecast(client, *source))
    save(out / RECORD, _record(out, bindings))
    verify_gate_freeze(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="verify an existing issuance without reading targets")
    args = parser.parse_args()
    if args.verify:
        verify_gate_freeze(args.verify)
        print("Verified", args.verify)
    else:
        print(issue_freeze())
