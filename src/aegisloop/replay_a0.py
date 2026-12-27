"""Replay the accepted development-validation gate without any parameter updates."""

import argparse
import json
import platform
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import torch

from aegisloop import complementarity as phase
from aegisloop import gate_evaluation as evaluation
from aegisloop import gate_freeze as freeze
from aegisloop.complementarity_results import score_row
from aegisloop.config import load_config
from aegisloop.gate import load_checkpoint
from aegisloop.mlp_screen import digest, read, save
from aegisloop.model_ready import ClientScaler
from aegisloop.replay import Completed, Event, Forecast, Observation, ObservationStream, Predictors, Replay
from aegisloop.run_logging import create_run_dir
from aegisloop.windows import write_table

REFERENCE = Path("runs/gate-evaluation-20261226T174630Z-9efc4ce9982b47b48404c896f1379600")
INVENTORY_SHA = "f41aa5102d734e45e389edd7dc86caca9e581df915ab018433fe9616e22306d4"
TOLERANCE = 1e-10


def _verify() -> tuple[dict, dict, dict]:
    """Check both the trained-gate authority and the accepted comparison evidence."""
    if digest(evaluation.CONFIG) != evaluation.PROTOCOL_SHA:
        raise ValueError("Evaluation protocol changed")
    plan = read(evaluation.CONFIG)
    source = Path(plan["freeze"])
    if digest(source / freeze.RECORD) != plan["freeze_sha256"]:
        raise ValueError("Accepted gate freeze changed")
    record = freeze.verify_gate_freeze(source)
    inventory = REFERENCE / "reproducibility.csv"
    if digest(inventory) != INVENTORY_SHA:
        raise ValueError("Phase 4.3 inventory changed")
    hashes = {row["file"]: row["sha256"].lower() for row in evaluation.table(inventory)}
    if any(digest(REFERENCE / name) != sha for name, sha in hashes.items()):
        raise ValueError("Phase 4.3 reference changed")
    if (hashes["protocol.json"] != evaluation.PROTOCOL_SHA
            or read(REFERENCE / "provenance.json")["freeze"] != record
            or plan["rows"] != list(freeze.BOUNDS) or plan["clients"] != list(freeze.ACCEPTED)):
        raise ValueError("Replay reference does not match the verified gate")
    return plan, record, hashes


def _observations(source: Path, client: str, events: tuple[Event, ...], scaler: ClientScaler):
    """Decode lazily. Only the source owns the bounded raw block."""
    raw = freeze.validation_targets(source, client)
    for event, value in zip(events, raw, strict=True):
        yield Observation(event, scaler.normalize(value).item(), value)


def _check(actual, reference) -> float:
    """Require the Phase 4.3 tolerance and retain the largest absolute deviation."""
    a, b = np.asarray(actual, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid comparison arrays")
    np.testing.assert_allclose(a, b, atol=TOLERANCE, rtol=TOLERANCE)
    return float(np.max(np.abs(a - b)))


def _forecast_parity(f: Forecast, frozen: dict, index: int, scaler: ClientScaler) -> float:
    """Check the issued row before releasing the corresponding observation."""
    event = f.inputs.event
    if (event.client != scaler.client_id or event.origin != frozen["forecast_origins"][index].item()
            or event.target != frozen["target_timestamps"][index].item()
            or f.expert_order != tuple(phase.ORDER) or type(f.state_version) is not int
            or f.state_version != 0):
        raise ValueError("Incorrect issued event or model identity")
    fields = dict(gate_features=f.inputs.features, means_z=f.inputs.means_z, scales_z=f.inputs.scales_z,
                  logits=f.logits, weights=f.weights, mean_z=f.mean_z, variance_z=f.variance_z,
                  quantiles_z=f.quantiles_z, means_kw=scaler.inverse_mean(f.inputs.means_z),
                  scales_kw=scaler.inverse_sd(f.inputs.scales_z), mean_kw=scaler.inverse_mean(f.mean_z),
                  variance_kw2=scaler.inverse_variance(f.variance_z),
                  quantiles_kw=scaler.inverse_mean(f.quantiles_z))
    return max(_check(value, frozen[key][index]) for key, value in fields.items())


def _append(stream, record: dict) -> None:
    stream.write(json.dumps(record, default=datetime.isoformat, allow_nan=False) + "\n")
    stream.flush()


def _client(out: Path, client: str, plan: dict, record: dict, scaler: ClientScaler,
            window: int) -> tuple[list[Completed], dict]:
    source = Path(plan["freeze"])
    path = source / f"{client}_issued.npz"
    if digest(path) != record["forecasts"][client]:
        raise ValueError("Changed predictor bundle")
    with np.load(path, allow_pickle=False) as archive:
        frozen = dict(archive)
    selected = record["selection"][client]
    checkpoint = Path(selected["checkpoint"])
    if digest(checkpoint) != selected["sha256"]:
        raise ValueError("Changed gate checkpoint")
    gate, features = load_checkpoint(checkpoint)
    gate.eval().requires_grad_(False)
    initial = {k: v.clone() for k, v in gate.state_dict().items()}

    @torch.inference_mode()
    def predict(inputs: Predictors) -> torch.Tensor:
        row = features.transform(np.array([inputs.features]))
        return gate(torch.from_numpy(row))[0]

    events = tuple(Event(client, origin.item(), target.item()) for origin, target in
                   zip(frozen["forecast_origins"], frozen["target_timestamps"], strict=True))
    replay = Replay(client, events[0].origin, predict, selected["sha256"], plan["freeze_sha256"],
                    history_window=window)
    observations = ObservationStream(_observations(source, client, events, scaler))
    completed = []
    maximum = 0.
    with (out / f"{client}_issued.jsonl").open("x", encoding="utf-8") as issued, \
            (out / f"{client}_scores.jsonl").open("x", encoding="utf-8") as scores:
        for i, event in enumerate(events):
            inputs = Predictors(event, frozen["gate_features"][i], frozen["means_z"][i],
                                frozen["scales_z"][i])
            forecast = replay.issue(inputs)
            if (forecast is not replay.pending or forecast.checkpoint_sha256 != selected["sha256"]
                    or forecast.provenance_sha256 != plan["freeze_sha256"]):
                raise ValueError("Unexpected issued forecast or provenance")
            _append(issued, asdict(forecast))
            maximum = max(maximum, _forecast_parity(forecast, frozen, i, scaler))
            result = replay.observe(observations.release(replay))
            completed.append(result)
            _append(scores, dict(observation=asdict(result.observation), crps_z=result.crps_z,
                                 nll_z=result.nll_z, action="A0"))
    if (len(completed) != freeze.COUNT or replay.failed or replay.pending is not None or replay.state_version != 0
            or replay.history != tuple(completed[-window:])
            or any(not torch.equal(v, initial[k]) for k, v in gate.state_dict().items())):
        raise ValueError("Incomplete replay or unexpected state change")
    return completed, dict(client=client, count=len(completed), history=len(replay.history),
                           updates=0, state_version=replay.state_version, max_forecast_error=maximum)


def _metrics(client: str, completed: list[Completed], scaler: ClientScaler, methods: list[str],
             weights: dict) -> list[dict]:
    """Score seven accepted comparator distributions on the same released observations."""
    raw = np.array([r.observation.actual_kw for r in completed])
    z = np.array([r.observation.actual_z for r in completed])
    events = [r.observation.event for r in completed]
    t = np.array([e.target for e in events], dtype="datetime64[s]")
    origins = np.array([e.origin for e in events], dtype="datetime64[s]")
    components = dict(means_z=np.array([r.forecast.inputs.means_z for r in completed]),
                      scales_z=np.array([r.forecast.inputs.scales_z for r in completed]))
    rows = []
    with np.load(REFERENCE / f"{client}_comparators.npz", allow_pickle=False) as comp:
        evaluation.check_alignment(t, origins, comp["target_timestamps"], comp["forecast_origins"])
        if comp["client"].item() != client:
            raise ValueError("Comparator client mismatch")
        for method in methods:
            if method == "dynamic":
                mu = np.array([r.forecast.mean_z for r in completed])
                q = np.array([r.forecast.quantiles_z for r in completed])
                nll = np.array([r.nll_z for r in completed])
                crps = np.array([r.crps_z for r in completed])
            else:
                mu, q, nll, crps = evaluation._scores(method, z, components, comp, weights)
            intervals = evaluation._intervals(scaler.inverse_mean(q))
            stats = score_row(raw, scaler.inverse_mean(mu), nll, crps, intervals, scaler)
            rows.append(dict(client=client, model=method, **stats))
    return rows


def _compare(rows: list[dict], name: str) -> float:
    reference = evaluation.table(REFERENCE / name)
    if len(rows) != len(reference):
        raise ValueError("Incomplete metric comparison")
    maximum = 0.
    for row, expected in zip(rows, reference, strict=True):
        if row.keys() != expected.keys():
            raise ValueError("Metric schema mismatch")
        for key, value in row.items():
            if isinstance(value, str):
                if value != expected[key]:
                    raise ValueError("Metric identity mismatch")
            else:
                maximum = max(maximum, _check(value, expected[key]))
    return maximum


def _score_parity(results: dict) -> float:
    """Match every dynamic observation and score, including the raw target exactly."""
    expected = [row for row in evaluation.table(REFERENCE / "scores.csv") if row["model"] == "dynamic"]
    actual = [r for client in results for r in results[client]]
    errors = []
    for r, row in zip(actual, expected, strict=True):
        event = r.observation.event
        if (event.client != row["client"] or event.origin.isoformat() != row["forecast_origin"]
                or event.target.isoformat() != row["target_timestamp"]
                or r.observation.actual_kw != float(row["actual_kw"])):
            raise ValueError("Phase 4.3 observation alignment mismatch")
        errors.append(_check([r.nll_z, r.crps_z], [row["nll_z"], row["crps_z"]]))
    return max(errors)


def run(config: Path | None = None) -> Path:
    settings = load_config(config)
    if (settings.forecast.lookback_hours, settings.forecast.horizon_hours) != (48, 1):
        raise ValueError("Replay requires the accepted 48-hour history and one-hour horizon")
    torch.set_num_threads(1)
    plan, record, hashes = _verify()
    weights = evaluation.constant_weights(plan)
    manifest = read(phase.SOURCE / "manifest.json")
    out = create_run_dir(Path(settings.experiment.output_dir), "replay-a0")
    save(out / "metadata.json", dict(run_id=out.name, phase="5.2", settings=asdict(settings),
         python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
         torch=torch.__version__, threads=1, deployment_seed=7, policy="A0",
         command="python -m aegisloop.replay_a0"))
    save(out / "provenance.json", dict(freeze=record, freeze_sha256=plan["freeze_sha256"],
         reference=REFERENCE.name, reference_inventory_sha256=INVENTORY_SHA, hashes=hashes,
         code={name: digest(Path(__file__).with_name(name)) for name in
               ("replay.py", "replay_a0.py", "gate_evaluation.py", "complementarity_results.py")},
         tolerance=dict(atol=TOLERANCE, rtol=TOLERANCE)))
    results, summaries, rows = {}, [], []
    for client in plan["clients"]:
        scaler = ClientScaler(**manifest["clients"][client]["scaler"])
        results[client], summary = _client(out, client, plan, record, scaler, settings.controller.history_window)
        summaries.append(summary)
        rows.extend(_metrics(client, results[client], scaler, plan["methods"], weights[client]))
    macro = evaluation.aggregate(rows, plan["clients"], plan["methods"])
    parity = dict(max_score_error=_score_parity(results),
                  max_client_metric_error=_compare(rows, "client_metrics.csv"),
                  max_macro_metric_error=_compare(macro, "macro.csv"))
    write_table(out / "clients.csv", summaries)
    write_table(out / "client_metrics.csv", rows)
    write_table(out / "macro.csv", macro)
    write_table(out / "differences.csv", evaluation.differences(rows, macro))
    save(out / "parity.json", parity)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    print(run(parser.parse_args().config))
