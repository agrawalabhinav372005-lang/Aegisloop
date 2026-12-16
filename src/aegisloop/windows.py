"""Build causal supervised arrays from the Phase 2A development artifact."""

import csv
import json
import platform
import tempfile
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.preprocessing import HOUR, _verify_output
from aegisloop.run_logging import create_run_dir, run_logger

STEP = np.timedelta64(1, "h")
OUTCOMES = ("accepted", "invalid_target", "insufficient_history", "invalid_history")


@dataclass(frozen=True)
class Series:
    """One client's ascending nominal timestamps, target partitions and kW values."""

    timestamps: np.ndarray
    partitions: np.ndarray
    demand: np.ndarray


def read_development(directory: Path) -> dict[str, Series]:
    """Read verified development rows and enforce the recorded split boundaries."""
    _verify_output(directory)
    selection = json.loads((directory / "selected_clients.json").read_text(encoding="utf-8"))
    if selection["strategy"] != "stratified":
        raise ValueError("use the revised stratified Phase 2A dataset")
    rows = {entry["client_id"]: [] for entry in selection["selected"]}
    blocks = json.loads((directory / "splits.json").read_text(encoding="utf-8"))["blocks"]
    starts = [datetime.fromisoformat(block["start"]) for block in blocks]
    ends = [datetime.fromisoformat(block["end_exclusive"]) for block in blocks]
    names = [block["name"] for block in blocks]
    if (names[0] != "expert_fit" or names[-1] != "final_test"
            or "final_test" in names[:-1] or len(set(names)) != len(names)
            or ends[:-1] != starts[1:] or any(start >= end for start, end in zip(starts, ends))):
        raise ValueError("invalid Phase 2A split manifest")
    with (directory / "development_hourly.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row["timestamp"])
            if row["partition"] == "final_test" or stamp >= starts[-1]:
                raise ValueError("final-test rows are forbidden in Phase 2B.1")
            index = bisect_right(starts, stamp) - 1
            if index < 0 or row["partition"] != names[index]:
                raise ValueError(f"timestamp {stamp} disagrees with its Phase 2A partition")
            client = row["client_id"]
            if client not in rows or row["is_valid"] not in ("0", "1"):
                raise ValueError("unknown client or invalid availability marker")
            records = rows[client]
            if stamp != starts[0] + len(records) * HOUR:
                raise ValueError(f"hourly grid mismatch for {client} at {stamp}")
            value = float(row["demand_kw"]) if row["is_valid"] == "1" else np.nan
            if row["is_valid"] == "1" and not np.isfinite(value):
                raise ValueError(f"non-finite demand marked valid for {client} at {stamp}")
            records.append((stamp, names[index], value))

    grid_length = (starts[-1] - starts[0]) // HOUR
    series = {}
    for client, records in rows.items():
        if len(records) != grid_length:
            raise ValueError(f"incomplete Phase 2A development grid for {client}")
        stamps, partitions, demand = zip(*records)
        series[client] = Series(np.array(stamps, dtype="datetime64[s]"),
                                np.array(partitions), np.array(demand, dtype=float))
    return series


def generate_windows(series: dict[str, Series], lookback: int = 48, horizon: int = 1
                     ) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Build windows per client and sort accepted samples by target, then client ID."""
    if lookback <= 0 or horizon <= 0:
        raise ValueError("lookback and horizon must be positive")
    if any(np.any(observations.partitions == "final_test") for observations in series.values()):
        raise ValueError("final-test rows are forbidden in window generation")
    samples = {name: [] for name in ("X", "y", "client_id", "forecast_origin", "target_timestamp", "partition")}
    counts = []
    for client, observations in series.items():
        times, partitions, values = observations.timestamps, observations.partitions, observations.demand
        if not (times.ndim == partitions.ndim == values.ndim == 1
                and len(times) == len(partitions) == len(values)):
            raise ValueError(f"series arrays must be aligned vectors for {client}")
        steps = np.diff(times)
        if np.isnat(times).any() or np.any(steps <= np.timedelta64(0, "s")):
            raise ValueError(f"timestamps must be unique and ascending for {client}")
        valid = np.isfinite(values)
        breaks = np.r_[0, np.cumsum(steps != STEP)]
        client_counts = {}
        for target, partition in enumerate(partitions):
            tally = client_counts.setdefault(partition, dict.fromkeys(OUTCOMES, 0))
            origin = target - horizon
            start = origin - lookback + 1
            if not valid[target]:
                tally["invalid_target"] += 1
            elif start < 0:
                tally["insufficient_history"] += 1
            elif breaks[target] != breaks[start] or not valid[start:origin + 1].all():
                tally["invalid_history"] += 1
            else:
                tally["accepted"] += 1
                samples["X"].append(values[start:origin + 1])
                samples["y"].append(values[target])
                samples["client_id"].append(client)
                samples["forecast_origin"].append(times[origin])
                samples["target_timestamp"].append(times[target])
                samples["partition"].append(partition)
        counts.extend({"client_id": client, "partition": str(partition), "candidates": sum(tally.values()), **tally}
                      for partition, tally in client_counts.items())

    arrays = {name: np.asarray(samples[name], dtype=dtype) for name, dtype in (
        ("X", float), ("y", float), ("client_id", str), ("forecast_origin", "datetime64[s]"),
        ("target_timestamp", "datetime64[s]"), ("partition", str))}
    arrays["X"] = arrays["X"].reshape(-1, lookback)
    order = np.lexsort((arrays["client_id"], arrays["target_timestamp"]))
    return {name: values[order] for name, values in arrays.items()}, counts


def write_table(path: Path, rows: list[dict]) -> None:
    """Write a small analysis table with stable column order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_windows(config: Config, prepared_dir: Path) -> None:
    """Publish expert-fit plots and development windows under a new run ID."""
    import matplotlib

    from aegisloop.eda import save_eda

    directory = create_run_dir(Path(config.experiment.output_dir), "data-windows")
    with run_logger(directory) as logger:
        logger.info("windows_started", extra={"details": {"phase2a": str(prepared_dir)}})
        try:
            series = read_development(prepared_dir)
            lookback, horizon = config.forecast.lookback_hours, config.forecast.horizon_hours
            arrays, counts = generate_windows(series, lookback, horizon)
            expert_fit = {}
            for client, observations in series.items():
                fit = observations.partitions == "expert_fit"
                expert_fit[client] = Series(observations.timestamps[fit], observations.partitions[fit],
                                            observations.demand[fit])
            with tempfile.TemporaryDirectory(prefix=".building-", dir=directory) as temporary:
                stage = Path(temporary) / "results"
                stage.mkdir()
                np.savez_compressed(stage / "windows.npz", **arrays)
                write_table(stage / "window_counts.csv", counts)
                save_eda(stage, expert_fit)
                manifest = {
                    "phase2a": str(prepared_dir),
                    "phase2a_inputs": {name: fingerprint(prepared_dir / name, PAYLOAD_LIMIT) for name in
                                       ("development_hourly.csv", "selected_clients.json", "splits.json")},
                    "lookback_hours": lookback, "horizon_hours": horizon, "random_seed": None,
                    "python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__,
                    "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                               for key, value in arrays.items()},
                    "artifacts": {path.name: fingerprint(path, PAYLOAD_LIMIT) for path in sorted(stage.iterdir())},
                }
                (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                stage.rename(directory / "results")
        except (OSError, ValueError, csv.Error) as exc:
            logger.error("windows_failed", extra={"details": {"error": str(exc)}})
            raise ValueError(str(exc)) from exc
        logger.info("windows_verified", extra={"details": {"directory": str(directory / "results"),
                                                            "samples": len(arrays["y"])}})
