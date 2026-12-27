"""Causal point benchmarks on the accepted Phase 2B.2 fit and validation prefix."""

import csv
import json
import platform
import zipfile
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

from aegisloop import metrics
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.npz_rows import read_rows
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import STEP, write_table

CLIENTS = ("MT_313", "MT_306", "MT_161", "MT_131")
PARTITIONS = ("expert_fit", "expert_validation")
MODELS = ("persistence", "seasonal_naive")
MANIFEST_SHA = "c1f5d035a8edc88547239a530d9ecc4675c39f70414091484568392617762783"


def predict(history: np.ndarray, model: str) -> np.ndarray:
    """Select the completed demand one or 24 hours before the target."""
    x = np.asarray(history, dtype=float)
    if x.ndim != 2 or x.shape[1] != 48 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty (N, 48) histories")
    if model not in MODELS:
        raise ValueError(f"unknown baseline {model}")
    return x[:, -1 if model == "persistence" else -24].copy()


def _prefix(archive: zipfile.ZipFile, key: str, stop: int, *, start: int = 0) -> np.ndarray:
    """Decode only the requested row range of a C-order Phase 2B.2 NPY member."""
    return read_rows(archive, key, start, stop)


def _scores(a: np.ndarray, p: np.ndarray, sd: float) -> dict:
    return dict(number_of_forecasts=len(a), MAE_kW=metrics.mae(a, p), RMSE_kW=metrics.rmse(a, p),
                bias_kW=metrics.mean_signed_error(a, p), normalized_MAE=metrics.normalized_mae(a, p, sd),
                normalized_RMSE=metrics.normalized_rmse(a, p, sd))


def run_baselines(config: Config, source: Path) -> Path:
    """Verify provenance, issue paired predictions, then score the saved forecasts."""
    ref = fingerprint(source / "manifest.json", PAYLOAD_LIMIT)
    if ref["sha256"] != MANIFEST_SHA:
        raise ValueError("expected the accepted Phase 2B.2 manifest")
    manifest = json.loads((source / "manifest.json").read_text())
    if (config.forecast.lookback_hours, config.forecast.horizon_hours) != (48, 1):
        raise ValueError("expected 48 hourly inputs and one-hour horizon")
    out = create_run_dir(Path(config.experiment.output_dir), "point-baselines")
    comparison, skills, subsets, validation = [], [], [], {}
    inputs = {"manifest": ref}
    with run_logger(out) as logger, (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["client_id", "baseline_name", "partition", "forecast_origin", "target_timestamp",
                         "actual_kW", "predicted_kW", "signed_error_kW", "absolute_error_kW", "squared_error_kW2"])
        for client in CLIENTS:
            info = manifest["clients"][client]
            file = source / info["artifact"]["path"]
            inputs[client] = fingerprint(file, PAYLOAD_LIMIT)
            if inputs[client] != info["artifact"]:
                raise ValueError(f"client archive fingerprint mismatch: {client}")
            sd = info["scaler"]["sd"]
            stop = info["slices"]["expert_validation"][1]
            with zipfile.ZipFile(file) as archive:
                x = _prefix(archive, "X_raw", stop)
                ts = _prefix(archive, "target_timestamps", stop)
                origins = _prefix(archive, "forecast_origins", stop)
                if np.any(ts - origins != STEP) or np.any(np.diff(ts) <= np.timedelta64(0, "s")):
                    raise ValueError("invalid target chronology")
                issued = out / f"{client}_issued.npz"
                np.savez_compressed(issued, forecast_origin=origins, target_timestamp=ts,
                                    **{model: predict(x, model) for model in MODELS})
                y = _prefix(archive, "y_raw", stop)
            with np.load(issued) as saved:
                for part in PARTITIONS:
                    sl = slice(*info["slices"][part])
                    a, times = y[sl], ts[sl]
                    predictions = {model: saved[model][sl] for model in MODELS}
                    scores = {}
                    for model, p in predictions.items():
                        row = _scores(a, p, sd)
                        scores[model] = row
                        comparison.append(dict(client_id=client, partition=part, baseline_name=model, **row))
                        errors = metrics.residual(a, p)
                        writer.writerows((client, model, part, *values) for values in
                                         zip(origins[sl], times, a, p, errors, abs(errors), errors**2, strict=True))
                        if client == "MT_131":
                            for label, mask in (("zero", a == 0), ("positive", a > 0)):
                                subset = _scores(a[mask], p[mask], sd) if mask.any() else {"number_of_forecasts": 0}
                                subsets.append(dict(partition=part, baseline_name=model, target_group=label, **subset))
                    skills.append(dict(client_id=client, partition=part, **{
                        key: metrics.relative_skill(scores["seasonal_naive"][key], scores["persistence"][key])
                        for key in ("MAE_kW", "RMSE_kW")}))
                    if part == "expert_validation":
                        validation[client] = times, a, predictions
        write_table(out / "comparison.csv", comparison)
        write_table(out / "seasonal_skill.csv", skills)
        write_table(out / "MT_131_target_groups.csv", subsets)
        macro = []
        for part in PARTITIONS:
            for model in MODELS:
                rows = [r for r in comparison if (r["partition"], r["baseline_name"]) == (part, model)]
                macro.append(dict(partition=part, baseline_name=model, **{
                    key: np.mean([r[key] for r in rows]) for key in ("normalized_MAE", "normalized_RMSE")}))
        write_table(out / "macro.csv", macro)
        from aegisloop.baseline_figures import plot_validation

        week = plot_validation(out, validation, comparison)
        metadata = dict(config=asdict(config), source=str(source), input_fingerprints=inputs,
                        partitions=PARTITIONS, models=MODELS, week_start=str(week), seed_used=None,
                        python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
        logger.info("baselines_complete", extra={"details": {"directory": str(out)}})
    return out
