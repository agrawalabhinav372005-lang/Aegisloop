"""Fit-only Ridge regularization paths and matched development diagnostics."""

import csv
import json
import platform
import time
import zipfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import sklearn

from aegisloop import baselines, metrics
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.eda import pearson
from aegisloop.model_ready import ClientScaler
from aegisloop.ridge import RidgeExpert
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import STEP, write_table

GRID = (0., .001, .01, .1, 1., 10., 100., 1000., 10000.)
FRACTIONS = (.1, .25, .5, .75, 1.)
PARTS = baselines.PARTITIONS


def winner(rows: list[dict]) -> float:
    """Minimize normalized validation RMSE among positive alphas, then alpha."""
    return min((r for r in rows if r["alpha"] > 0 and r["partition"] == PARTS[1]),
               key=lambda r: (r["normalized_RMSE"], r["alpha"]))["alpha"]


def aligned_acf(t: np.ndarray, residuals: np.ndarray, lag: int) -> tuple[float, int]:
    _, earlier, later = np.intersect1d(t + lag * STEP, t, assume_unique=True, return_indices=True)
    return pearson(residuals[earlier], residuals[later])


def matched_baseline(rows: list[dict], origins: np.ndarray, times: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Require exact row identity and target agreement within a client/model/split."""
    if (not np.array_equal([np.datetime64(r["forecast_origin"]) for r in rows], origins)
            or not np.array_equal([np.datetime64(r["target_timestamp"]) for r in rows], times)
            or not np.array_equal([float(r["actual_kW"]) for r in rows], y)):
        raise ValueError("baseline rows disagree with forecast origins, target times or demand")
    return np.array([float(r["predicted_kW"]) for r in rows])


def compare(actual: np.ndarray, forecasts: dict, sd: float) -> list[dict]:
    scores = {m: baselines._scores(actual, p, sd) for m, p in forecasts.items()}
    return [dict(model=m, **score, **{
        f"{metric}_skill_vs_{base}": metrics.relative_skill(score[metric], scores[base][metric])
        for base in baselines.MODELS for metric in ("MAE_kW", "RMSE_kW")})
        for m, score in scores.items()]


def macro(rows: list[dict]) -> list[dict]:
    result = []
    for part in PARTS:
        for model in ("ridge", *baselines.MODELS):
            group = [r for r in rows if r["model"] == model and r["partition"] == part]
            if sorted(r["client"] for r in group) != sorted(baselines.CLIENTS):
                raise ValueError("macro requires one score per client")
            keys = ("normalized_MAE", "normalized_RMSE")
            result.append(dict(partition=part, model=model, **{
                k: float(np.mean([r[k] for r in group])) if all(r[k] is not None for r in group) else None
                for k in keys}))
    return result


def check_chronology(times, origins, n, blocks):
    """Enforce both half-open partitions on nominal hourly target timestamps."""
    fit, val = (next(b for b in blocks if b["name"] == part) for part in PARTS)
    if (not 0 < n < len(times) or np.any(times-origins != STEP)
            or np.any(np.diff(times) <= np.timedelta64(0, "s"))
            or times[0] < np.datetime64(fit["start"])
            or times[n-1] >= np.datetime64(fit["end_exclusive"])
            or times[n] < np.datetime64(val["start"])
            or times[-1] >= np.datetime64(val["end_exclusive"])):
        raise ValueError("invalid target chronology")


def run_training(config: Config, source: Path, baseline_dir: Path) -> Path:
    manifest_ref = fingerprint(source / "manifest.json", PAYLOAD_LIMIT)
    if manifest_ref["sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("expected accepted Phase 2B.2 manifest")
    if (config.forecast.lookback_hours, config.forecast.horizon_hours) != (48, 1):
        raise ValueError("expected 48 hourly inputs and one-hour horizon")
    manifest = json.loads((source / "manifest.json").read_text())
    base_meta = json.loads((baseline_dir / "metadata.json").read_text())
    if base_meta["input_fingerprints"]["manifest"] != manifest_ref:
        raise ValueError("baseline source manifest mismatch")
    week = np.datetime64(base_meta["week_start"])
    val = next(b for b in manifest["development_blocks"] if b["name"] == PARTS[1])
    left, right = (np.datetime64(val[k], "s") for k in ("start", "end_exclusive"))
    edges = [left + (right-left)*i/4 for i in range(5)]
    base_refs = {name: fingerprint(baseline_dir/name, PAYLOAD_LIMIT) for name in ("metadata.json", "predictions.csv")}
    out = create_run_dir(Path(config.experiment.output_dir), "ridge-training")
    tables = defaultdict(list)
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__)
    records = defaultdict(list)
    with (baseline_dir/"predictions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            records[r["client_id"], r["partition"], r["baseline_name"]].append(r)
    with run_logger(out) as logger:
        for client in baselines.CLIENTS:
            info = manifest["clients"][client]
            scaler = ClientScaler(**info["scaler"])
            archive = source/info["artifact"]["path"]
            ref = fingerprint(archive, PAYLOAD_LIMIT)
            if ref != info["artifact"] or ref != base_meta["input_fingerprints"][client]:
                raise ValueError("client archive fingerprint mismatch")
            first, n = info["slices"][PARTS[0]]
            start, stop = info["slices"][PARTS[1]]
            if first or start != n or scaler.client_id != client:
                raise ValueError("invalid client or partition prefix")
            with zipfile.ZipFile(archive) as f:
                x = baselines._prefix(f, "X_normalized", stop)
                yfit = baselines._prefix(f, "y_normalized", n)
                times = baselines._prefix(f, "target_timestamps", stop)
                origins = baselines._prefix(f, "forecast_origins", stop)
                check_chronology(times, origins, n, manifest["development_blocks"])
                models, timings, issued = {}, {}, {}
                for alpha in GRID:
                    begin = time.perf_counter()
                    model = RidgeExpert.fit(x[:n], yfit, alpha)
                    timings[alpha] = time.perf_counter()-begin
                    models[alpha] = model
                    issued[str(alpha)] = model.predict_kw(x, scaler)
                path = out/f"{client}_issued.npz"
                np.savez_compressed(path, target_timestamps=times, forecast_origins=origins, **issued)
                y = baselines._prefix(f, "y_raw", stop)
            with np.load(path) as saved:
                predictions = {alpha: saved[str(alpha)] for alpha in GRID}
            sweep = []
            for alpha, model in models.items():
                p = predictions[alpha]
                for part, sl in zip(PARTS, (slice(0,n), slice(n,None))):
                    sweep.append(dict(client=client, alpha=alpha, partition=part, solver="svd" if alpha else "lstsq",
                                      fit_seconds=timings[alpha], norm=np.linalg.norm(model.coefficients),
                                      max_abs=abs(model.coefficients).max(), negative_count=int((p[sl]<0).sum()),
                                      negative_fraction=(p[sl]<0).mean(), **baselines._scores(y[sl], p[sl], scaler.sd)))
            tables["sweep"].extend(sweep)
            alpha = winner(sweep)
            best = models[alpha]
            mpath = out/f"{client}_selected.json"
            best.save(mpath, dict(client_id=client, solver="svd", partition=PARTS[0], count=n,
                                 first_target=str(times[0]), last_target=str(times[n-1]), versions=versions,
                                 selection="minimum validation normalized RMSE; exact ties use smaller positive alpha",
                                 manifest=manifest_ref, archive=ref, baseline_run=baseline_dir.name,
                                 baseline_files=base_refs, scaler=asdict(scaler)))
            p = predictions[alpha]
            if not np.array_equal(RidgeExpert.load(mpath).predict_kw(x, scaler), p):
                raise ValueError("saved model differs from issued predictions")
            valid_scores = {r["alpha"]:r["normalized_RMSE"] for r in sweep if r["partition"] == PARTS[1]}
            tables["selection"].append(dict(client=client, alpha=alpha, boundary=alpha in (GRID[1], GRID[-1]),
                                            ols_better=valid_scores[0.] < valid_scores[alpha],
                                            **fingerprint(mpath, PAYLOAD_LIMIT)))
            curve = []
            for fraction in FRACTIONS:
                k = max(1,int(n*fraction))
                partial = best if k == n else RidgeExpert.fit(x[:k], yfit[:k], alpha)
                cp = p if k == n else partial.predict_kw(x, scaler)
                # Persist the chronological prefix and fixed validation predictions used below.
                np.savez_compressed(out/f"{client}_prefix_{k}.npz", fit=cp[:k], validation=cp[n:])
                for part, sl in zip(PARTS, (slice(0,k),slice(n,None))):
                    curve.append(dict(client=client, fraction=fraction, fit_n=k, partition=part,
                                      weight_distance=np.linalg.norm(partial.coefficients-best.coefficients),
                                      **baselines._scores(y[sl], cp[sl], scaler.sd)))
            tables["learning"].extend(curve)
            blocks = []
            for part, sl in zip(PARTS, (slice(0,n),slice(n,None))):
                a, t = y[sl], times[sl]
                forecasts = {"ridge":p[sl]}
                for m in baselines.MODELS:
                    forecasts[m] = matched_baseline(records[client,part,m], origins[sl], t, a)
                for r in compare(a, forecasts, scaler.sd):
                    tables["comparison"].append(dict(client=client, partition=part, **r))
                if client == "MT_131":
                    for label, mask in (("zero", a==0), ("positive", a>0)):
                        for r in compare(a[mask], {m:v[mask] for m,v in forecasts.items()}, scaler.sd):
                            tables["target_groups"].append(dict(partition=part, group=label, **r))
                if part == PARTS[1]:
                    for i,(l,h) in enumerate(zip(edges, edges[1:]),1):
                        mask = (t>=l)&(t<h)
                        for r in compare(a[mask], {m:v[mask] for m,v in forecasts.items()}, scaler.sd):
                            blocks.append(dict(client=client, block=i, start=str(l), end_exclusive=str(h), **r))
            tables["blocks"].extend(blocks)
            acf = []
            for lag in range(1,169):
                r, count = aligned_acf(times[n:], y[n:]-p[n:], lag)
                acf.append(dict(client=client, lag=lag, pearson=r, valid_pairs=count))
            tables["acf"].extend(acf)
            from aegisloop.ridge_figures import diagnostics
            diagnostics(out, client, sweep, curve, best, blocks, acf, times[n:], y[n:], p[n:], week)
        tables["macro"] = macro(tables["comparison"])
        for name, rows in tables.items():
            write_table(out/f"{name}.csv",rows)
        (out/"metadata.json").write_text(json.dumps(dict(config=asdict(config), source=str(source),
            baseline_dir=str(baseline_dir), versions=versions, seed_used=None, week_start=str(week)),indent=2))
        logger.info("ridge_training_complete", extra={"details":{"directory":str(out)}})
    return out
