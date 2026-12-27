"""Post-selection Ridge prefix diagnostics with a constant per-sample penalty."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from aegisloop import baselines, metrics
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.model_ready import ClientScaler
from aegisloop.ridge import RidgeExpert
from aegisloop.ridge_training import FRACTIONS, PARTS, check_chronology, macro
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import write_table


def prefix_alpha(alpha: float, count: int, total: int) -> float:
    if not 0 < count <= total or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("expected a positive selected alpha and valid prefix count")
    return alpha * (count / total)


def verify_full(model: RidgeExpert, accepted: RidgeExpert) -> None:
    if (model.alpha != accepted.alpha or model.intercept != accepted.intercept
            or not np.array_equal(model.coefficients, accepted.coefficients)):
        raise ValueError("full-prefix fit differs from the accepted model")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _figure(path: Path, client: str, fixed: list[dict], scaled: list[dict]) -> None:
    fig = Figure(figsize=(10, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.suptitle(f"{client} | Post-selection coefficient training-size diagnostics")
    for col, (label, rows) in enumerate((("Fixed raw alpha", fixed), ("Constant alpha per sample", scaled))):
        axes[0,col].set_title(label)
        for i, metric in enumerate(("RMSE_kW", "MAE_kW")):
            ax = axes[i,col]
            for part, legend in zip(PARTS, ("Fit", "Validation")):
                points = [r for r in rows if r["partition"] == part]
                ax.plot([int(r["fit_n"]) for r in points], [float(r[metric]) for r in points], "o-", label=legend)
            ax.set_ylabel(metric.replace("_kW", " (kW)"))
            ax.legend()
        axes[1,col].set_xlabel("Earliest expert-fit samples")
    fig.savefig(path, dpi=150)


def run_revision(config: Config, original: Path) -> Path:
    """Read accepted models and original curves. Publish only new diagnostics."""
    meta = json.loads((original/"metadata.json").read_text())
    source = Path(meta["source"])
    manifest_ref = fingerprint(source/"manifest.json", PAYLOAD_LIMIT)
    if manifest_ref["sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("expected accepted Phase 2B.2 manifest")
    manifest = json.loads((source/"manifest.json").read_text())
    fixed = _rows(original/"learning.csv")
    selections = {r["client"]:r for r in _rows(original/"selection.csv")}
    out = create_run_dir(Path(config.experiment.output_dir), "ridge-revision")
    corrected, checks = [], []
    with run_logger(out) as logger:
        for client in baselines.CLIENTS:
            selection = selections[client]
            path = original/selection["path"]
            before = fingerprint(path, PAYLOAD_LIMIT)
            if before["sha256"] != selection["sha256"]:
                raise ValueError("accepted selected model fingerprint mismatch")
            accepted = RidgeExpert.load(path)
            info = manifest["clients"][client]
            scaler = ClientScaler(**info["scaler"])
            archive = source/info["artifact"]["path"]
            if fingerprint(archive, PAYLOAD_LIMIT) != info["artifact"]:
                raise ValueError("source archive fingerprint mismatch")
            start, n = info["slices"][PARTS[0]]
            boundary, stop = info["slices"][PARTS[1]]
            if start != 0 or boundary != n or n != 12005 or scaler.client_id != client:
                raise ValueError("unexpected expert fit or validation slice")
            with zipfile.ZipFile(archive) as f:
                t = baselines._prefix(f,"target_timestamps", stop)
                origins = baselines._prefix(f,"forecast_origins", stop)
                check_chronology(t, origins, n, manifest["development_blocks"])
                x = baselines._prefix(f,"X_normalized", stop)
                yfit = baselines._prefix(f,"y_normalized", n)
                fits = []
                for fraction in FRACTIONS:
                    k = int(n*fraction)
                    alpha = prefix_alpha(accepted.alpha, k, n)
                    model = RidgeExpert.fit(x[:k], yfit[:k], alpha)
                    pred = model.predict_kw(x, scaler)
                    issued = out/f"{client}_{k}.npz"
                    np.savez_compressed(issued, fit=pred[:k], validation=pred[n:])
                    if k == n:
                        verify_full(model, accepted)
                        with np.load(original/f"{client}_prefix_{n}.npz") as old:
                            if not (np.array_equal(pred[:n],old["fit"]) and np.array_equal(pred[n:],old["validation"])):
                                raise ValueError("fixed and scaled full-prefix predictions differ")
                    fits.append((fraction, k, model, issued))
                actual = baselines._prefix(f,"y_raw",stop)
                for fraction, k, model, issued in fits:
                    alpha = model.alpha
                    with np.load(issued) as saved:
                        for part, key, sl in ((PARTS[0],"fit",slice(k)),(PARTS[1],"validation",slice(n,stop))):
                            forecasts = saved[key]
                            mae = metrics.mae(actual[sl], forecasts)
                            rmse = metrics.rmse(actual[sl], forecasts)
                            corrected.append(dict(client=client, partition=part, fit_n=k, fraction=fraction,
                                selected_alpha=accepted.alpha, prefix_alpha=alpha, alpha_per_sample=alpha/k,
                                MAE_kW=mae, RMSE_kW=rmse, normalized_MAE=mae/scaler.sd, normalized_RMSE=rmse/scaler.sd,
                                coefficient_norm=np.linalg.norm(model.coefficients),
                                weight_distance=np.linalg.norm(model.coefficients-accepted.coefficients)))
            _figure(out/f"{client}.png", client, [r for r in fixed if r["client"]==client],
                    [r for r in corrected if r["client"]==client])
            after = fingerprint(path,PAYLOAD_LIMIT)
            if before != after:
                raise ValueError("selected model changed during diagnostic")
            checks.append(dict(client=client, before_sha256=before["sha256"], after_sha256=after["sha256"],
                               full_prefix_rows_verified=stop))
        comparisons = _rows(original/"comparison.csv")
        for r in comparisons:
            for key in ("normalized_MAE","normalized_RMSE"):
                r[key] = float(r[key])
        write_table(out/"macro.csv", macro(comparisons))
        write_table(out/"scaled.csv", corrected)
        write_table(out/"verification.csv", checks)
        (out/"metadata.json").write_text(json.dumps(dict(original=str(original), source=str(source),
            manifest=manifest_ref, versions=meta["versions"], seed_used=None), indent=2))
        logger.info("ridge_revision_verified", extra={"details":{"directory":str(out)}})
    return out
