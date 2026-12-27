"""Calibrate a frozen Gaussian scale around each Phase 3.1A point rule."""

import json
import platform
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from aegisloop import baselines
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.gaussian import gaussian_scores, interval90, interval_scores, negative_probability
from aegisloop.metrics import residual
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import STEP, write_table

PARTITION = "expert_calibration"


@dataclass(frozen=True)
class GaussianBaseline:
    client_id: str
    baseline_id: str
    scale_kw: float

    def __post_init__(self) -> None:
        if self.baseline_id not in baselines.MODELS or not np.isfinite(self.scale_kw) or self.scale_kw <= 0:
            raise ValueError("invalid frozen Gaussian baseline")

    def predict(self, history_kw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the original point means and a matching vector of frozen scales."""
        means = baselines.predict(history_kw, self.baseline_id)
        return means, np.full_like(means, self.scale_kw)

    @classmethod
    def load(cls, path: Path) -> "GaussianBaseline":
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["partition"] != PARTITION or record["version"] != 1:
            raise ValueError("unknown calibration artifact")
        return cls(record["client_id"], record["baseline_id"], record["scale_kw"])


def fit_scale(actual: np.ndarray, means: np.ndarray, training_sd: float, fraction: float) -> dict:
    """Estimate fixed-mean Gaussian RMS with a lower bound in kW."""
    if not np.isfinite([training_sd, fraction]).all() or min(training_sd, fraction) <= 0:
        raise ValueError("training SD and floor fraction must be finite and positive")
    errors = residual(actual, means)
    rms = float(np.sqrt(np.mean(errors**2)))
    floor = float(training_sd * fraction)
    if not np.isfinite([rms, floor]).all() or floor <= 0:
        raise ValueError("unrepresentable calibration scale or floor")
    return dict(sample_count=len(errors), rms_kw=rms, centered_sd_kw=float(errors.std()),
                bias_kw=float(errors.mean()), floor_kw=floor, floor_used=rms < floor,
                scale_kw=max(rms, floor))


def run_calibration(config: Config, source: Path, floor_fraction: float = .001) -> Path:
    """Issue calibration means, fit scales and save in-sample diagnostics."""
    if not np.isfinite(floor_fraction) or floor_fraction <= 0:
        raise ValueError("scale floor fraction must be finite and positive")
    if (config.forecast.lookback_hours, config.forecast.horizon_hours) != (48, 1):
        raise ValueError("expected 48 hourly inputs and one-hour horizon")
    ref = fingerprint(source / "manifest.json", PAYLOAD_LIMIT)
    if ref["sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("expected the accepted Phase 2B.2 manifest")
    manifest = json.loads((source / "manifest.json").read_text())
    out = create_run_dir(Path(config.experiment.output_dir), "baseline-calibration")
    diagnostics = []
    with run_logger(out) as logger:
        for client in baselines.CLIENTS:
            info = manifest["clients"][client]
            path = source / info["artifact"]["path"]
            archive_ref = fingerprint(path, PAYLOAD_LIMIT)
            if archive_ref != info["artifact"]:
                raise ValueError(f"client archive fingerprint mismatch: {client}")
            start, stop = info["slices"][PARTITION]
            issued = out / f"{client}_issued.npz"
            with zipfile.ZipFile(path) as archive:
                x = baselines._prefix(archive, "X_raw", stop)[start:]
                times = baselines._prefix(archive, "target_timestamps", stop)[start:]
                origins = baselines._prefix(archive, "forecast_origins", stop)[start:]
                if np.any(times - origins != STEP) or np.any(np.diff(times) <= np.timedelta64(0, "s")):
                    raise ValueError("invalid calibration chronology")
                np.savez_compressed(issued, target_timestamps=times, forecast_origins=origins,
                                    **{m: baselines.predict(x, m) for m in baselines.MODELS})
                actual = baselines._prefix(archive, "y_raw", stop)[start:]
            with np.load(issued) as saved:
                for model in baselines.MODELS:
                    means = saved[model]
                    fitted = fit_scale(actual, means, info["scaler"]["sd"], floor_fraction)
                    artifact = out / f"{client}_{model}.json"
                    record = dict(version=1, client_id=client, baseline_id=model, partition=PARTITION,
                                  scale_kw=fitted["scale_kw"], floor_fraction=floor_fraction,
                                  training_sd_kw=info["scaler"]["sd"], manifest=ref, archive=archive_ref,
                                  lookback_hours=48, horizon_hours=1)
                    artifact.write_text(json.dumps(record, indent=2), encoding="utf-8")
                    mu, sd = GaussianBaseline.load(artifact).predict(x)
                    if not np.array_equal(mu, means):
                        raise ValueError("frozen baseline disagrees with issued means")
                    coverage, width = interval_scores(actual, *interval90(mu, sd))
                    nll, crps = gaussian_scores(actual, mu, sd)
                    diagnostics.append(dict(client_id=client, baseline_id=model, partition=PARTITION,
                                            evaluation="in_sample_calibration", **fitted, coverage90=coverage,
                                            width90_kw=width, mean_negative_probability=negative_probability(mu, sd).mean(),
                                            mean_nll=nll.mean(), mean_crps_kw=crps.mean()))
        write_table(out / "in_sample_calibration.csv", diagnostics)
        metadata = dict(source=str(source), python=platform.python_version(), numpy=np.__version__,
                        scipy=scipy.__version__, floor_fraction=floor_fraction, random_seed_used=None)
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
        logger.info("calibration_complete", extra={"details": {"directory": str(out)}})
    return out
