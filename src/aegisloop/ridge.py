"""Per-client autoregressive point forecasts on standardized 48-hour histories."""

import json
import platform
import time
import zipfile
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import Ridge

from aegisloop import baselines, metrics
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.model_ready import WIDTH, ClientScaler
from aegisloop.run_logging import create_run_dir, run_logger


def _history(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != WIDTH or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite, nonempty (N, 48) normalized histories")
    return x


def _strength(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite nonnegative real number")
    return float(alpha)


@dataclass(frozen=True)
class RidgeExpert:
    """Fitted weights in oldest-first order and an unpenalized intercept."""

    coefficients: np.ndarray
    intercept: float
    alpha: float

    def __post_init__(self) -> None:
        _strength(self.alpha)
        if self.coefficients.shape != (WIDTH,) or not np.isfinite(self.coefficients).all():
            raise ValueError("expected 48 finite coefficients")
        if np.ndim(self.intercept) != 0 or not np.isfinite(self.intercept):
            raise ValueError("invalid intercept")

    @classmethod
    def fit(cls, X_normalized: np.ndarray, y_normalized: np.ndarray, alpha: float) -> "RidgeExpert":
        x = _history(X_normalized)
        y = np.asarray(y_normalized, dtype=np.float64)
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("expected one finite normalized target per history")
        alpha = _strength(alpha)
        if alpha == 0:
            x_mean, y_mean = x.mean(axis=0), y.mean()
            weights = np.linalg.lstsq(x - x_mean, y - y_mean, rcond=None)[0]
            return cls(weights, float(y_mean - x_mean @ weights), alpha)
        model = Ridge(alpha=alpha, solver="svd", fit_intercept=True).fit(x, y)
        return cls(model.coef_, float(model.intercept_), alpha)

    def predict_normalized(self, X_normalized: np.ndarray) -> np.ndarray:
        return self.intercept + _history(X_normalized) @ self.coefficients

    def predict_kw(self, X_normalized: np.ndarray, frozen_client_scaler: ClientScaler) -> np.ndarray:
        return frozen_client_scaler.inverse_point(self.predict_normalized(X_normalized))

    def save(self, path: Path, metadata: dict | None = None) -> None:
        record = dict(version=1, coefficients=self.coefficients.tolist(), intercept=self.intercept,
                      alpha=self.alpha, metadata=metadata or {})
        path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "RidgeExpert":
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["version"] != 1:
            raise ValueError("unknown Ridge artifact version")
        return cls(np.array(record["coefficients"], dtype=np.float64), record["intercept"], record["alpha"])


def run_ridge_smoke(config: Config, source: Path, client: str = "MT_313", alpha: float = 1.) -> Path:
    """Read only the selected client's fitting prefix and verify the serialized point expert."""
    if (config.forecast.lookback_hours, config.forecast.horizon_hours) != (WIDTH, 1):
        raise ValueError("expected 48 hourly inputs and a one-hour horizon")
    ref = fingerprint(source / "manifest.json", PAYLOAD_LIMIT)
    if ref["sha256"] != baselines.MANIFEST_SHA:
        raise ValueError("expected the accepted Phase 2B.2 manifest")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    info = manifest["clients"][client]
    archive = source / info["artifact"]["path"]
    archive_ref = fingerprint(archive, PAYLOAD_LIMIT)
    if archive_ref != info["artifact"]:
        raise ValueError("client archive fingerprint mismatch")
    scaler = ClientScaler(**info["scaler"])
    start, stop = info["slices"]["expert_fit"]
    if start != 0 or scaler.client_id != client:
        raise ValueError("invalid fitting prefix or scaler identity")
    with zipfile.ZipFile(archive) as data:
        x = baselines._prefix(data, "X_normalized", stop)
        y = baselines._prefix(data, "y_normalized", stop)
        times = baselines._prefix(data, "target_timestamps", stop)
        actual = baselines._prefix(data, "y_raw", stop)
    block = next(b for b in manifest["development_blocks"] if b["name"] == "expert_fit")
    if (np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, "s"))
            or times[0] < np.datetime64(block["start"]) or times[-1] >= np.datetime64(block["end_exclusive"])):
        raise ValueError("invalid fitting target timestamps")
    out = create_run_dir(Path(config.experiment.output_dir), "ridge-smoke")
    with run_logger(out) as logger:
        begin = time.perf_counter()
        fitted = RidgeExpert.fit(x, y, alpha)
        seconds = time.perf_counter() - begin
        model_path = out / "ridge.json"
        metadata = dict(client_id=client, partition="expert_fit", count=stop,
                        first_target=str(times[0]), last_target=str(times[-1]), scaler=asdict(scaler),
                        source=str(source), manifest=ref, archive=archive_ref, random_seed_used=None,
                        solver="svd" if alpha else "lstsq", python=platform.python_version(),
                        sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__)
        fitted.save(model_path, metadata)
        restored = RidgeExpert.load(model_path)
        predicted = restored.predict_kw(x, scaler)
        if not np.array_equal(predicted, fitted.predict_kw(x, scaler)):
            raise ValueError("saved model predictions differ")
        scores = dict(fit_seconds=seconds, training_mae_kw=metrics.mae(actual, predicted),
                      training_rmse_kw=metrics.rmse(actual, predicted), negative_predictions=int(sum(predicted < 0)),
                      coefficient_norm=float(np.linalg.norm(restored.coefficients)), coefficient_shape=list(restored.coefficients.shape),
                      verified_rows=len(predicted), artifact=fingerprint(model_path, PAYLOAD_LIMIT))
        (out / "diagnostics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        logger.info("ridge_smoke_verified", extra={"details": {"directory": str(out), **scores}})
    return out
