"""NumPy reference metrics for paired point forecasts."""

import numpy as np


def residual(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Signed error in physical units. Positive values indicate underprediction."""
    a, p = (np.asarray(v, dtype=np.float64) for v in (actual, predicted))
    if a.ndim != 1 or a.shape != p.shape or not a.size:
        raise ValueError("expected matching nonempty one-dimensional arrays")
    if not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("actual and predicted must be finite")
    return a - p


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.abs(residual(actual, predicted)).mean())


def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.square(residual(actual, predicted)).mean())


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(mse(actual, predicted)))


def mean_signed_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(residual(actual, predicted).mean())


def _scalar(value: float) -> float:
    if np.ndim(value) != 0 or not np.isfinite(value):
        raise ValueError("expected a finite scalar")
    return float(value)


def _training_sd(value: float) -> float:
    value = _scalar(value)
    if value <= 0:
        raise ValueError("training SD must be positive")
    return value


def normalized_mae(actual: np.ndarray, predicted: np.ndarray, training_sd: float) -> float:
    return mae(actual, predicted) / _training_sd(training_sd)


def normalized_rmse(actual: np.ndarray, predicted: np.ndarray, training_sd: float) -> float:
    return rmse(actual, predicted) / _training_sd(training_sd)


def relative_skill(error: float, baseline_error: float) -> float | None:
    """Return the fractional error reduction, undefined for a perfect reference."""
    error, baseline_error = _scalar(error), _scalar(baseline_error)
    if min(error, baseline_error) < 0:
        raise ValueError("skill requires nonnegative losses")
    return 1 - error / baseline_error if baseline_error else None
