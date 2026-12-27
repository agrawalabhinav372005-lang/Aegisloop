"""Single-Gaussian forecast diagnostics in physical demand units."""

import numpy as np
from scipy.special import erf, ndtr, ndtri

from aegisloop.metrics import residual


def _parameters(mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = (np.asarray(a, dtype=np.float64) for a in (mean, scale))
    if mu.ndim != 1 or not mu.size or sd.shape != mu.shape:
        raise ValueError("expected matching nonempty Gaussian parameter vectors")
    if not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("Gaussian means must be finite and scales finite and positive")
    return mu, sd


def central_interval(mean: np.ndarray, scale: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < level < 1:
        raise ValueError("expected central probability between zero and one")
    mu, sd = _parameters(mean, scale)
    half_width = ndtri((1 + level) / 2) * sd
    return mu - half_width, mu + half_width


def interval90(mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central 90% predictive bounds in kW."""
    return central_interval(mean, scale, .9)


def interval_scores(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float]:
    """Inclusive empirical coverage and mean interval width."""
    above, below = residual(actual, lower), residual(upper, actual)
    width = residual(upper, lower)
    if np.any(width < 0):
        raise ValueError("reversed interval bounds")
    return float(np.mean((above >= 0) & (below >= 0))), float(width.mean())


def negative_probability(mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Predictive probability of demand below zero, one value per forecast."""
    mu, sd = _parameters(mean, scale)
    return ndtr(-mu / sd)


def gaussian_scores(actual: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-observation Gaussian negative log density and CRPS."""
    mu, sd = _parameters(mean, scale)
    error = residual(actual, mu)
    z = error / sd
    with np.errstate(over="ignore"):
        half_square = (.5 * z) * z
        nll = .5 * np.log(2 * np.pi) + np.log(sd) + half_square
        crps = (error * erf(z / np.sqrt(2))
                + sd * (np.sqrt(2 / np.pi) * np.exp(-half_square) - 1 / np.sqrt(np.pi)))
    return nll, crps
