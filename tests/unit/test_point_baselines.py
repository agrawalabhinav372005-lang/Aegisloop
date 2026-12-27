import numpy as np
import pytest

from aegisloop import metrics
from aegisloop.baselines import predict
from aegisloop.baseline_figures import first_week


def test_manual_errors():
    a, p = np.array([100, 120, 150, 110]), np.array([90, 125, 130, 115])
    np.testing.assert_array_equal(metrics.residual(a, p), [10, -5, 20, -5])
    assert metrics.mae(a, p) == 10
    assert metrics.mse(a, p) == 137.5
    assert metrics.rmse(a, p) == np.sqrt(137.5)
    assert metrics.mean_signed_error(a, p) == 5
    assert metrics.normalized_mae(a, p, 2) == 5
    assert metrics.normalized_rmse(a, p, 2) == np.sqrt(137.5) / 2
    assert metrics.relative_skill(3, 4) == .25
    assert metrics.relative_skill(2, 0) is None
    assert metrics.relative_skill(0, 0) is None


@pytest.mark.parametrize("a,p", [([], []), ([1, 2], [1]), ([[1]], [1]), ([1], [[1]]),
                                 ([np.nan], [1]), ([1], [np.inf])])
def test_invalid_pairs(a, p):
    with pytest.raises(ValueError):
        metrics.mae(a, p)


def test_invalid_scales():
    for sd in (0, -1, np.nan, np.inf, [1]):
        with pytest.raises(ValueError):
            metrics.normalized_rmse([0], [1], sd)


def test_lags_and_batch_shape():
    x = np.stack([np.arange(48), np.arange(48)+100, np.zeros(48)])
    np.testing.assert_array_equal(predict(x, "persistence"), [47, 147, 0])
    np.testing.assert_array_equal(predict(x, "seasonal_naive"), [24, 124, 0])
    for bad in (x[0], x[:, :-1], x[:0], np.full((1, 48), np.nan)):
        with pytest.raises(ValueError):
            predict(bad, "persistence")


def test_week_skips_gap():
    t = np.arange(24 * 9) * np.timedelta64(1, "h") + np.datetime64("2012-01-01")
    assert first_week(np.delete(t, 2)) == t[24]
