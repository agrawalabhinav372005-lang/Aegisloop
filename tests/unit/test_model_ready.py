import numpy as np
import pytest

from aegisloop.model_ready import EPSILON, FEATURES, fit_scaler, gate_features
from aegisloop.windows import Series


def series(values):
    times = np.datetime64("2011-01-01T00") + np.arange(5) * np.timedelta64(1, "h")
    return Series(times, np.array(["expert_fit"] * 4 + ["expert_validation"]), np.array(values))


def test_unique_fit_hours_and_gaussian_units():
    observations = series([2., np.nan, 4., 6., 900.])
    scaler = fit_scaler("MT_001", observations, "source")
    assert (scaler.mean, scaler.count, scaler.source_sha256) == (4., 3, "source")
    assert scaler.sd == pytest.approx(np.sqrt(8 / 3))
    assert (scaler.fit_start, scaler.fit_end) == tuple(map(str, observations.timestamps[[0, 3]]))
    z = scaler.normalize([2., 4., 6.])
    np.testing.assert_allclose(z, [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    np.testing.assert_allclose(scaler.inverse_point(z), [2, 4, 6])
    assert scaler.inverse_mean(2) == pytest.approx(4 + 2 * scaler.sd)
    assert scaler.inverse_sd(2) == pytest.approx(2 * scaler.sd)
    assert scaler.inverse_variance(4) == pytest.approx(4 * scaler.sd ** 2)
    observations.demand[-1] *= -100
    assert fit_scaler("MT_001", observations, "source") == scaler


@pytest.mark.parametrize("delta", [0., 1e-14])
def test_degenerate_fit_fails(delta):
    with pytest.raises(ValueError, match="near-zero"):
        fit_scaler("A", series([1., 1., 1., 1. + delta, 9.]), "sha")


def test_feature_schema_and_reference_values():
    assert FEATURES == ("mean", "population_sd", "slope_per_hour", "pearson_lag1",
                        "pearson_lag24", "latest_difference", "last6_sd_over_full_sd_plus_epsilon")
    i = np.arange(48)
    x = np.stack([3 + 2 * i, np.sin(i) + np.cos(i / 4), np.full(48, 0.1),
                  np.r_[np.zeros(24), i[:24]]])
    actual = gate_features(x)
    assert actual.shape == (4, 7)
    assert actual[0, 2] == pytest.approx(2)
    for row, observed in zip(x[:2], actual[:2]):
        expected = [np.mean(row), np.std(row), np.polyfit(i, row, 1)[0],
                    np.corrcoef(row[:-1], row[1:])[0, 1], np.corrcoef(row[:-24], row[24:])[0, 1],
                    row[-1] - row[-2], np.std(row[-6:]) / (np.std(row) + EPSILON)]
        np.testing.assert_allclose(observed, expected)
    np.testing.assert_allclose(actual[2], [0.1, 0, 0, 0, 0, 0, 0])
    assert actual[3, 4] == 0
