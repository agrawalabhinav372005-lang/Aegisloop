import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from aegisloop.calibration import GaussianBaseline, fit_scale
from aegisloop.gaussian import gaussian_scores, interval90, interval_scores, negative_probability
from aegisloop.model_ready import ClientScaler


def test_rms_and_frozen_mean():
    fit = fit_scale([4, 7], [1, 3], 10., .001)
    assert fit["scale_kw"] == pytest.approx(np.sqrt(12.5))
    assert fit["bias_kw"] == 3.5 and fit["centered_sd_kw"] == .5
    assert not fit["floor_used"]


def test_floor_and_constant_residuals():
    fit = fit_scale([1, 1], [1, 1], 8., .001)
    assert fit["scale_kw"] == .008 and fit["floor_used"]
    assert fit_scale([3, 3], [1, 1], 8., .001)["scale_kw"] == 2
    for scale in [0., -1., np.inf, np.nan]:
        with pytest.raises(ValueError):
            GaussianBaseline("MT_131", "persistence", scale)
        with pytest.raises(ValueError):
            fit_scale([0], [0], 8., scale)


def test_quantiles_coverage_and_support():
    mu, sd = np.array([0., 2., 4.]), np.full(3, 2.)
    lo, hi = interval90(mu, sd)
    np.testing.assert_allclose(lo, mu - 2 * 1.6448536269514722)
    np.testing.assert_allclose(hi, mu + 2 * 1.6448536269514722)
    coverage, width = interval_scores([lo[0], hi[1], hi[2]+1], lo, hi)
    assert coverage == 2/3 and width == pytest.approx(4 * 1.6448536269514722)
    np.testing.assert_allclose(negative_probability(mu, sd), norm.cdf(0, mu, sd))
    with pytest.raises(ValueError):
        interval_scores([0.], [1.], [-1.])


def test_reference_scores():
    a = np.array([0., 1., -2., 1e4])
    mu = np.array([0., 1.25, 3., 0.])
    sd = np.array([1., .75, 2., 1.])
    nll, crps = gaussian_scores(a, mu, sd)
    np.testing.assert_allclose(nll, -norm.logpdf(a, mu, sd))
    for y, m, s, observed in zip(a[:3], mu, sd, crps):
        left = quad(lambda x: norm.cdf(x, m, s)**2, -np.inf, y)[0]
        right = quad(lambda x: norm.sf(x, m, s)**2, y, np.inf)[0]
        assert observed == pytest.approx(left + right)
    assert crps[-1] == pytest.approx(1e4 - 1 / np.sqrt(np.pi))


def test_scale_units():
    scaler = ClientScaler("MT_161", 100., 8., 3, "start", "end", "sha")
    fit = fit_scale([100., 116.], [92., 100.], scaler.sd, .001)
    zfit = fit_scale(scaler.normalize([100., 116.]), scaler.normalize([92., 100.]), 1., .001)
    assert scaler.inverse_sd(zfit["scale_kw"]) == pytest.approx(fit["scale_kw"])
