import numpy as np
import pytest

from aegisloop.model_ready import ClientScaler
from aegisloop.ridge import RidgeExpert


def test_known_lags_ols_and_prediction_units(tmp_path):
    x = np.random.default_rng(91).normal(size=(160, 48))
    y = 3.5 + 2 * x[:, -1] - .5 * x[:, 24]
    model = RidgeExpert.fit(x, y, 0.)
    expected = np.zeros(48)
    expected[[47, 24]] = [2, -.5]
    np.testing.assert_allclose(model.coefficients, expected, atol=1e-12)
    assert model.intercept == pytest.approx(3.5)
    np.testing.assert_allclose(model.predict_normalized(x), y)
    reference = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    np.testing.assert_allclose(np.r_[model.intercept, model.coefficients], reference, atol=1e-12)
    ridge = RidgeExpert.fit(x, y, 1e-9)
    np.testing.assert_allclose(ridge.predict_normalized(x), y, atol=1e-9)
    scaler = ClientScaler("synthetic", 1., 4., len(y), "a", "b", "sha")
    raw = model.predict_kw(x, scaler)
    np.testing.assert_allclose(raw, 1 + 4*y)
    assert raw.min() < 0
    path = tmp_path / "model.json"
    model.save(path)
    np.testing.assert_array_equal(RidgeExpert.load(path).predict_kw(x, scaler), raw)


def test_orthogonal_shrinkage_and_intercept():
    x = np.vstack([np.eye(48), -np.eye(48)]) + 2
    w = np.arange(48) / 48
    y = 10 + x @ w
    for alpha in (1, 4):
        model = RidgeExpert.fit(x, y, alpha)
        expected = w * 2 / (2 + alpha)
        np.testing.assert_allclose(model.coefficients, expected, atol=1e-12)
        assert model.intercept == pytest.approx(y.mean() - 2 * expected.sum())


def test_collinear_analytic_solution_and_constant_target():
    v = np.array([-1., 0, 1])
    x = np.zeros((3, 48))
    x[:, :2] = np.column_stack([v, 2*v])
    # For alpha=2 the two normal equations reduce to 4a+4b=6, 4a+10b=12.
    model = RidgeExpert.fit(x, 7 + 3*v, 2.)
    np.testing.assert_allclose(model.coefficients[:2], [.5, 1.])
    assert model.intercept == pytest.approx(7)
    constant = RidgeExpert.fit(x, np.full(3, 12.), 1e5)
    np.testing.assert_array_equal(constant.coefficients, np.zeros(48))
    assert constant.intercept == 12


@pytest.mark.parametrize("alpha", [-1, np.nan, np.inf, [1], True, "1"])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        RidgeExpert.fit(np.ones((2, 48)), np.ones(2), alpha)


@pytest.mark.parametrize("x,y", [(np.empty((0, 48)), []), (np.ones(48), [1]), (np.ones((3, 47)), [1]*3),
                                 (np.ones((3, 48)), [[1]]*3), (np.ones((2, 48)), [1, np.nan]),
                                 (np.full((1, 48), np.inf), [1])])
def test_invalid_data(x, y):
    with pytest.raises(ValueError):
        RidgeExpert.fit(x, y, 1.)
