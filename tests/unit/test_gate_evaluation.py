"""Evaluation guards and numerical examples without reading real validation targets."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from aegisloop import gate_evaluation as ev
from aegisloop import gate_freeze as freeze
from aegisloop.mlp_screen import read


def test_misaligned_origins_and_targets():
    t = np.datetime64("2013-04-12T19") + np.arange(freeze.COUNT)*ev.phase.STEP
    origins = t - ev.phase.STEP
    ev.check_alignment(t, origins, t.copy(), origins.copy())
    for times, issue in ((t[::-1], origins), (t, origins+ev.phase.STEP), (t[:-1], origins[:-1])):
        with pytest.raises(ValueError, match="alignment"):
            ev.check_alignment(times, issue, t, origins)


def test_macro_is_equal_client_and_requires_every_model():
    clients = ["MT_313", "MT_131"]
    rows = [dict(client=c, model="dynamic", number_of_forecasts=n, **dict.fromkeys(ev.METRICS, v))
            for c, n, v in zip(clients, [1, 99], [1., 3.])]
    macro = ev.aggregate(rows, clients, ["dynamic"])
    assert macro[0]["crps_z"] == 2. and macro[1]["crps_z"] == 1.
    with pytest.raises(ValueError, match="Incomplete"):
        ev.aggregate(rows[:1], clients, ["dynamic"])
    with pytest.raises(ValueError, match="Incomplete"):
        ev.aggregate(rows[:1]*2, clients, ["dynamic"])


def test_dynamic_distribution_against_cdf_integral():
    m = np.array([[-2., 3.]])
    sd = np.array([[.8, 1.2]])
    w = np.array([[.2, .8]])
    y = np.array([1.])
    mu = (m*w).sum(1)
    var = (w*(sd**2+(m-mu[:,None])**2)).sum(1)
    q = freeze.quantiles(m, sd, w)
    frozen = dict(means_z=m, scales_z=sd, logits=np.log(w), weights=w, mean_z=mu,
                  variance_z=var, quantiles_z=q)
    _, bounds, nll, crps = ev._scores("dynamic", y, frozen, {}, {})
    def cdf(x):
        return (w*ndtr((x-m)/sd)).sum()
    expected = quad(lambda x: cdf(x)**2, -np.inf, y[0])[0] + quad(lambda x: (1-cdf(x))**2, y[0], np.inf)[0]
    assert crps[0] == pytest.approx(expected, abs=1e-10)
    assert nll[0] == pytest.approx(-np.log((ev.norm.pdf(y, m, sd)*w).sum()))
    assert ev._intervals(bounds)[90][0][0] == q[0,0]
    frozen["weights"] = w[:,::-1]
    with pytest.raises(AssertionError):
        ev._scores("dynamic", y, frozen, {}, {})


def test_constant_identity_mismatch(monkeypatch):
    plan = read(ev.CONFIG)
    monkeypatch.setattr(ev, "table", lambda path: [dict(client="MT_313", partition="train", model="constant",
        ridge_weight=.62 if path.name=="baseline_scores.csv" else .70, count=1667 if path.name=="baseline_scores.csv" else 2381)])
    monkeypatch.setattr(ev, "read", lambda path: {"MT_313":{"ridge_weight":.70}})
    with pytest.raises(ValueError, match="Constant weight"):
        ev.constant_weights(plan)


def test_no_access_before_verification(monkeypatch):
    def fail(*args):
        raise ValueError("Rejected freeze")
    monkeypatch.setattr(freeze, "verify_gate_freeze", fail)
    monkeypatch.setattr(freeze, "validation_targets", lambda *_: pytest.fail("Unexpected target read"))
    monkeypatch.setattr(ev, "_issue", lambda *_: pytest.fail("Unexpected forecast issuance"))
    monkeypatch.setattr(ev, "digest", lambda path: ev.PROTOCOL_SHA if path == ev.CONFIG else read(ev.CONFIG)["freeze_sha256"])
    with pytest.raises(ValueError, match="Rejected freeze"):
        ev.run()
