from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from aegisloop import mlp_calibration as cal
from aegisloop.model_ready import ClientScaler


def test_analytical_and_constrained_gaussian_optima():
    y,m,s = np.array([1.,-2.,4.]),np.array([0.,1.,2.]),np.array([1.,2.,.5])
    def loss(c):
        return np.mean(np.log(c*s)+.5*((y-m)/(c*s))**2)
    for lower in (.1,4.):
        numeric = minimize_scalar(loss,bounds=(lower,10.),method="bounded")
        fit = cal.fit_multiplier(y,m,s,lower)
        assert numeric.x==pytest.approx(fit["selected"],abs=1e-5)
        assert fit["bound_active"]==(lower==4.)
        same = cal.fit_multiplier(3*y+50,3*m+50,3*s,lower)
        assert same==fit
    fit = cal.fit_multiplier(m,m,s,1.)
    assert fit["original_rms"]==fit["calibrated_rms"]==0
    assert fit["selected"]==1. and fit["bound_active"]


@pytest.mark.parametrize("scales",[[0.,1.],[np.inf,1.],[-1.,1.],[1.]])
def test_invalid_distribution_rejected(scales):
    with pytest.raises(ValueError):
        cal.fit_multiplier([1.,2.],[0.,0.],scales,1.)


def test_sample_weighted_scores_and_counts():
    scaler = ClientScaler("fixture",10.,2.,3,"start","end","fixture")
    y = np.array([1.,0.,3.])
    mu,sd = np.zeros(3),np.ones(3)
    def score(i):
        return cal.diagnostics(y[i],scaler.inverse_mean(y[i]),mu[i],sd[i],scaler)
    all_rows,one,two = [score(i) for i in (slice(None),slice(1),slice(1,None))]
    for k in ("nll_z","crps_z","coverage90","width90_kw","p_negative"):
        assert all_rows[k]==pytest.approx((one[k]+2*two[k])/3)
    assert sum(all_rows[f"pit_bin_{i}"] for i in range(10))==3


def test_invalid_partition_bounds_rejected_before_opening():
    for bounds in ((0,2557),(14635,17193),(17192,19749)):
        with pytest.raises(ValueError,match="boundaries"):
            cal.rows((Path("absent"),*bounds),"y_raw")


def test_accepted_local_roundtrip_and_access_order(tmp_path,monkeypatch):
    plan = cal.read(cal.PROTOCOL)
    if not (Path("runs")/plan["selection_run"]).exists():
        pytest.skip("Accepted local research artifacts unavailable")
    before = {r["client"]:cal.digest(Path(r["checkpoint"])) for r in cal.selection(plan)}
    monkeypatch.setattr(cal,"create_run_dir",lambda *_:tmp_path)
    from aegisloop import mlp_calibration_figures
    monkeypatch.setattr(mlp_calibration_figures,"plot",lambda *_:None)
    read_rows = cal.rows
    def guarded(paths,key):
        assert paths[1:]==(14635,17192)
        assert (tmp_path/"protocol.json").exists()
        if key.startswith("y_"):
            assert len(list(tmp_path.glob("*_issued.npz")))==4
        return read_rows(paths,key)
    monkeypatch.setattr(cal,"rows",guarded)
    cal.run()
    for row in cal.selection(plan):
        client = row["client"]
        path = tmp_path/f"{client}_calibrated.json"
        expert = cal.CalibratedMLP.load(path)
        assert all(not p.requires_grad for p in expert.model.parameters())
        assert before[client]==cal.digest(Path(row["checkpoint"]))
        record = cal.read(path)
        record["checkpoint_sha256"]="invalid"
        cal.save(path,record)
        with pytest.raises(ValueError):
            cal.CalibratedMLP.load(path)
