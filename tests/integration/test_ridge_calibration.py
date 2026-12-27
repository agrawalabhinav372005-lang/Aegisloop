import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from aegisloop import baselines
from aegisloop.calibration import PARTITION, fit_scale
from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.gaussian import gaussian_scores
from aegisloop.model_ready import ClientScaler
from aegisloop.ridge import RidgeExpert
from aegisloop.ridge_calibration import ACCEPTED, GaussianRidge, check_times, run_calibration
from aegisloop.windows import STEP


def test_fixed_mean_units():
    assert fit_scale([1,4],[0,2],5,.001)["rms_kw"] == pytest.approx(np.sqrt(2.5))
    assert fit_scale([0],[0],5,.001)["scale_kw"] == .005
    rng = np.random.default_rng(12)
    x = rng.normal(size=(10,48))
    point = RidgeExpert(rng.normal(size=48), .5, 100.)
    scaler = ClientScaler("MT_313", 300., 5., 100, "a","b","sha")
    expert = GaussianRidge(point, scaler, 2.)
    mu, sd = expert.predict_distribution(x)
    m, s = expert.predict_kw(x)
    np.testing.assert_array_equal(m,point.predict_kw(x,scaler))
    np.testing.assert_allclose(s,sd*scaler.sd)
    y = rng.normal(size=10)
    nz, cz = gaussian_scores(y,mu,sd)
    nk, ck = gaussian_scores(scaler.inverse_point(y),m,s)
    np.testing.assert_allclose(ck,cz*scaler.sd)
    np.testing.assert_allclose(nk,nz+np.log(scaler.sd))


def test_issuance_boundary_reload_and_integrity(tmp_path, monkeypatch):
    c = "MT_313"
    base = tmp_path/"baseline"
    base.mkdir()
    t = np.datetime64("2011-01-01T00:00:00")+np.arange(2560)*STEP
    start, stop = 2, 2559
    block = dict(name=PARTITION,start=str(t[start]),end_exclusive=str(t[stop]))
    x = np.ones((len(t),48))
    y = np.full(len(t),3.)
    x[-1] = y[-1] = np.nan
    archive = tmp_path/f"{c}.npz"
    np.savez_compressed(archive,X_normalized=x,y_raw=y,target_timestamps=t,forecast_origins=t-STEP)
    scaler = ClientScaler(c,2.,1.,12000,"a","b","sha")
    ref = fingerprint(archive,PAYLOAD_LIMIT)
    info = dict(artifact=ref,scaler=asdict(scaler),slices={PARTITION:[start,stop]})
    manifest = tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(clients={c:info},development_blocks=[block])))
    mref = fingerprint(manifest,PAYLOAD_LIMIT)
    point = RidgeExpert(np.zeros(48),1.,100.)
    point_path = tmp_path/f"{c}_selected.json"
    point.save(point_path,dict(client_id=c,scaler=asdict(scaler),partition="expert_fit",count=12005,
                               manifest=mref,archive=ref))
    original = point_path.read_bytes()
    monkeypatch.setitem(ACCEPTED,c,(100.,fingerprint(point_path,PAYLOAD_LIMIT)["sha256"]))
    monkeypatch.setattr(baselines,"CLIENTS",(c,))
    monkeypatch.setattr(baselines,"MANIFEST_SHA",mref["sha256"])
    times = t[start:stop]
    issue = dict(target_timestamps=times,forecast_origins=times-STEP)
    with pytest.raises(ValueError,match="timestamps"):
        check_times(times,times-STEP,block,dict(issue,target_timestamps=times+STEP))
    for model in baselines.MODELS:
        issue[model] = y[start:stop]
        (base/f"{c}_{model}.json").write_text(json.dumps(dict(version=1,partition=PARTITION,
            client_id=c,baseline_id=model,archive=ref,manifest=mref,scale_kw=.001)))
    np.savez_compressed(base/f"{c}_issued.npz",**issue)
    reader = baselines._prefix
    def bounded(data,key,end,*,start):
        assert (start,end)==(2,2559)
        if key=="y_raw":
            assert list(tmp_path.glob("runs/*/MT_313_issued.npz"))
        return reader(data,key,end,start=start)
    monkeypatch.setattr(baselines,"_prefix",bounded)
    monkeypatch.setattr("aegisloop.ridge_calibration_figures.plot_client",lambda *args: None)
    cfg = Config()
    out = run_calibration(replace(cfg,experiment=replace(cfg.experiment,output_dir=str(tmp_path/"runs"))),
                          tmp_path,tmp_path,base)
    artifact = out/f"{c}_gaussian.json"
    model = GaussianRidge.load(artifact)
    mu, sd = model.predict_kw(x[start:stop])
    np.testing.assert_equal(mu,y[start:stop])
    np.testing.assert_equal(sd,np.full(len(times),.001))
    assert point_path.read_bytes()==original==(out/point_path.name).read_bytes()
    with (out/point_path.name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError,match="fingerprint"):
        GaussianRidge.load(artifact)
