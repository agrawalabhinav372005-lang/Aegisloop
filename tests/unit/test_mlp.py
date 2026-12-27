import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from aegisloop.gaussian import gaussian_scores
from aegisloop.mlp import GaussianMLP, Settings, gaussian_nll
from aegisloop.mlp_training import fit_client, load_model, load_data
from aegisloop.model_ready import ClientScaler


def test_heads_shapes_gradients_and_extremes():
    model = GaussianMLP(Settings())
    assert sum(p.numel() for p in model.parameters())==5282
    x = torch.zeros(3,48)
    for rho in (-1000.,1000.):
        with torch.no_grad():
            model.layers[-1].bias[1] = rho
        m,s = model(x)
        assert m.shape==s.shape==(3,) and s.isfinite().all() and (s>=.01).all()
    model = GaussianMLP(Settings())
    m,s = model(torch.ones(3,48))
    gaussian_nll(torch.ones(3),m,s).backward()
    assert torch.all(model.layers[-1].bias.grad.abs()>0)


def test_nll_and_derivatives():
    mu = torch.tensor([1.,2.],dtype=torch.float64,requires_grad=True)
    sd = torch.tensor([.5,4.],dtype=torch.float64,requires_grad=True)
    y = torch.tensor([1.2,0.],dtype=torch.float64)
    loss = gaussian_nll(y,mu,sd)
    ref = gaussian_scores(y.numpy(),mu.detach().numpy(),sd.detach().numpy())[0]
    assert loss.item()==pytest.approx(ref.mean())
    loss.backward()
    torch.testing.assert_close(mu.grad,(mu-y)/(2*sd**2))
    torch.testing.assert_close(sd.grad,(1/sd-(mu-y)**2/sd**3)/2)
    with pytest.raises(ValueError):
        gaussian_nll(y[:,None],mu,sd)


def test_synthetic_smoke_determinism_stop_and_reload(tmp_path):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(65,48)).astype("float32")
    y = (.3*x[:,-1]+rng.normal(0,.2,len(x))).astype("float32")
    scaler = ClientScaler("fixture",20.,5.,49,"a","b","fixture")
    data = {part:(x[sl],y[sl],scaler.inverse_point(y[sl])) for part,sl in
            (("expert_fit",slice(49)),("expert_validation",slice(49,None)))}
    cfg = replace(Settings(),batch_size=16,min_delta=100.,patience=2,max_epochs=6)
    repeats = []
    for name in ("a","b"):
        out = tmp_path/name
        out.mkdir()
        model,rows,meta = fit_client(out,cfg,data,scaler,{})
        curve = [r["crps_z"] for r in rows if r["partition"]=="expert_validation"]
        assert meta["stopping_epoch"]==3 and meta["stopped_by_patience"]
        assert meta["best_epoch"]==np.argmin(curve)+1
        assert meta["best_epoch"]>1
        m,s = model.predict_distribution(x)
        km,ks = load_model(out)[0].predict_kw(x,scaler)
        np.testing.assert_equal(km,scaler.inverse_point(m))
        np.testing.assert_equal(ks,scaler.inverse_sd(s))
        repeats.append(m)
    np.testing.assert_equal(*repeats)
    print("Synthetic fit=49 validation=16 best_epoch=",meta["best_epoch"],"stop=3 CRPS=",meta["best_crps"])


def test_bounded_fit_validation_reads(tmp_path,monkeypatch):
    from aegisloop import baselines
    from aegisloop.data import fingerprint,PAYLOAD_LIMIT
    c = "test"
    path = tmp_path/"source.npz"
    t = np.datetime64("2011-01-01T00")+np.arange(14636)*np.timedelta64(1,"h")
    x = np.zeros((len(t),1))
    x[12005:14635]=2
    x[-1]=np.nan
    np.savez(path,target_timestamps=t,forecast_origins=t-np.timedelta64(1,"h"),X_raw=x,
             X_normalized=x,y_normalized=x[:,0],y_raw=x[:,0])
    manifest=dict(clients={c:dict(artifact=fingerprint(path,PAYLOAD_LIMIT),
                  slices=dict(expert_fit=[0,12005],expert_validation=[12005,14635]))},
                  development_blocks=[dict(name=p,start=str(t[a]),end_exclusive=str(t[b])) for p,a,b in
                                      (("expert_fit",0,12005),("expert_validation",12005,14635))])
    reader = baselines._prefix
    def checked(f,key,stop,*,start=0):
        assert stop<=14635
        return reader(f,key,stop,start=start)
    monkeypatch.setattr(baselines,"_prefix",checked)
    data,*_ = load_data(tmp_path,manifest,c)
    assert np.all(data["expert_fit"][1]==0) and np.all(data["expert_validation"][1]==2)
