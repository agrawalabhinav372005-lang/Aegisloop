import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from aegisloop import baselines
from aegisloop.config import Config
from aegisloop.data import fingerprint, PAYLOAD_LIMIT
from aegisloop.ridge import RidgeExpert
from aegisloop.ridge_training import aligned_acf, matched_baseline, run_training, winner
from aegisloop.windows import write_table


def test_selection_alignment_and_gaps():
    rows = [dict(alpha=a, normalized_RMSE=float(a>0), partition="expert_validation") for a in (10,.1,0)]
    assert winner(rows) == winner(rows[::-1]) == .1
    t = np.datetime64("2011-01-01T01") + np.array([0,1,3,4])*np.timedelta64(1,"h")
    assert aligned_acf(t,np.arange(4.),1)[1] == 2
    with pytest.raises(ValueError,match="baseline rows"):
        matched_baseline([],t,t,np.ones(4))


def test_four_client_sweep(tmp_path,monkeypatch):
    src = tmp_path/"data"
    src.mkdir()
    base = tmp_path/"base"
    base.mkdir()
    monkeypatch.setattr("aegisloop.ridge_figures.diagnostics",lambda *args: None)
    clients, refs, records = {}, {}, []
    n, stop = 20, 32
    t = np.datetime64("2011-01-01T00:00:00") + np.arange(33)*np.timedelta64(1,"h")
    for i,c in enumerate(baselines.CLIENTS):
        x = np.random.default_rng(i).normal(size=(33,48))
        y = np.arange(33.)%3
        x[stop:] = y[stop:] = np.nan
        file = src/f"{c}.npz"
        np.savez_compressed(file,X_normalized=x,y_normalized=y,target_timestamps=t,
                            forecast_origins=t-np.timedelta64(1,"h"),y_raw=y)
        refs[c] = fingerprint(file,PAYLOAD_LIMIT)
        clients[c] = dict(artifact=refs[c],scaler=dict(client_id=c,mean=0.,sd=1.,count=n,
                          fit_start=str(t[0]),fit_end=str(t[n-1]),source_sha256="test"),
                          slices=dict(expert_fit=[0,n],expert_validation=[n,stop]))
        for j in range(stop):
            for m in baselines.MODELS:
                records.append(dict(client_id=c,partition=baselines.PARTITIONS[int(j>=n)],baseline_name=m,
                                    target_timestamp=str(t[j]),forecast_origin=str(t[j]-np.timedelta64(1,"h")),
                                    actual_kW=y[j],predicted_kW=x[j,-1 if m=="persistence" else -24]))
    path = src/"manifest.json"
    path.write_text(json.dumps(dict(clients=clients,development_blocks=[dict(name="expert_fit", start=str(t[0]), end_exclusive=str(t[n])), dict(name="expert_validation",
                               start=str(t[n]),end_exclusive=str(t[stop]))])))
    refs["manifest"] = fingerprint(path,PAYLOAD_LIMIT)
    monkeypatch.setattr(baselines,"MANIFEST_SHA",refs["manifest"]["sha256"])
    (base/"metadata.json").write_text(json.dumps(dict(input_fingerprints=refs,week_start=str(t[n]))))
    write_table(base/"predictions.csv",records)
    original = baselines._prefix
    def bounded(archive,key,end):
        assert end == (n if key=="y_normalized" else stop)
        return original(archive,key,end)
    monkeypatch.setattr(baselines,"_prefix",bounded)
    cfg = Config()
    out = run_training(replace(cfg,experiment=replace(cfg.experiment,output_dir=str(tmp_path/"runs"))),src,base)
    def read(name):
        with (out/f"{name}.csv").open() as f:
            return list(csv.DictReader(f))
    sweep = read("sweep")
    assert len(sweep)==72 and {r["client"] for r in sweep}==set(baselines.CLIENTS)
    independent = []
    for c in baselines.CLIENTS:
        model = RidgeExpert.load(out/f"{c}_selected.json")
        with np.load(src/f"{c}.npz") as raw, np.load(out/f"{c}_issued.npz") as issued:
            pred = issued[str(model.alpha)]
            np.testing.assert_array_equal(pred,model.predict_normalized(raw["X_normalized"][:stop]))
            for r in sweep:
                if r["client"]==c and r["partition"]=="expert_validation":
                    err = raw["y_raw"][n:stop]-issued[str(float(r["alpha"]))][n:]
                    assert float(r["RMSE_kW"])==pytest.approx(np.sqrt(np.mean(err**2)))
            independent.append(np.sqrt(np.mean((raw["y_raw"][n:stop]-pred[n:])**2)))
    row = next(r for r in read("macro") if r["partition"]=="expert_validation" and r["model"]=="ridge")
    assert float(row["normalized_RMSE"])==pytest.approx(np.mean(independent))
