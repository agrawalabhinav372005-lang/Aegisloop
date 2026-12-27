"""Synthetic authorization fixtures. No real validation target is opened."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from aegisloop import complementarity as phase
from aegisloop import gate_freeze as freeze
from aegisloop import gate_training as training
from aegisloop.gate import Gate, save_checkpoint
from aegisloop.gate_data import FeatureScaler
from aegisloop.mixture import GaussianPair
from aegisloop.mlp_screen import digest, read, save
from aegisloop.model_ready import FEATURES
from aegisloop.windows import write_table


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Construct a private synthetic run with the same layout and grid as the accepted run."""
    root = tmp_path / "synthetic-training"
    static = tmp_path / "synthetic-static"
    source = tmp_path / "synthetic-source"
    for directory in (root, static, source):
        directory.mkdir()
    monkeypatch.setattr(freeze, "TRAINING_RUN", root)
    monkeypatch.setattr(phase, "ACCEPTED_RUN", static)
    monkeypatch.setattr(phase, "SOURCE", source)
    config = Path("configs/gate_training.yaml")
    plan = training.verify_plan(config)
    (root / config.name).write_bytes(config.read_bytes())
    save(root / "metadata.json", dict(phase="4.1C", run_id=root.name, protocol=plan, epoch_zero="eligible",
                                      settings_sha256=training.PLAN_SHA, source_run=static.name))
    save(static / "metadata.json", dict(model_order=phase.ORDER, manifest_sha256=phase.baselines.MANIFEST_SHA))
    save(static / "frozen.json", {"static": True})
    save(static / "constant_weights.csv", {"static": True})
    start = "2012-12-31T13:00:00"
    cutoff = "2013-04-12T19:00:00"
    end = "2013-05-26T15:00:00"
    protocol = dict(version=1, gate_start=start, fit_end_exclusive=cutoff, gate_end_exclusive=end,
                    feature_order=list(FEATURES), rows={c: phase.SPLITS for c in freeze.ACCEPTED})
    save(static / "protocol.json", protocol)
    manifest = dict(lookback_hours=48, horizon_hours=1, gate_feature_order=list(FEATURES),
                    development_blocks=[dict(name="gate_development", start=start, end_exclusive=end)], clients={})
    inputs = {f"fixture-{i}": "0"*64 for i in range(31)}
    rows, panels, selected = [], [], []
    for client, (architecture, epoch) in freeze.ACCEPTED.items():
        path = source / f"{client}.npz"
        np.savez_compressed(path, y_raw=np.arange(20626, dtype=float))
        inputs[str(path)] = digest(path)
        demand = dict(client_id=client, mean=0., sd=1., count=1, fit_start=start, fit_end=end, source_sha256="")
        manifest["clients"][client] = dict(scaler=demand, artifact={"path": path.name},
            slices={"gate_development": [17192, 20625], "expert_calibration": [14635, 17192]})
        t = np.datetime64(cutoff, "s") + np.arange(freeze.COUNT) * phase.STEP
        means = np.tile([-1., 2.], (len(t), 1))
        scales = np.tile([.4, 1.1], (len(t), 1))
        flags = np.zeros(len(t), dtype=bool)
        np.savez_compressed(static / f"{client}_development_validation.npz", client=client,
            partition=freeze.PARTITION, target_timestamps=t, forecast_origins=t-phase.STEP,
            means_z=means, scales_z=scales, means_kw=means, scales_kw=scales,
            gate_features=np.ones((len(t), 7), dtype=np.float32), last_zero=flags, last_six_zero=flags)
        (root / client).mkdir()
        scaler = FeatureScaler(client, (0.,)*7, (1.,)*7)
        scaler.save(root / client / "scaler.json")
        group = []
        for spec in training._settings(client, plan):
            folder = root / client / training._name(spec)
            folder.mkdir()
            save(folder / "settings.json", spec)
            gate = Gate(spec["architecture"], spec["seed"])
            with torch.no_grad():
                gate.network[-1].bias[0] = .25
            save_checkpoint(folder / "best.pt", gate, scaler)
            winner = (spec["architecture"], spec["lr"], spec["decay"]) == (architecture, .01, 0.)
            best = epoch if winner else 0
            score = .1 if winner else .2
            write_table(folder / "epochs.csv", [dict(epoch=i, selection_crps=score + (best-i)*.01)
                                                for i in range(best+1)])
            group.append(dict(**spec, status="ok", selection_crps=score, best_epoch=best, stop_epoch=best,
                              checkpoint=str(folder / "best.pt"), sha256=digest(folder / "best.pt")))
        rows.extend(group)
        ranked, chosen = training.select_configuration(group, plan)
        panels.extend(ranked)
        selected.append(chosen)
    save(source / "manifest.json", manifest)
    save(root / "provenance.json", inputs)
    write_table(root / "run_summary.csv", rows)
    write_table(root / "seed_comparison.csv", panels)
    write_table(root / "selected.csv", selected)
    monkeypatch.setattr(training, "_inputs", lambda: inputs)
    inventory = {p.name: digest(p) for p in static.iterdir()}
    monkeypatch.setattr(phase, "_inventory", lambda: inventory)
    monkeypatch.setattr(freeze, "TRAINING_SHA", freeze._tree_hash(root))
    out = tmp_path / "synthetic-issuance"
    out.mkdir()
    monkeypatch.setattr(freeze, "create_run_dir", lambda *_: out)
    assert freeze.issue_freeze() == out
    return out


def test_verified_synthetic_access_and_static_non_substitution(bundle, monkeypatch):
    original = freeze.read_rows
    calls = []
    def observed(archive, key, start, stop):
        calls.append((key, start, stop))
        return original(archive, key, start, stop)
    monkeypatch.setattr(freeze, "read_rows", observed)
    np.testing.assert_array_equal(freeze.validation_targets(bundle, "MT_313"), np.arange(19573, 20625))
    assert calls == [("y_raw", 19573, 20625)]
    with pytest.raises(ValueError):
        phase.verify_static_freeze(bundle, {})
    with pytest.raises(ValueError):
        freeze.validation_targets(phase.ACCEPTED_RUN, "MT_313")
    with pytest.raises(ValueError):
        freeze.validation_targets(bundle, "MT_000")
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["empty", "malformed", "static", "version", "bool", "kind", "phase",
    "run_id", "training_run", "rows", "order", "client", "checkpoint", "scaler", "config", "provenance",
    "missing", "tampered", "nan", "negative", "timestamps", "swapped", "weights", "wrong_shape",
    "training_file", "scaler_file", "changed_plan", "source_file", "missing_candidate", "bad_epoch"])
def test_reject_before_target_decode(bundle, monkeypatch, fault):
    record = read(bundle / freeze.RECORD)
    client = "MT_313"
    forecast = bundle / f"{client}_issued.npz"
    if fault in ("empty", "malformed", "static"):
        (bundle / freeze.RECORD).write_text({"empty": "", "malformed": "{", "static": '{"kind":"static_mixture"}'}[fault])
    elif fault == "missing":
        forecast.unlink()
    elif fault == "tampered":
        with forecast.open("ab") as stream:
            stream.write(b"extra")
    elif fault in ("nan", "negative", "timestamps", "swapped", "weights", "wrong_shape"):
        with np.load(forecast) as f:
            arrays = dict(f)
        if fault == "nan":
            arrays["logits"][0, 0] = np.nan
        elif fault == "negative":
            arrays["scales_z"][0, 0] = -1
        elif fault == "timestamps":
            arrays["forecast_origins"][0] += phase.STEP
        elif fault == "swapped":
            arrays["expert_order"] = arrays["expert_order"][::-1]
        elif fault == "weights":
            arrays["weights"][0] = [1., 0.]
        else:
            arrays["mean_z"] = arrays["mean_z"][:-1]
        np.savez_compressed(forecast, **arrays)
        record["forecasts"][client] = digest(forecast)
        save(bundle / freeze.RECORD, record)
    elif fault in ("training_file", "scaler_file", "changed_plan", "source_file", "missing_candidate", "bad_epoch"):
        root = freeze.TRAINING_RUN
        file = {"training_file": Path(record["selection"][client]["checkpoint"]),
                "scaler_file": root / client / "scaler.json", "changed_plan": root / "gate_training.yaml",
                "source_file": phase.ACCEPTED_RUN / f"{client}_development_validation.npz",
                "missing_candidate": root / "run_summary.csv", "bad_epoch": root / "selected.csv"}[fault]
        if fault == "missing_candidate":
            file.write_text("\n".join(file.read_text().splitlines()[:-1]))
        elif fault == "bad_epoch":
            file.write_text(file.read_text().replace(",100,100,", ",99,100,"))
        else:
            with file.open("ab") as stream:
                stream.write(b"extra")
    else:
        if fault == "checkpoint":
            record["selection"][client]["sha256"] = "0"*64
        elif fault == "scaler":
            record["feature_scalers"][client] = "0"*64
        elif fault == "client":
            record["selection"].pop(client)
        elif fault == "provenance":
            record["provenance"] = {}
        else:
            key, value = {"version": ("version", 2), "bool": ("version", True), "kind": ("kind", "static_mixture"),
                          "phase": ("phase", "3.4"), "run_id": ("run_id", "other"),
                          "training_run": ("training_run", "other"), "rows": ("rows", [19573, 20626]),
                          "order": ("expert_order", ["mlp", "ridge"]), "config": ("training_protocol_sha256", "wrong")}[fault]
            record[key] = value
        save(bundle / freeze.RECORD, record)
    monkeypatch.setattr(freeze, "read_rows", lambda *_: pytest.fail("Unauthorized numerical read"))
    with pytest.raises(ValueError, match="Invalid trained-gate freeze"):
        freeze.validation_targets(bundle, client)


def test_dynamic_quantile_parity():
    m = np.array([[-1., 1.], [2., 4.], [0., 0.]])
    s = np.array([[.1, .7], [.9, 1.1], [.2, .2]])
    w = np.array([[.3, .7], [.95, .05], [0., 1.]])
    q = freeze.quantiles(m, s, w)
    for i in range(3):
        pair = GaussianPair(m[i:i+1], s[i:i+1], w[i])
        expected = [pair.quantile(p)[0] for p in freeze.PROBABILITIES]
        np.testing.assert_allclose(q[i], expected, atol=1e-13, rtol=1e-13)
        cdf = (w[i,:,None]*ndtr((q[i] - m[i,:,None])/s[i,:,None])).sum(0)
        np.testing.assert_allclose(cdf, freeze.PROBABILITIES, atol=1e-13, rtol=1e-13)
