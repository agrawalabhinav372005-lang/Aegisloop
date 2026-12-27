from pathlib import Path

import numpy as np
import pytest

from aegisloop import complementarity as phase
from aegisloop.mlp_screen import save


@pytest.fixture
def static_run(tmp_path, monkeypatch):
    """Synthetic predictions and measurements with the real exclusive row boundaries."""
    client = "MT_313"
    monkeypatch.setattr(phase, "SOURCE", tmp_path)
    monkeypatch.setattr(phase, "PINS", {client: "fixture"})
    start = np.datetime64("2012-12-31T13:00:00")
    cutoff, end = start + 2454 * phase.STEP, start + 3506 * phase.STEP
    scaler = dict(client_id=client, mean=0., sd=1., count=1, fit_start="", fit_end="", source_sha256="")
    info = dict(artifact={"path": f"{client}.npz"}, scaler=scaler,
                slices={"gate_development": [17192, 20625], phase.PARTS[0]: [14635, 17192]})
    manifest = dict(lookback_hours=48, horizon_hours=1, gate_feature_order=list(phase.FEATURES),
                    clients={client: info}, development_blocks=[dict(name="gate_development",
                    start=str(start), end_exclusive=str(end))])
    protocol = dict(version=1, rows={client: dict(phase.SPLITS)}, feature_order=list(phase.FEATURES),
                    gate_start=str(start), fit_end_exclusive=str(cutoff), gate_end_exclusive=str(end))
    monkeypatch.setattr(phase, "_manifest", lambda: manifest)
    monkeypatch.setattr(phase, "_source_hashes", lambda _: {"source": "fixture"})
    save(tmp_path / "protocol.json", protocol)
    save(tmp_path / "provenance.json", {"source": "fixture"})
    times = start + (np.arange(20626) - 17192) * phase.STEP
    times[19573:] += 73 * phase.STEP
    np.savez_compressed(tmp_path / f"{client}.npz", target_timestamps=times, y_raw=np.arange(len(times)))
    for part, (lo, hi) in phase.SPLITS.items():
        t = times[lo:hi]
        means, scales = np.zeros((len(t), 2)), np.ones((len(t), 2))
        np.savez_compressed(tmp_path / f"{client}_{part}.npz", client=client, partition=part,
                            target_timestamps=t, forecast_origins=t-phase.STEP, means_z=means,
                            means_kw=means, scales_z=scales, scales_kw=scales, gate_features=np.zeros((len(t), 7)))
    phase.write_table(tmp_path / "constant_weights.csv",
                      [dict(client=client, ridge_weight=.5, mlp_weight=.5, count=2381)])
    phase.write_table(tmp_path / "constant_weight_objectives.csv",
                      [dict(client=client, ridge_weight=i/100, crps_z=1., count=2381) for i in range(101)])
    return client, protocol


def test_staged_issuance_and_validation_freeze(tmp_path, static_run):
    c, protocol = static_run
    missing = tmp_path / "missing"
    with pytest.raises(ValueError,match="saved first"):
        phase.targets(missing,protocol,c,phase.PARTS[1])
    with pytest.raises(ValueError,match="Invalid static freeze"):
        phase.targets(tmp_path,protocol,c,phase.PARTS[2])
    with pytest.raises(ValueError):
        phase.bounded(tmp_path/"absent","y_raw",20624,20626)
    np.testing.assert_array_equal(phase.targets(tmp_path,protocol,c,phase.PARTS[1]),np.arange(17192,19573))
    (tmp_path/"frozen.json").touch()
    with pytest.raises(ValueError,match="Invalid static freeze"):
        phase.targets(tmp_path,protocol,c,phase.PARTS[2])
    save(tmp_path/"frozen.json", {c: dict(ridge_weight=.5, medians=[0.,0.,0.])})
    save(tmp_path/"static_binding.json", phase._binding(tmp_path))
    np.testing.assert_array_equal(phase.targets(tmp_path,protocol,c,phase.PARTS[2]),np.arange(19573,20625))
    with pytest.raises(ValueError):
        phase.targets(tmp_path,protocol,c,"controller_training")


@pytest.mark.parametrize("fault", ["empty", "malformed", "missing", "nan", "negative", "boolean", "wrong_client",
                                  "wrong_partition", "provenance", "split", "order", "stale", "tamper", "hash"])
def test_reject_before_decoding_validation(tmp_path, static_run, monkeypatch, fault):
    client, protocol = static_run
    freeze = tmp_path / "frozen.json"
    record = {client: dict(ridge_weight=.5, medians=[0., 0., 0.])}
    save(freeze, record)
    binding = tmp_path / "static_binding.json"
    save(binding, phase._binding(tmp_path))
    if fault in ("empty", "malformed", "nan"):
        freeze.write_text(dict(empty="", malformed="{", nan='{"MT_313":{"ridge_weight":NaN,"medians":[0,0,0]}}')[fault])
    elif fault in ("missing", "negative", "boolean"):
        record[client]["ridge_weight"] = -1 if fault == "negative" else True
        if fault == "missing":
            del record[client]["medians"]
        save(freeze, record)
    elif fault in ("wrong_client", "wrong_partition"):
        path = tmp_path / f"{client}_development_validation.npz"
        with np.load(path) as f:
            arrays = dict(f)
        arrays["client" if fault == "wrong_client" else "partition"] = "invalid"
        np.savez_compressed(path, **arrays)
    elif fault == "provenance":
        save(tmp_path / "provenance.json", {"source": "other"})
    elif fault == "split":
        protocol["rows"][client] = dict(phase.SPLITS, development_fit=[17192, 19574])
        save(tmp_path / "protocol.json", protocol)
    elif fault in ("order", "stale", "hash"):
        data = phase.read(binding)
        if fault == "order":
            data["model_order"] = ["mlp", "ridge"]
        elif fault == "stale":
            data["run_id"] = "other"
        else:
            data["files"]["frozen.json"] = "bad"
        save(binding, data)
    else:
        freeze.write_text("{}")
    if fault not in ("order", "stale", "hash", "tamper"):
        # Even a matching sidecar cannot authorize invalid scientific content.
        save(binding, phase._binding(tmp_path))
    original = phase.baselines._prefix
    def guarded(archive, key, stop, *, start=0):
        assert not key.startswith("y_")
        return original(archive, key, stop, start=start)
    monkeypatch.setattr(phase.baselines, "_prefix", guarded)
    with pytest.raises(ValueError, match="Invalid static freeze"):
        phase.targets(tmp_path, protocol, client, phase.PARTS[2])


def test_actual_checkpoint_immutability(tmp_path):
    if not (phase.SOURCE/"manifest.json").exists():
        pytest.skip("Local model-ready artifacts unavailable")
    protocol,hashes = phase.prepare(tmp_path)
    for client in phase.PINS:
        phase.issue(tmp_path,protocol,client)
    assert all(phase.digest(Path(p))==h for p,h in hashes.items())


def test_accepted_fit_only_and_frozen_experts(monkeypatch):
    if not (phase.SOURCE / "manifest.json").exists():
        pytest.skip("Local model-ready artifacts unavailable")
    from aegisloop import model_ready
    original = model_ready.read_rows
    def guarded(archive, key, start, stop):
        assert (start, stop) == (17192, 19573)
        return original(archive, key, start, stop)
    monkeypatch.setattr(model_ready, "read_rows", guarded)
    hashes = phase.read(phase.ACCEPTED_RUN / "provenance.json")
    for client in phase.PINS:
        rows = phase.load_development_fit(client)
        assert rows["X_raw"].shape == (2381, 48)
        assert rows["target_timestamps"][-1] == np.datetime64("2013-04-12T18:00")
        ridge = phase.GaussianRidge.load(phase.RIDGE / f"{client}_gaussian.json")
        mlp = phase.CalibratedMLP.load(phase.MLP / f"{client}_calibrated.json")
        with np.load(phase.ACCEPTED_RUN / f"{client}_development_fit.npz") as issued:
            for i, expert in enumerate((ridge, mlp)):
                mu, sd = expert.predict_distribution(rows["X_normalized"])
                np.testing.assert_array_equal(mu, issued["means_z"][:, i])
                np.testing.assert_array_equal(sd, issued["scales_z"][:, i])
    assert all(phase.digest(Path(p)) == h for p, h in hashes.items())
