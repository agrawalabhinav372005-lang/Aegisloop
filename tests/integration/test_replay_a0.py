"""Replay safeguards with synthetic archives and a private gate checkpoint."""

import io
import json
import zlib
from datetime import datetime, timedelta

import numpy as np
import pytest
import torch

from aegisloop import gate_freeze as freeze, npz_rows, replay_a0
from aegisloop.gate import Gate, save_checkpoint
from aegisloop.gate_data import FeatureScaler
from aegisloop.mlp_screen import digest
from aegisloop.model_ready import ClientScaler
from aegisloop.replay import Event, ObservationStream, Predictors, Replay

CLIENT = "MT_313"
SCALER = ClientScaler(CLIENT, 10., 2., 1, "start", "end", "fixture")


def test_invalid_freeze_fails_before_target_access(tmp_path, monkeypatch):
    (tmp_path / freeze.RECORD).write_text("{}")
    monkeypatch.setattr(replay_a0.evaluation, "read", lambda path: {
        "freeze": str(tmp_path), "freeze_sha256": digest(tmp_path / freeze.RECORD)})
    monkeypatch.setattr(replay_a0, "read", replay_a0.evaluation.read)

    def forbidden(*args):
        pytest.fail("Invalid freeze reached the target reader")

    monkeypatch.setattr(freeze, "validation_targets", forbidden)
    monkeypatch.setattr(freeze, "read_rows", forbidden)
    with pytest.raises(ValueError, match="Invalid trained-gate freeze"):
        replay_a0.run()


def test_guarded_source_decodes_only_authorized_bytes(tmp_path, monkeypatch):
    path = tmp_path / f"{CLIENT}.npz"
    values = np.arange(20627, dtype=np.float64)
    values[20625:] = np.nan
    np.savez_compressed(path, y_raw=values)
    monkeypatch.setattr(freeze.phase, "SOURCE", tmp_path)
    monkeypatch.setattr(freeze, "verify_gate_freeze", lambda root: {"provenance": {str(path): digest(path)}})
    buf = io.BytesIO()
    np.save(buf, values)
    limit = buf.tell() - values.nbytes + 20625 * values.itemsize
    original = zlib.decompressobj
    emitted = 0

    class Decoder:
        def __init__(self, *args):
            self.inner = original(*args)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decompress(self, data, max_length):
            nonlocal emitted
            assert 0 < max_length <= limit - emitted
            decoded = self.inner.decompress(data, max_length)
            emitted += len(decoded)
            return decoded

    monkeypatch.setattr(npz_rows.zlib, "decompressobj", Decoder)
    origin = datetime(2013, 4, 12, 18)
    events = tuple(Event(CLIENT, origin + timedelta(hours=i), origin + timedelta(hours=i+1))
                   for i in range(1052))
    stream = ObservationStream(replay_a0._observations(tmp_path, CLIENT, events, SCALER))
    replay = Replay(CLIENT, origin, lambda x: torch.zeros(2), "gate", "freeze")
    with pytest.raises(ValueError):
        stream.release(replay)
    assert emitted == 0
    for i, event in enumerate(events):
        replay.issue(Predictors(event, [0.] * 7, [0., 1.], [1., 1.]))
        observation = stream.release(replay)
        assert observation.actual_kw == 19573 + i
        assert observation.actual_z == (19573 + i - 10) / 2
        replay.observe(observation)
    assert emitted == limit


@pytest.mark.parametrize("corrupt", [False, True, "second"])
def test_row_replay_and_parity_before_release(tmp_path, monkeypatch, corrupt):
    monkeypatch.setattr(freeze, "COUNT", 3)
    path = tmp_path / "gate.pt"
    gate = Gate("nonlinear", 7)
    with torch.no_grad():
        gate.network[-1].weight.fill_(.1)
        gate.network[-1].bias[0] = .3
    scale = FeatureScaler(CLIENT, (0.,)*7, (1.,)*7)
    save_checkpoint(path, gate, scale)
    source = dict(gate_features=np.arange(21, dtype=np.float32).reshape(3, 7),
                  means_z=np.tile([-1., 2.], (3, 1)), scales_z=np.tile([.5, 1.], (3, 1)),
                  forecast_origins=np.datetime64("2013-04-12T18:00:00") + np.arange(3)*np.timedelta64(1, "h"))
    source["target_timestamps"] = source["forecast_origins"] + np.timedelta64(1, "h")
    source["means_kw"] = SCALER.inverse_mean(source["means_z"])
    source["scales_kw"] = SCALER.inverse_sd(source["scales_z"])
    monkeypatch.setattr(freeze, "_source", lambda *args: source)
    monkeypatch.setattr(freeze.FeatureScaler, "load", lambda path: scale)
    selected = dict(checkpoint=str(path), architecture="nonlinear", sha256=digest(path))
    frozen = freeze._forecast(CLIENT, selected, SCALER, "synthetic")
    if corrupt:
        frozen["logits"][int(corrupt == "second"), 0] += .001
    bundle = tmp_path / f"{CLIENT}_issued.npz"
    np.savez_compressed(bundle, **frozen)
    record = dict(selection={CLIENT: selected}, forecasts={CLIENT: digest(bundle)})
    plan = dict(freeze=str(tmp_path), freeze_sha256="synthetic")
    issued = tmp_path / f"{CLIENT}_issued.jsonl"
    decoded, released, scored = [], [], []
    release = ObservationStream.release
    observe = Replay.observe

    def watch_release(self, replay):
        result = release(self, replay)
        released.append(result.event)
        return result

    def watch_score(self, observation):
        scored.append(observation.event)
        return observe(self, observation)

    monkeypatch.setattr(ObservationStream, "release", watch_release)
    monkeypatch.setattr(Replay, "observe", watch_score)

    def guarded(*args):
        assert len(issued.read_text().splitlines()) == 1
        decoded.append(True)
        return np.array([10., 12., 14.])

    monkeypatch.setattr(freeze, "validation_targets", guarded)
    if corrupt:
        with pytest.raises(AssertionError):
            replay_a0._client(tmp_path, CLIENT, plan, record, SCALER, 2)
        expected = int(corrupt == "second")
        assert len(decoded) == len(released) == len(scored) == expected
        assert len((tmp_path / f"{CLIENT}_scores.jsonl").read_text().splitlines()) == expected
        if expected:
            assert scored == released and scored[0].target == datetime(2013, 4, 12, 19)
        return
    results, summary = replay_a0._client(tmp_path, CLIENT, plan, record, SCALER, 2)
    assert decoded == [True] and len(released) == len(scored) == 3
    assert summary["history"] == 2 and summary["updates"] == 0
    rows = [json.loads(line) for line in issued.read_text().splitlines()]
    assert all("actual_z" not in row and row["state_version"] == 0 for row in rows)
    assert len(rows) == len(results) == 3
    assert summary["max_forecast_error"] < 1e-10
    assert [r.observation.actual_z for r in results] == [0., 1., 2.]


def test_metric_parity_rejects_changed_values_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_a0, "REFERENCE", tmp_path)
    (tmp_path / "macro.csv").write_text("model,crps_z\ndynamic,0.15\n")
    assert replay_a0._compare([dict(model="dynamic", crps_z=.15)], "macro.csv") == 0.
    with pytest.raises(AssertionError):
        replay_a0._compare([dict(model="dynamic", crps_z=.151)], "macro.csv")
    with pytest.raises(ValueError):
        replay_a0._compare([dict(model="ridge", crps_z=.15)], "macro.csv")
