"""Check both authorized inner slices without fitting any gate on real data."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from aegisloop import complementarity as phase
from aegisloop import gate_data, model_ready
from aegisloop.gate_data import TRAIN, SELECTION, FeatureScaler, load_inner_selection, load_inner_training


def test_predeclared_protocol():
    protocol = yaml.safe_load(Path("configs/gate_training.yaml").read_text())
    assert protocol["inner_training"] == list(TRAIN)
    assert protocol["inner_selection"] == list(SELECTION)
    assert protocol["development_validation"] == phase.SPLITS["development_validation"]
    assert protocol["clients"] == list(phase.PINS)
    assert protocol["expert_order"] == phase.ORDER
    assert protocol["deployment_seed"] == 7 and protocol["seeds"] == [7, 21, 42]


def test_invalid_split_rejected_before_access(monkeypatch):
    monkeypatch.setattr(phase, "verified_development_source", lambda _: pytest.fail("Unexpected read"))
    for bounds in [(17192, 18860), (18859, 19574), (19573, 20625)]:
        with pytest.raises(ValueError):
            gate_data._inner("MT_313", bounds, None)


@pytest.mark.parametrize("client", phase.PINS)
def test_bounded_inner_slices(client, tmp_path, monkeypatch):
    if not (phase.SOURCE / "manifest.json").exists():
        pytest.skip("Local research artifacts unavailable")
    expected = TRAIN
    original = model_ready.read_rows
    def checked(archive, key, start, stop):
        assert (start, stop) == expected
        return original(archive, key, start, stop)
    def checked_issued(archive, key, start, stop):
        assert (start, stop) == tuple(i - 17192 for i in expected)
        return original(archive, key, start, stop)
    monkeypatch.setattr(model_ready, "read_rows", checked)
    monkeypatch.setattr(gate_data, "read_rows", checked_issued)
    training, scaler = load_inner_training(client)
    path = tmp_path / "scaler.json"
    scaler.save(path)
    frozen = FeatureScaler.load(path)
    assert scaler == frozen
    expected = SELECTION
    monkeypatch.setattr(FeatureScaler, "fit", lambda *_: pytest.fail("Selection refit"))
    selection = load_inner_selection(frozen)
    assert scaler == frozen
    for batch, count in ((training, 1667), (selection, 714)):
        assert batch.features.shape == (count, 7)
        assert batch.means.shape == batch.scales.shape == (count, 2)
        assert (batch.scales > 0).all()
        assert batch.targets.shape == (count,) and batch.targets.numpy().dtype == np.float64
        assert np.all(batch.timestamps - batch.origins == phase.STEP)
        print(client, batch.rows, count, batch.timestamps[0], batch.timestamps[-1])
    assert training.timestamps[-1] + phase.STEP == selection.timestamps[0]
    assert selection.timestamps[-1] == np.datetime64("2013-04-12T18:00")
    np.testing.assert_allclose(training.features.numpy().mean(0), 0., atol=1e-12)
    np.testing.assert_allclose(training.features.numpy().std(0), np.array(scaler.sd) > 0, atol=1e-12)
