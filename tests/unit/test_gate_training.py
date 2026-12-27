from pathlib import Path

import numpy as np
import pytest
import torch

from aegisloop import gate_data, gate_training as experiment
from aegisloop.gate import Gate, load_checkpoint, save_checkpoint
from aegisloop.gate_data import FeatureScaler, GateBatch, SELECTION, TRAIN


@pytest.mark.parametrize("bad", [True, "1", 1+0j, None, np.bool_(False), [1], np.inf])
def test_scaler_rejects_invalid_scalar_types(bad):
    for key in ("mean", "sd"):
        data = dict(client="synthetic", mean=(0.,)*7, sd=(1.,)*7)
        data[key] = (bad,) + data[key][1:]
        with pytest.raises(ValueError):
            FeatureScaler(**data)


@pytest.mark.parametrize("bad", [18859., np.int64(18859), True, "18859", None, np.array([18859])])
def test_bound_types_rejected_before_verification(monkeypatch, bad):
    monkeypatch.setattr(gate_data.phase, "verified_development_source", lambda _: pytest.fail("Unexpected access"))
    with pytest.raises(ValueError, match="integer row boundaries"):
        gate_data._inner("MT_313", (17192, bad), None)


def test_version_is_strict(tmp_path):
    path = tmp_path / "test.pt"
    scaler = FeatureScaler("synthetic", (0.,)*7, (1.,)*7)
    save_checkpoint(path, Gate("linear", 7), scaler)
    assert load_checkpoint(path)[1] == scaler
    record = torch.load(path, weights_only=True)
    for value in (True, 1., "1"):
        torch.save(record | {"version": value}, path)
        with pytest.raises(ValueError, match="version"):
            load_checkpoint(path)


@pytest.mark.parametrize("scores,expected,stale", [
    ([1., 2., 3.], 0, 2), ([1., 1., 1.], 0, 2),
    ([1., .999995, .999991], 2, 2), ([1., .999995, .99998], 2, 0),
    ([1., .99999], 1, 1),
])
def test_best_and_patience_are_separate(scores, expected, stale):
    stop = experiment.EarlyStopping(2, 1e-5)
    for epoch, value in enumerate(scores):
        stop.observe(epoch, value)
    assert stop.best_epoch == expected and stop.stale == stale


def test_inner_constant_and_epoch_zero_restoration(tmp_path):
    plan = experiment.verify_plan(Path("configs/gate_training.yaml"))
    scaler = FeatureScaler("synthetic", (0.,)*7, (1.,)*7)
    def batch(rows, target):
        n = rows[1] - rows[0]
        x = torch.ones(n, 7, dtype=torch.float64)
        time = np.arange(n)
        return GateBatch(x, x[:, :2] * torch.tensor([-1., 1.]), x[:, :2], x[:, 0]*target,
                         "synthetic", rows, time-1, time)
    training, selection = batch(TRAIN, -1), batch(SELECTION, 1)
    with pytest.raises(ValueError):
        experiment.fit_inner_constant(selection)
    assert experiment.fit_inner_constant(training)[0] == 1.
    settings = next(experiment._settings("synthetic", plan))
    result = experiment.fit_one(tmp_path/"run", settings, plan, training, selection, scaler)
    assert result["best_epoch"] == 0 and result["stop_epoch"] == 12
    restored, _ = load_checkpoint(Path(result["checkpoint"]))
    assert torch.equal(restored(selection.features), torch.zeros_like(selection.means))
    with np.load(tmp_path/"run"/"best.npz") as saved:
        assert np.all(saved["selection_weights"] == .5)


def test_complete_panels_tie_and_deployment_seed():
    plan = experiment.verify_plan(Path("configs/gate_training.yaml"))
    rows = [dict(**spec, selection_crps=1., status="ok") for spec in experiment._settings("synthetic", plan)]
    ranked, winner = experiment.select_configuration(rows, plan)
    assert len(ranked) == 8 and winner["seed"] == 7 and winner["architecture"] == "linear"
    assert winner["lr"] == .001 and winner["decay"] == 0.
    rows[0]["status"] = "failed"
    rows[1]["selection_crps"] = 0.
    ranked, winner = experiment.select_configuration(rows[:-1], plan)
    assert len(ranked) == 6 and winner["seed"] == 7 and winner["decay"] == .001
    with pytest.raises(ValueError):
        experiment.select_configuration(rows[:2], plan)
