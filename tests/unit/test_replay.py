"""Synthetic timing, isolation and adversarial checks for the A0 replay."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta

import numpy as np
import pytest
import torch

from aegisloop.config import ConfigError, load_config
from aegisloop.gate import Gate
from aegisloop.mixture import GaussianPair
from aegisloop.replay import Event, Observation, ObservationStream, Predictors, Replay

START = datetime(2013, 4, 12, 18)
HOUR = timedelta(hours=1)


def event(i=0, client="a"):
    return Event(client, START + i * HOUR, START + (i + 1) * HOUR)


def inputs(i=0, client="a", last=0.):
    return Predictors(event(i, client), [last] * 7, [-1., 2.], [.4, 1.1])


def engine(client="a", **kwargs):
    return Replay(client, START, lambda x: torch.tensor([x.features[0], 0.]), "gate", "freeze", **kwargs)


def test_event_order_and_decision_visibility():
    trace = []

    def predict(x):
        trace.append("forecast")
        assert not hasattr(x, "actual_z")
        return torch.zeros(2)

    def source():
        trace.append("released")
        yield Observation(event(), 1.)

    def decide(history):
        trace.append("decision")
        assert replay.pending is None and history == replay.history
        assert history[-1].crps_z > 0 and history[-1].observation.actual_z == 1.
        assert history[-1].forecast is issued
        with pytest.raises(ValueError):
            replay.issue(inputs(1))
        return "A0"

    replay = Replay("a", START, predict, "gate", "freeze", decide)
    stream = ObservationStream(source())
    with pytest.raises(ValueError):
        stream.release(replay)
    assert trace == []
    issued = replay.issue(inputs())
    trace.append("saved")
    assert replay.history == ()
    observed = stream.release(replay)
    with pytest.raises(ValueError):
        stream.release(replay)
    replay.observe(observed)
    replay.issue(inputs(1))
    assert trace == ["forecast", "saved", "released", "decision", "forecast"]


def simulate(targets):
    replay = engine()
    stream = ObservationStream(Observation(event(i), y) for i, y in enumerate(targets))
    forecasts, last = [], 0.
    for i in range(len(targets)):
        forecasts.append(replay.issue(inputs(i, last=last)))
        observation = stream.release(replay)
        replay.observe(observation)
        last = observation.actual_z
    return forecasts, replay.history


@pytest.mark.parametrize("index", [0, 2, 4])
def test_mutation_affects_only_later_forecasts(index):
    original = [1., 2., 3., 4., 5.]
    changed = original.copy()
    changed[index] += 8.
    a, history = simulate(original)
    b, other = simulate(changed)
    assert a[:index+1] == b[:index+1]
    assert history[:index] == other[:index]
    assert history[index].crps_z != other[index].crps_z
    if index + 1 < len(a):
        assert a[index+1].logits != b[index+1].logits
    assert simulate(original) == (a, history)


def test_snapshot_survives_mutation_and_scores_original():
    features, means = np.arange(7.), np.array([-1., 2.])
    scales, logits = torch.tensor([.5, 1.]), torch.tensor([.7, -.1], requires_grad=True)
    replay = Replay("a", START, lambda x: logits, "gate", "freeze")
    f = replay.issue(Predictors(event(), features, means, scales))
    reference = GaussianPair(means.copy()[None], scales.numpy().copy()[None], f.weights)
    features.fill(10)
    means.fill(99)
    with torch.no_grad():
        logits.fill_(100)
        scales.zero_()
    assert f.inputs.features == tuple(range(7)) and f.inputs.means_z == (-1., 2.)
    assert f.inputs.scales_z == (.5, 1.) and f.logits[0] != 100
    with pytest.raises(FrozenInstanceError):
        f.mean_z = 0
    with pytest.raises(TypeError):
        f.weights[0] = 0
    result = replay.observe(Observation(event(), .3))
    assert result.forecast is f
    np.testing.assert_allclose([result.nll_z, result.crps_z], np.array(reference.scores([.3]))[:, 0])
    np.testing.assert_allclose(f.quantiles_z, [reference.quantile(p).item() for p in (.05, .25, .75, .95)])


def test_invalid_sequence_cannot_advance_history():
    replay = engine()
    with pytest.raises(ValueError):
        replay.observe(Observation(event(), 1.))
    for bad in [inputs(1), inputs(-1), inputs(0, "b")]:
        with pytest.raises(ValueError):
            replay.issue(bad)
    f = replay.issue(inputs())
    for bad in [inputs(), inputs(1)]:
        with pytest.raises(ValueError):
            replay.issue(bad)
    for bad in [event(1), event(-1), event(0, "b")]:
        with pytest.raises(ValueError):
            replay.observe(Observation(bad, 1.))
    assert replay.pending is f and replay.history == ()
    replay.observe(Observation(event(), 1.))
    replay.issue(inputs(1))
    with pytest.raises(ValueError):
        replay.observe(Observation(event(), 1.))
    assert len(replay.history) == 1


@pytest.mark.parametrize("events", [[], [event(1)], [event(0, "b")], [event(-1)]])
def test_stream_rejects_missing_or_mismatched_observation(events):
    replay = engine()
    replay.issue(inputs())
    stream = ObservationStream(Observation(e, 0.) for e in events)
    with pytest.raises(ValueError):
        stream.release(replay)
    assert replay.history == ()


@pytest.mark.parametrize("delta", [timedelta(0), -HOUR, HOUR * 2, timedelta(minutes=30)])
def test_invalid_horizon(delta):
    with pytest.raises(ValueError):
        Event("a", START, START + delta)


@pytest.mark.parametrize("window", [0, -1, True, 1.5])
def test_window_validation(window, tmp_path):
    with pytest.raises(ValueError):
        engine(history_window=window)
    settings = tmp_path / "settings.yaml"
    settings.write_text(f"controller:\n  history_window: {window}\n")
    with pytest.raises(ConfigError):
        load_config(settings)


def test_bounded_history_and_isolation(tmp_path):
    settings = tmp_path / "settings.yaml"
    settings.write_text("controller:\n  history_window: 3\n")
    other = engine(history_window=load_config(settings).controller.history_window)
    separate = engine("b")
    primary = engine()
    for i in range(50):
        for replay, y in [(primary, 1.), (other, -1.)]:
            replay.issue(inputs(i))
            replay.observe(Observation(event(i), y))
        assert len(primary.history) == min(32, i + 1)
        assert len(other.history) == min(3, i + 1)
    assert primary.history[0].observation.event == event(18)
    assert other.history[0].observation.event == event(47)
    assert primary.history[-1].observation.actual_z != other.history[-1].observation.actual_z
    assert separate.history == () and separate.pending is None
    separate.issue(inputs(0, "b"))
    assert primary.pending is None and other.pending is None


def test_no_updates_to_live_gate_or_expert_outputs():
    gate = Gate("nonlinear", 7).eval()
    before = {k: t.clone() for k, t in gate.state_dict().items()}
    means, scales = torch.tensor([-1., 2.]), torch.tensor([.5, 1.])
    originals = means.clone(), scales.clone()
    replay = Replay("a", START, lambda x: gate(torch.tensor([x.features]))[0], "gate", "freeze")
    for i in range(40):
        f = replay.issue(Predictors(event(i), [float(i)] * 7, means, scales))
        replay.observe(Observation(event(i), float(i)))
        assert f.state_version == replay.state_version == 0
    assert all(torch.equal(t, before[k]) for k, t in gate.state_dict().items())
    assert all(p.grad is None for p in gate.parameters())
    assert torch.equal(means, originals[0]) and torch.equal(scales, originals[1])


def test_only_a0_and_finite_values_allowed():
    replay = engine(decide=lambda history: "A1")
    with pytest.raises(ValueError):
        Observation(event(), np.nan)
    with pytest.raises(ValueError):
        Predictors(event(), [0.] * 7, [1., 2.], [1., 0.])
    replay.issue(inputs())
    with pytest.raises(ValueError, match="Only A0"):
        replay.observe(Observation(event(), 2.))
    with pytest.raises(ValueError):
        replay.issue(inputs(1))
