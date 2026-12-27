"""Gate adaptation, transactional failure and live input checks on synthetic events."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from aegisloop.gate import Gate
from aegisloop.gate_data import FeatureScaler
from aegisloop.model_ready import ClientScaler, gate_features
from aegisloop.live import LiveWindow
from aegisloop.online import OnlineConfig, OnlineReplay
from aegisloop.replay import Event, Observation, ObservationStream, Predictors, Replay, wait

START = datetime(2020, 1, 3)
HOUR = timedelta(hours=1)


def event(i=0, client="a"):
    return Event(client, START + i * HOUR, START + (i+1) * HOUR)


def choose(history):
    return "A1"


def session(config=OnlineConfig(), client="a", architecture="linear", decide=choose, live=None):
    gate = Gate(architecture, 7)
    scaler = FeatureScaler(client, (0.,)*7, (1.,)*7)
    return OnlineReplay(gate, scaler, START, "gate", "freeze", config=config, decide=decide, live=live)


def step(replay, i, y=-1.):
    e = event(i, replay.scaler.client)
    features = replay.live.inputs(e)[1] if replay.live else [1.]*7
    f = replay.issue(Predictors(e, features, [-1., 1.], [.5, .5]))
    result = replay.observe(Observation(e, y, 2+y))
    assert result.forecast is f
    return result


def warm():
    live = LiveWindow(ClientScaler("a", 2., 1., 48, "start", "end", "synthetic"))
    for i in range(-47, 1):
        live = live.warm(START + i * HOUR, float(i % 9))
    return live


@pytest.mark.parametrize("values", [[True, 1.], [1., np.bool_(False)], np.array([1, True], dtype=object),
                                    torch.tensor([True, False]), ["1", 2], [1., np.inf], [1., 1j]])
def test_reject_boolean_and_nonnumeric_vectors(values):
    for key in ("means_z", "scales_z"):
        params = dict(event=event(), features=[1.] * 7, means_z=[1., 2.], scales_z=[1., 2.])
        params[key] = values
        with pytest.raises(ValueError):
            Predictors(**params)
    with pytest.raises(ValueError):
        Predictors(event(), [1.]*5 + list(values), [1., 2.], [1., 2.])
    replay = Replay("a", START, lambda x: values, "gate", "freeze")
    with pytest.raises(ValueError):
        replay.issue(Predictors(event(), [1.]*7, [1., 2.], [1., 2.]))
    assert replay.failed and replay.pending is None


@pytest.mark.parametrize("origin", [None, START.replace(tzinfo=timezone.utc), START.replace(fold=1),
                                    START.replace(minute=1), np.datetime64("2020-01-03"), "2020-01-03"])
def test_invalid_first_origin(origin):
    with pytest.raises(ValueError):
        Replay("a", origin, lambda x: torch.zeros(2), "gate", "freeze")
    with pytest.raises(ValueError):
        LiveWindow(warm().scaler).warm(origin, 1.)


@pytest.mark.parametrize("client", [False, "", " ", "a ", "a\n", None])
def test_invalid_client(client):
    with pytest.raises(ValueError):
        Replay(client, START, lambda x: torch.zeros(2), "gate", "freeze")


def test_callable_hooks_and_stream_ownership():
    for predict, decide in [(False, wait), (lambda x: torch.zeros(2), "A0")]:
        with pytest.raises(ValueError):
            Replay("a", START, predict, "gate", "freeze", decide)
    a, b = session(), session()
    stream = ObservationStream([Observation(event(), 1.), Observation(event(1), 1.)])
    step(b, 0)
    a.issue(Predictors(event(), [1.]*7, [1., 2.], [1., 2.]))
    a.observe(stream.release(a))
    b.issue(Predictors(event(1), [1.]*7, [1., 2.], [1., 2.]))
    with pytest.raises(ValueError):
        stream.release(b)


@pytest.mark.parametrize("field,value", [("version", True), ("version", 2), ("history_window", False),
    ("update_steps", 0), ("decision_cadence", 0), ("max_attempts", -1), ("max_steps", 1.5),
    ("max_steps", True), ("learning_rate", float("nan")), ("learning_rate", np.bool_(True)),
    ("learning_rate", float("inf")), ("learning_rate", -1.), ("optimizer", "SGD"),
    ("objective", "nll"), ("device", "cuda"), ("threads", 2), ("deterministic", False)])
def test_invalid_config(field, value):
    with pytest.raises(ValueError):
        OnlineConfig(**{field: value})


def test_settings_file(tmp_path):
    assert OnlineConfig.load(Path("configs/online.json")) == OnlineConfig()
    settings = tmp_path / "config.json"
    settings.write_text('{"version":1}')
    with pytest.raises(ValueError):
        OnlineConfig.load(settings)


@pytest.mark.parametrize("architecture", ["linear", "nonlinear"])
def test_eligibility_versions_and_frozen_history(architecture):
    replay = session(architecture=architecture)
    rows = [step(replay, i) for i in range(47)]
    assert replay.budget.opportunities == replay.state_version == 0
    assert len(replay.history) == 32
    saved = tuple(rows)
    update = step(replay, 47)
    assert update.forecast.state_version == 0
    assert replay.state_version == 1 and replay.budget.steps == 3
    assert replay.last_decision.before > replay.last_decision.after
    assert replay.history == tuple(rows[-31:]) + (update,)
    assert tuple(rows) == saved
    next_row = step(replay, 48)
    assert next_row.forecast.state_version == 1 and next_row.forecast.weights[0] > .5
    assert replay.last_decision is None
    for i in range(49, 144):
        step(replay, i)
    assert replay.budget.remaining(replay.config) == (0, 0)
    assert replay.budget.opportunities == 5 and replay.budget.accepted == 4
    assert replay.budget.requested == 5 and replay.budget.rejected == 1
    assert replay.state_version == 4 and replay.budget.steps == 12
    assert replay.last_decision.status == "budget_exhausted"
    assert len(replay.timings) == 4
    assert all(int(v["step"]) == 12 for v in replay._optimizer.state.values())


@pytest.mark.parametrize("attempts,steps", [(0, 3), (1, 0), (1, 2), (0, 0)])
def test_insufficient_budget(attempts, steps):
    replay = session(OnlineConfig(history_window=1, decision_cadence=1,
                                  max_attempts=attempts, max_steps=steps))
    step(replay, 0)
    assert replay.last_decision.status == "budget_exhausted"
    assert replay.budget.attempts == replay.budget.steps == replay.state_version == 0
    assert replay.budget.requested == replay.budget.rejected == 1 and not replay.timings


@pytest.mark.parametrize("fault", ["loss", "gradient", "parameters", "moments", "prediction"])
def test_atomic_rejection_after_prior_commit(monkeypatch, fault):
    replay = session(OnlineConfig(history_window=1, decision_cadence=1))
    step(replay, 0)
    prior = replay.checkpoint()
    original = replay._objective
    calls = 0

    def injected(gate):
        nonlocal calls
        calls += 1
        if fault == "loss" and calls == 1:
            return torch.tensor(float("nan"))
        if fault == "gradient" and calls == 1:
            next(gate.parameters()).register_hook(lambda grad: grad * float("nan"))
        if fault == "prediction" and calls == 4:
            return torch.tensor(float("inf"))
        return original(gate)

    monkeypatch.setattr(replay, "_objective", injected)
    original_step = torch.optim.Adam.step

    def corrupt_step(opt):
        original_step(opt)
        if calls == 2 and fault in {"parameters", "moments"}:
            p = opt.param_groups[0]["params"][0]
            with torch.no_grad():
                (p if fault == "parameters" else opt.state[p]["exp_avg"]).fill_(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt_step)
    result = step(replay, 1)
    expected = {"loss": 0, "gradient": 0, "parameters": 2, "moments": 2, "prediction": 3}[fault]
    assert replay.last_decision.status.startswith("rejected")
    assert replay.last_decision.steps == expected
    assert replay.budget.steps == 3 + expected and replay.budget.attempts == 2
    assert replay.budget.rejected == 1 and replay.state_version == 1
    assert replay.history == (result,) and replay.checkpoint().state == prior.state
    assert not replay.failed and replay.budget.remaining(replay.config) == (2, 9-expected)


def test_callback_failure_is_terminal():
    def broken(history):
        raise RuntimeError("bad policy")

    for decision in (broken, lambda history: "A2", lambda history: True):
        replay = session(OnlineConfig(history_window=1, decision_cadence=1), decide=decision)
        with pytest.raises((ValueError, RuntimeError)):
            step(replay, 0)
        assert replay.failed and replay.pending is None and len(replay.history) == 1
        assert replay.state_version == 0 and replay.budget.completed == 1
        with pytest.raises(ValueError):
            replay.checkpoint()
        with pytest.raises(ValueError):
            step(replay, 1)


def test_unexpected_optimizer_failure_charges_partial_work(monkeypatch):
    replay = session(OnlineConfig(history_window=1, decision_cadence=1))
    original = torch.optim.Adam.step

    def broken(opt):
        original(opt)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(torch.optim.Adam, "step", broken)
    with pytest.raises(RuntimeError):
        step(replay, 0)
    assert replay.failed and replay.budget.steps == 1 and replay.budget.rejected == 1
    assert replay.state_version == 0 and not replay._optimizer.state
    with pytest.raises(ValueError):
        replay.checkpoint()


def test_fork_preserves_moments_and_history():
    parent = session(OnlineConfig(history_window=2, decision_cadence=2), live=warm())
    for i in range(4):
        step(parent, i)
    cp = parent.checkpoint()
    a, b = parent.restore(cp), parent.restore(cp, decide=wait)
    assert a.checkpoint() == b.checkpoint() == cp
    for p, q in zip(a._gate.parameters(), b._gate.parameters()):
        assert p.data_ptr() != q.data_ptr()
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert a._optimizer.state[p][key].data_ptr() != b._optimizer.state[q][key].data_ptr()
    for i in range(4, 10):
        assert step(a, i) == step(parent, i)
        assert a.budget == parent.budget and a.last_decision == parent.last_decision
    assert a.checkpoint() == parent.checkpoint()
    assert b.checkpoint() == cp
    step(b, 4)
    step(b, 5)
    assert b.checkpoint().state == cp.state and b.state_version == cp.budget.accepted
    assert a.state_version > b.state_version
    assert session(client="b").budget.completed == 0


def test_checkpoint_rejects_incompatible_or_incomplete():
    replay = session()
    with pytest.raises(ValueError):
        replay.checkpoint()
    step(replay, 0)
    cp = replay.checkpoint()
    for bad in (replace(cp, state=b"bad"), replace(cp, history=()), replace(cp, checksum=""),
                replace(cp, origin=START), replace(cp, budget=replace(cp.budget, steps=1))):
        with pytest.raises(ValueError):
            replay.restore(bad)
    for other in (session(client="b"), session(architecture="nonlinear"),
                  session(OnlineConfig(max_attempts=2))):
        with pytest.raises(ValueError):
            other.restore(cp)
    replay.issue(Predictors(event(1), [0.]*7, [0., 1.], [1., 1.]))
    with pytest.raises(ValueError):
        replay.checkpoint()


def test_checkpoint_rechecks_structure_even_with_new_checksum():
    replay = session()
    step(replay, 0)
    cp = replay.checkpoint()
    for bad in (replace(cp, state=b"bad"), replace(cp, history=()),
                replace(cp, budget=replace(cp.budget, steps=4))):
        with pytest.raises(ValueError):
            replay.restore(replace(bad, checksum=bad.digest()))


def test_optimizer_cannot_claim_other_gate_parameters():
    replay, sibling = session(), session()
    replay._optimizer.param_groups[0]["params"] = list(sibling._gate.parameters())
    step(replay, 0)
    with pytest.raises(ValueError, match="ownership"):
        replay.checkpoint()
    assert not sibling._optimizer.state and sibling.budget.completed == 0


def test_only_recent_completed_examples_contribute_to_loss():
    replay = session(OnlineConfig(history_window=2, decision_cadence=3))
    step(replay, 0, 99.)
    step(replay, 1, -1.)
    current = step(replay, 2, -1.)
    assert replay.last_decision.before == pytest.approx(current.crps_z, abs=1e-14)
    assert replay.last_decision.after < replay.last_decision.before
    assert replay.history[-1].forecast.weights == (.5, .5)
    assert replay.history[-1].crps_z == current.crps_z


def test_failed_inference_cannot_issue_or_checkpoint():
    replay = session()
    step(replay, 0)
    with pytest.raises(ValueError):
        replay.issue(Predictors(event(1), [1.]*7, [1e308, -1e308], [1., 1.]))
    assert replay.failed and replay.pending is None
    with pytest.raises(ValueError):
        replay.checkpoint()


def test_live_warmup_gap_zero_and_rotation():
    live = warm()
    short = LiveWindow(live.scaler, live.hours[1:])
    with pytest.raises(ValueError):
        short.inputs(event())
    for bad in (START, START + 2*HOUR, START - HOUR):
        with pytest.raises(ValueError):
            short.warm(bad, 0.)
    for bad in (None, np.nan, True, -1.):
        with pytest.raises(ValueError):
            short.warm(START, bad)
    x, features = live.inputs(event())
    raw = np.array([[y for _, y in live.hours]])
    np.testing.assert_array_equal(x, (raw - 2).astype(np.float32))
    np.testing.assert_array_equal(features, gate_features(raw-2).astype(np.float32)[0])
    x.fill(0)
    assert live.inputs(event())[0][0, 0] != 0
    replay = session(live=live)
    step(replay, 0, -2.)
    assert replay.live.hours[-1] == (START + HOUR, 0.)
    assert replay.live.hours[:-1] == live.hours[1:]
    with pytest.raises(ValueError):
        replay.live.inputs(event(2))


def test_future_mutation_and_live_feature_causality():
    def run(change):
        replay = session(OnlineConfig(history_window=2, decision_cadence=2), live=warm())
        return [step(replay, i, 1. if i == change else -1.) for i in range(6)]

    base, changed = run(-1), run(3)
    assert base[:3] == changed[:3]
    assert base[3].forecast == changed[3].forecast and base[3].crps_z != changed[3].crps_z
    assert base[4].forecast.inputs.features != changed[4].forecast.inputs.features
    assert base[4].forecast.state_version == changed[4].forecast.state_version == 2
