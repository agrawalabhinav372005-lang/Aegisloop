"""Synthetic gate-only verification. No real dataset or accepted checkpoint is opened."""

import platform
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from aegisloop.gate import Gate
from aegisloop.gate_data import FeatureScaler
from aegisloop.live import LiveWindow
from aegisloop.mlp_screen import digest, save
from aegisloop.model_ready import ClientScaler
from aegisloop.online import OnlineConfig, OnlineReplay
from aegisloop.replay import Event, Observation, Predictors, wait
from aegisloop.run_logging import create_run_dir
from aegisloop.windows import write_table

HOUR = timedelta(hours=1)
START = datetime(2020, 1, 3)
MEANS = (-1., 1.)
SCALES = (.4, .4)
SCENARIOS = {"stable": (0., 0.), "ridge_shift": (1., -1.), "mlp_shift": (-1., 1.)}


def _step(replay: OnlineReplay, i: int, levels: tuple[float, float]):
    """Demand is generated only after issuance. The synthetic experts are fixed."""
    event = Event(replay.scaler.client, START + i * HOUR, START + (i+1) * HOUR)
    _, features = replay.live.inputs(event)
    issued = replay.issue(Predictors(event, features, MEANS, SCALES))
    y = levels[int(i >= 72)] + .2 * np.sin(2 * np.pi * i / 24)
    actual_kw = 2 + y
    result = replay.observe(Observation(event, replay.live.scaler.normalize(actual_kw).item(), actual_kw))
    if (result.forecast is not issued or issued.inputs.means_z != MEANS or issued.inputs.scales_z != SCALES
            or issued.state_version != replay.state_version - int(
                replay.last_decision is not None and replay.last_decision.status == "committed")):
        raise ValueError("Changed expert distribution or incorrect issuance version")
    return result


def _run_case(architecture: str, scenario: str, config: OnlineConfig, tables: dict) -> None:
    levels = SCENARIOS[scenario]
    scaler = ClientScaler(scenario, 2., 1., 48, "synthetic", "synthetic", "synthetic")
    live = LiveWindow(scaler)
    for i in range(-48, 0):
        live = live.warm(START + (i+1) * HOUR, 2 + levels[0] + .2 * np.sin(2 * np.pi * i / 24))
    feature_scaler = FeatureScaler(scenario, (0.,)*7, (1.,)*7)
    gate = Gate(architecture, 7)
    initial = [p.detach().clone() for p in gate.parameters()]
    parent = OnlineReplay(gate, feature_scaler, START, "synthetic-gate", "synthetic-experts",
                          config=config, live=live)
    shared = [_step(parent, i, levels) for i in range(24)]
    anchor = parent.checkpoint()
    for policy, decide in (("A0", wait), ("A1", lambda history: "A1")):
        branch = parent.restore(anchor, decide=decide)
        records = shared.copy()
        restored = None
        case = dict(architecture=architecture, scenario=scenario, policy=policy)
        for i in range(24, 144):
            row = _step(branch, i, levels)
            records.append(row)
            if restored is not None:
                if (_step(restored, i, levels) != row or restored.budget != branch.budget
                        or restored.last_decision != branch.last_decision):
                    raise ValueError("Continuation diverged")
            if i == 71:
                restored = branch.restore(branch.checkpoint())
            if branch.last_decision is not None:
                tables["decisions"].append(dict(**case, **asdict(branch.last_decision),
                                                remaining_attempts=branch.budget.remaining(config)[0],
                                                remaining_steps=branch.budget.remaining(config)[1]))
        if branch.checkpoint() != restored.checkpoint() or parent.checkpoint() != anchor:
            raise ValueError("Checkpoint or branch changed unexpectedly")
        if (branch.scaler != feature_scaler or branch.live.scaler != scaler
                or any(not torch.equal(a, b) for a, b in zip(initial, gate.parameters()))):
            raise ValueError("Frozen state changed")
        for i, row in enumerate(records):
            tables["forecasts"].append(dict(**case, observation=i+1, target=row.observation.event.target,
                                            actual_z=row.observation.actual_z, ridge=row.forecast.weights[0],
                                            mlp=row.forecast.weights[1], version=row.forecast.state_version,
                                            crps=row.crps_z, nll=row.nll_z))
        for timing in branch.timings:
            tables["timings"].append(dict(**case, **asdict(timing)))
        delta = torch.linalg.vector_norm(torch.cat([(a-b).flatten() for a,b in
                                                    zip(initial, branch._gate.parameters())])).item()
        if policy == "A0" and (delta or branch.budget.steps or branch._optimizer.state):
            raise ValueError("A0 changed adaptive state")
        tables["summary"].append(dict(**case, **asdict(branch.budget), parameter_delta=delta,
                                      initial_crps=np.mean([r.crps_z for r in records[:48]]),
                                      subsequent_crps=np.mean([r.crps_z for r in records[48:]]),
                                      post_shift_crps=np.mean([r.crps_z for r in records[72:]]),
                                      mean_crps=np.mean([r.crps_z for r in records]),
                                      last_ridge=records[-1].forecast.weights[0]))


def run() -> Path:
    path = Path("configs/online.json")
    config = OnlineConfig.load(path)
    out = create_run_dir(Path("runs"), "synthetic-online")
    save(out / "metadata.json", dict(run_id=out.name, config=asdict(config), config_sha256=digest(path),
         python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, gate_seed=7,
         means=MEANS, scales=SCALES, levels=SCENARIOS, command="python -m aegisloop.online_experiment",
         code={name: digest(Path(__file__).with_name(name)) for name in
               ("online_experiment.py", "online.py", "live.py", "replay.py", "gate.py", "torch_mixture.py")}))
    tables = {name: [] for name in ("summary", "forecasts", "decisions", "timings")}
    for architecture in ("linear", "nonlinear"):
        for scenario in SCENARIOS:
            _run_case(architecture, scenario, config, tables)
    for name, rows in tables.items():
        write_table(out / f"{name}.csv", rows)
    return out


if __name__ == "__main__":
    print(run())
