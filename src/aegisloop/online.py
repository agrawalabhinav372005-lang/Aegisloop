"""Gate-only adaptation on completed examples. No archive or expert model access."""

import io
import json
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import astuple, dataclass, replace
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter_ns, process_time_ns

import numpy as np
import torch

from aegisloop.config import ControllerConfig
from aegisloop.gate import Gate
from aegisloop.gate_data import FeatureScaler
from aegisloop.live import LiveWindow
from aegisloop.model_ready import WIDTH
from aegisloop.replay import Completed, History, Predictors, Replay, wait
from aegisloop.torch_mixture import TorchGaussianPair


@dataclass(frozen=True, slots=True)
class OnlineConfig:
    """Version 1 is a synthetic protocol. All limits apply per client and branch."""

    version: int = 1
    history_window: int = ControllerConfig().history_window
    decision_cadence: int = ControllerConfig().decision_cadence
    update_steps: int = ControllerConfig().update_steps
    objective: str = "exact_mixture_crps"
    optimizer: str = "Adam"
    learning_rate: float = .001
    max_attempts: int = 4
    max_steps: int = 12
    device: str = "cpu"
    threads: int = 1
    deterministic: bool = True

    def __post_init__(self):
        positive = (self.history_window, self.decision_cadence, self.update_steps)
        if (any(type(x) is not int or x <= 0 for x in positive)
                or any(type(x) is not int or x < 0 for x in (self.max_attempts, self.max_steps))
                or type(self.learning_rate) not in (float, int) or not 0 < self.learning_rate < float("inf")
                or type(self.version) is not int or self.version != 1
                or any(type(x) is not str for x in (self.objective, self.optimizer, self.device))
                or self.objective != "exact_mixture_crps" or self.optimizer != "Adam"
                or self.device != "cpu" or type(self.threads) is not int or self.threads != 1
                or self.deterministic is not True):
            raise ValueError("Invalid online configuration")

    @classmethod
    def load(cls, path: Path) -> "OnlineConfig":
        fields = json.loads(path.read_text(encoding="utf-8"))
        if type(fields) is not dict or fields.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("Incomplete or unknown online settings")
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class Budget:
    completed: int = 0
    opportunities: int = 0
    waits: int = 0
    requested: int = 0
    attempts: int = 0
    accepted: int = 0
    rejected: int = 0
    steps: int = 0

    def remaining(self, config: OnlineConfig) -> tuple[int, int]:
        return config.max_attempts - self.attempts, config.max_steps - self.steps

    def validate(self, config: OnlineConfig) -> None:
        """Check conservation of decisions, attempts and spent work on restoration."""
        first = (config.history_window + config.decision_cadence - 1) // config.decision_cadence
        eligible = max(0, self.completed // config.decision_cadence - first + 1)
        if (any(type(x) is not int or x < 0 for x in astuple(self))
                or self.completed == 0 or self.opportunities != eligible
                or self.opportunities != self.waits + self.requested
                or self.requested != self.accepted + self.rejected
                or not self.accepted <= self.attempts <= self.requested
                or not self.accepted * config.update_steps <= self.steps <= self.attempts * config.update_steps
                or min(self.remaining(config)) < 0):
            raise ValueError("Invalid checkpoint counters")


@dataclass(frozen=True, slots=True)
class Decision:
    completed: int
    action: str
    status: str
    version: int
    steps: int = 0
    before: float | None = None
    after: float | None = None


@dataclass(frozen=True, slots=True)
class Timing:
    completed: int
    cpu_ns: int
    wall_ns: int


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """In-memory boundary snapshot. Tensor storage is serialized into immutable bytes."""

    client: str
    first_origin: datetime
    origin: datetime
    references: tuple[str, str]
    config: OnlineConfig
    scaler: FeatureScaler
    live: LiveWindow | None
    architecture: str
    seed: int
    history: History
    budget: Budget
    state: bytes
    checksum: str = ""

    def digest(self) -> str:
        # Local corruption check, not authentication of external checkpoints.
        return sha256(repr(replace(self, checksum="")).encode()).hexdigest()


def _validate_optimizer(gate: Gate, optimizer: torch.optim.Adam, steps: int) -> None:
    """Verify exact ownership, moment shapes and the committed Adam step count."""
    params = list(gate.parameters())
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    if (len(owned) != len(params) or any(a is not b for a, b in zip(owned, params))
            or len(optimizer.state) != (len(params) if steps else 0)):
        raise ValueError("Optimizer ownership or state mismatch")
    for p in params:
        if p.device.type != "cpu" or p.dtype != torch.float64 or not torch.isfinite(p).all():
            raise ValueError("Invalid gate parameter")
        if steps:
            state = optimizer.state.get(p, {})
            if (state.keys() != {"step", "exp_avg", "exp_avg_sq"}
                    or state["step"].shape != () or state["step"].item() != steps):
                raise ValueError("Invalid Adam step state")
            for key in ("exp_avg", "exp_avg_sq"):
                m = state[key]
                if (m.shape != p.shape or m.dtype != p.dtype or m.device != p.device
                        or not torch.isfinite(m).all() or (key == "exp_avg_sq" and (m < 0).any())):
                    raise ValueError("Invalid Adam moment")


class OnlineReplay(Replay):
    """Own one isolated gate and Adam optimizer. Callbacks select actions from history only."""

    def __init__(self, gate: Gate, scaler: FeatureScaler, first_origin: datetime,
                 checkpoint_sha256: str, provenance_sha256: str, *,
                 config: OnlineConfig = OnlineConfig(), decide: Callable[[History], str] = wait,
                 live: LiveWindow | None = None):
        if type(config) is not OnlineConfig or type(gate) is not Gate or type(scaler) is not FeatureScaler:
            raise ValueError("Expected validated gate, scaler and configuration")
        super().__init__(scaler.client, first_origin, self._logits, checkpoint_sha256,
                         provenance_sha256, decide, config.history_window)
        if live is not None and (type(live) is not LiveWindow or live.scaler.client_id != self._client
                                 or len(live.hours) != WIDTH or live.hours[-1][0] != first_origin):
            raise ValueError("Invalid initial live window")
        torch.set_num_threads(config.threads)
        torch.use_deterministic_algorithms(config.deterministic)
        self.config = config
        self.scaler = scaler
        self.live = live
        self._first_origin = first_origin
        self._gate = Gate(gate.architecture, gate.seed).eval()
        self._gate.load_state_dict(gate.state_dict(), strict=True)
        self._optimizer = torch.optim.Adam(self._gate.parameters(), lr=config.learning_rate)
        _validate_optimizer(self._gate, self._optimizer, 0)
        self.budget = Budget()
        self.last_decision: Decision | None = None
        self.timings: list[Timing] = []

    @property
    def state_version(self) -> int:
        return self.budget.accepted

    @torch.inference_mode()
    def _logits(self, inputs: Predictors) -> torch.Tensor:
        if self.live is not None and self.live.inputs(inputs.event)[1] != inputs.features:
            raise ValueError("Predictor row disagrees with the live history")
        row = self.scaler.transform(np.array([inputs.features]))
        return self._gate(torch.from_numpy(row))[0]

    def _after_score(self, result: Completed) -> None:
        if self.live is not None:
            self.live = self.live.advance(result)
        n = self.budget.completed + 1
        self.budget = replace(self.budget, completed=n)
        self.last_decision = None
        if n < self.config.history_window or n % self.config.decision_cadence:
            return
        self.budget = replace(self.budget, opportunities=self.budget.opportunities + 1)
        action = self._decide(self.history)
        if type(action) is not str or action not in ("A0", "A1"):
            raise ValueError("Expected A0 or A1")
        if action == "A0":
            self.budget = replace(self.budget, waits=self.budget.waits + 1)
            self.last_decision = Decision(n, action, "wait", self.state_version)
            return
        self.budget = replace(self.budget, requested=self.budget.requested + 1)
        attempts, steps = self.budget.remaining(self.config)
        if attempts == 0 or steps < self.config.update_steps:
            self.budget = replace(self.budget, rejected=self.budget.rejected + 1)
            self.last_decision = Decision(n, action, "budget_exhausted", self.state_version)
            return
        self._update()

    def _objective(self, gate: Gate) -> torch.Tensor:
        """Recompute weights from current parameters, using a detached completed batch."""
        rows = [r.forecast.inputs for r in self.history]
        x = torch.from_numpy(self.scaler.transform(np.array([r.features for r in rows])))
        means = torch.tensor([r.means_z for r in rows], dtype=torch.float64)
        scales = torch.tensor([r.scales_z for r in rows], dtype=torch.float64)
        targets = torch.tensor([r.observation.actual_z for r in self.history], dtype=torch.float64)
        pair = TorchGaussianPair(means, scales, gate(x))
        pair.moments()
        return pair.scores(targets, reduction="mean")[1]

    def _loss(self, gate: Gate) -> torch.Tensor:
        loss = self._objective(gate)
        if loss.shape != () or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite or nonscalar CRPS")
        return loss

    @torch.enable_grad()
    def _update(self) -> None:
        """Train a private candidate. Only a complete, finite transaction replaces live state."""
        b = self.budget
        _validate_optimizer(self._gate, self._optimizer, b.accepted * self.config.update_steps)
        self.budget = replace(b, attempts=b.attempts + 1)
        cpu, wall = process_time_ns(), perf_counter_ns()
        before = after = None
        status = "failed"
        try:
            gate, optimizer = deepcopy((self._gate, self._optimizer))
            _validate_optimizer(gate, optimizer, b.accepted * self.config.update_steps)
            for i in range(self.config.update_steps):
                if self.budget.remaining(self.config)[1] <= 0:
                    raise RuntimeError("Step budget exhausted during transaction")
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(gate)
                if i == 0:
                    before = loss.item()
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in gate.parameters()):
                    raise FloatingPointError("Nonfinite or missing gradient")
                # Charge even a call that fails partway through Adam's parameter updates.
                self.budget = replace(self.budget, steps=self.budget.steps + 1)
                optimizer.step()
                _validate_optimizer(gate, optimizer, b.accepted * self.config.update_steps + i + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                after = self._loss(gate).item()
            self._gate, self._optimizer = gate, optimizer
            self.budget = replace(self.budget, accepted=b.accepted + 1)
            status = "committed"
        except (FloatingPointError, ValueError) as exc:
            status = f"rejected: {exc}"
        finally:
            if status != "committed":
                self.budget = replace(self.budget, rejected=b.rejected + 1)
            self.last_decision = Decision(b.completed, "A1", status, self.state_version,
                                          self.budget.steps - b.steps, before, after)
            self.timings.append(Timing(b.completed, process_time_ns() - cpu, perf_counter_ns() - wall))

    def checkpoint(self) -> Checkpoint:
        if self.failed or self._busy or self.pending is not None or not self.history:
            raise ValueError("Checkpoint requires a healthy completed boundary")
        self.budget.validate(self.config)
        _validate_optimizer(self._gate, self._optimizer, self.state_version * self.config.update_steps)
        stream = io.BytesIO()
        torch.save(dict(gate=self._gate.state_dict(), optimizer=self._optimizer.state_dict()), stream)
        snapshot = Checkpoint(self._client, self._first_origin, self._origin, self._references,
                              self.config, self.scaler, self.live, self._gate.architecture,
                              self._gate.seed, self.history, self.budget, stream.getvalue())
        return replace(snapshot, checksum=snapshot.digest())

    def restore(self, snapshot: Checkpoint, *, decide: Callable[[History], str] | None = None) -> "OnlineReplay":
        """Fork an independent continuation from a compatible completed boundary."""
        if (self.failed or self._busy or self.pending is not None or type(snapshot) is not Checkpoint
                or type(snapshot.state) is not bytes or snapshot.checksum != snapshot.digest()
                or (snapshot.client, snapshot.first_origin, snapshot.references, snapshot.config,
                    snapshot.scaler, snapshot.architecture, snapshot.seed) !=
                   (self._client, self._first_origin, self._references, self.config, self.scaler,
                    self._gate.architecture, self._gate.seed)
                or (snapshot.live is None) != (self.live is None)
                or (self.live is not None and snapshot.live.scaler != self.live.scaler)):
            raise ValueError("Invalid or incompatible online checkpoint")
        b, cfg = snapshot.budget, self.config
        if type(b) is not Budget:
            raise ValueError("Invalid checkpoint budget")
        b.validate(cfg)
        if (snapshot.origin != self._first_origin + timedelta(hours=b.completed)
                or type(snapshot.history) is not tuple or len(snapshot.history) != min(cfg.history_window, b.completed)):
            raise ValueError("Invalid checkpoint history length or position")
        for i, row in enumerate(reversed(snapshot.history)):
            if (type(row) is not Completed or row.observation.event != row.forecast.inputs.event
                    or row.observation.event.client != self._client
                    or row.observation.event.target != snapshot.origin - timedelta(hours=i)
                    or not 0 <= row.forecast.state_version <= b.accepted
                    or (row.forecast.checkpoint_sha256, row.forecast.provenance_sha256) != self._references):
                raise ValueError("Invalid checkpoint history")
        child = OnlineReplay(Gate(snapshot.architecture, snapshot.seed), self.scaler, snapshot.origin,
                             *self._references, config=cfg, decide=self._decide if decide is None else decide,
                             live=snapshot.live)
        child._restore_state(snapshot.state)
        _validate_optimizer(child._gate, child._optimizer, b.accepted * cfg.update_steps)
        child._first_origin = self._first_origin
        child._history = deque(snapshot.history, maxlen=cfg.history_window)
        child.budget = b
        return child

    def _restore_state(self, payload: bytes) -> None:
        """Load only the exact gate and Adam schema into a fresh branch."""
        try:
            state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            opt = state["optimizer"]
            if (state.keys() != {"gate", "optimizer"} or opt.keys() != {"state", "param_groups"}
                    or opt["param_groups"] != self._optimizer.state_dict()["param_groups"]):
                raise ValueError("Invalid optimizer configuration")
            for key, param in self._gate.state_dict().items():
                if state["gate"][key].dtype != param.dtype:
                    raise ValueError("Incorrect gate dtype")
            self._gate.load_state_dict(state["gate"], strict=True)
            self._optimizer.load_state_dict(opt)
        except (AttributeError, EOFError, KeyError, RuntimeError, TypeError, IndexError, UnpicklingError) as exc:
            raise ValueError("Malformed gate or optimizer state") from exc
