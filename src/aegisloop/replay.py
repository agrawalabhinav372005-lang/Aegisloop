"""One-hour prequential replay. Only completed examples reach the decision hook."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from numbers import Real

import numpy as np
import torch

from aegisloop.config import ControllerConfig
from aegisloop.gate_freeze import quantiles
from aegisloop.model_ready import FEATURES
from aegisloop.torch_mixture import TorchGaussianPair


def _vector(values, size: int) -> tuple[float, ...]:
    """Copy values into Python scalars, including tensors with live gradients."""
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise ValueError("Expected real numerical values")
        values = values.detach().cpu().double().numpy()
    # Inspect before numeric coercion turns a mixed boolean into 0 or 1.
    a = np.asarray(values, dtype=object)
    if a.shape != (size,) or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                                 or not isfinite(v) for v in a):
        raise ValueError(f"Expected {size} finite values")
    return tuple(float(v) for v in a)


def validate_hour(client: str, stamp: datetime) -> None:
    """Use the project's naive, unambiguous, whole-hour calendar."""
    if (type(client) is not str or not client or client.strip() != client or not client.isprintable()
            or type(stamp) is not datetime or stamp.tzinfo is not None or stamp.fold
            or stamp.minute or stamp.second or stamp.microsecond):
        raise ValueError("Invalid client or hourly timestamp")


@dataclass(frozen=True, slots=True)
class Event:
    client: str
    origin: datetime
    target: datetime

    def __post_init__(self):
        validate_hour(self.client, self.origin)
        validate_hour(self.client, self.target)
        if self.target - self.origin != timedelta(hours=1):
            raise ValueError("Expected one client and consecutive hourly timestamps")


@dataclass(frozen=True, slots=True)
class Predictors:
    """One causal feature row and the frozen expert distributions in normalized units."""

    event: Event
    features: tuple[float, ...]
    means_z: tuple[float, ...]
    scales_z: tuple[float, ...]

    def __post_init__(self):
        if type(self.event) is not Event:
            raise ValueError("Invalid forecast event")
        for name, size in (("features", len(FEATURES)), ("means_z", 2), ("scales_z", 2)):
            object.__setattr__(self, name, _vector(getattr(self, name), size))
        if min(self.scales_z) <= 0:
            raise ValueError("Nonpositive expert scale")


@dataclass(frozen=True, slots=True)
class Forecast:
    """Self-contained normalized distribution. The reference binds the scaler and checkpoints."""

    inputs: Predictors
    logits: tuple[float, ...]
    weights: tuple[float, ...]
    mean_z: float
    variance_z: float
    quantiles_z: tuple[float, ...]
    state_version: int
    checkpoint_sha256: str
    provenance_sha256: str
    expert_order: tuple[str, str] = ("ridge", "mlp")


@dataclass(frozen=True, slots=True)
class Observation:
    event: Event
    actual_z: float
    actual_kw: float | None = None

    def __post_init__(self):
        if type(self.event) is not Event:
            raise ValueError("Invalid observation")
        for key in ("actual_z", "actual_kw"):
            value = getattr(self, key)
            if key == "actual_kw" and value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Invalid observation")
            object.__setattr__(self, key, float(value))


@dataclass(frozen=True, slots=True)
class Completed:
    forecast: Forecast
    observation: Observation
    nll_z: float
    crps_z: float


class ObservationStream:
    """Release one matching observation per issuance. A bad event terminates the stream."""

    def __init__(self, observations: Iterable[Observation]):
        self._events = iter(observations)
        self._last: datetime | None = None
        self._owner: Replay | None = None
        self._failed = False

    def release(self, replay: "Replay") -> Observation:
        pending = replay.pending
        if (self._failed or pending is None or (self._owner is not None and self._owner is not replay)
                or (self._last is not None and pending.inputs.event.origin != self._last)):
            raise ValueError("No new consecutive forecast awaiting release")
        self._failed = True
        event = next(self._events, None)
        if type(event) is not Observation or event.event != pending.inputs.event:
            raise ValueError("Missing or mismatched observation")
        self._last = event.event.target
        self._owner = replay
        self._failed = False
        return event


History = tuple[Completed, ...]


def wait(history: History) -> str:
    """A0 owns no parameters, optimizer or calibration state."""
    return "A0"


def _pair(inputs: Predictors, logits: tuple[float, ...]) -> TorchGaussianPair:
    def row(values):
        return torch.tensor([values], dtype=torch.float64)

    return TorchGaussianPair(row(inputs.means_z), row(inputs.scales_z), row(logits))


class Replay:
    """One client and policy per instance. Keep the complete ledger outside the history."""

    def __init__(self, client: str, first_origin: datetime,
                 predict: Callable[[Predictors], torch.Tensor],
                 checkpoint_sha256: str, provenance_sha256: str,
                 decide: Callable[[History], str] = wait,
                 history_window: int = ControllerConfig().history_window):
        validate_hour(client, first_origin)
        if not callable(predict) or not callable(decide):
            raise ValueError("Expected callable predictor and decision hooks")
        if type(history_window) is not int or history_window <= 0:
            raise ValueError("Expected a positive history window")
        if any(type(ref) is not str or not ref for ref in (checkpoint_sha256, provenance_sha256)):
            raise ValueError("Missing forecast references")
        self._client = client
        self._origin = first_origin
        self._predict = predict
        self._decide = decide
        self._references = (checkpoint_sha256, provenance_sha256)
        self._history = deque(maxlen=history_window)
        self._pending: Forecast | None = None
        self._busy = False
        self._failed = False

    @property
    def failed(self) -> bool:
        """A transition that raised after it began permanently closes the session."""
        return self._failed

    @property
    def history(self) -> History:
        return tuple(self._history)

    @property
    def pending(self) -> Forecast | None:
        return None if self._failed else self._pending

    @property
    def state_version(self) -> int:
        return 0

    def issue(self, inputs: Predictors) -> Forecast:
        """Snapshot the distribution before any outcome is available."""
        if self._failed or self._busy or self._pending is not None:
            raise ValueError("Forecast already pending or replay busy")
        if (type(inputs) is not Predictors or inputs.event.client != self._client
                or inputs.event.origin != self._origin):
            raise ValueError("Wrong client or discontinuous forecast")
        self._busy = True
        self._failed = True
        logits = _vector(self._predict(inputs), 2)
        pair = _pair(inputs, logits)
        mean, variance = pair.moments()
        weights = pair.weights.numpy()
        q = quantiles(pair.means.numpy(), pair.scales.numpy(), weights)
        if variance.item() <= 0 or np.any(np.diff(q[0]) <= 0):
            raise ValueError("Invalid predictive distribution")
        self._pending = Forecast(inputs, logits, _vector(weights[0], 2), mean.item(), variance.item(),
                                 _vector(q[0], 4), self.state_version, *self._references)
        self._busy = False
        self._failed = False
        return self._pending

    def observe(self, observation: Observation) -> Completed:
        """Score only the pending snapshot, then expose the completed suffix to the policy."""
        forecast = self._pending
        if (self._failed or self._busy or forecast is None or type(observation) is not Observation
                or observation.event != forecast.inputs.event):
            raise ValueError("Observation does not match a pending forecast")
        self._busy = True
        self._failed = True
        pair = _pair(forecast.inputs, forecast.logits)
        nll, crps = pair.scores(torch.tensor([observation.actual_z], dtype=torch.float64))
        if not isfinite(nll.item()) or not isfinite(crps.item()):
            raise ValueError("Nonfinite forecast score")
        result = Completed(forecast, observation, nll.item(), crps.item())
        self._pending = None
        self._history.append(result)
        self._origin = observation.event.target
        # A scored observation is final. An exception leaves the session terminal.
        self._after_score(result)
        self._busy = False
        self._failed = False
        return result

    def _after_score(self, result: Completed) -> None:
        action = self._decide(self.history)
        if type(action) is not str or action != "A0":
            raise ValueError("Only A0 is supported")
