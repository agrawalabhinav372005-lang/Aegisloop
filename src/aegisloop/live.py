"""Causal 48-hour context for one client. Warm-up and completed targets are separate."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite

import numpy as np

from aegisloop.model_ready import WIDTH, ClientScaler, gate_features
from aegisloop.replay import Completed, Event, Predictors, _vector, validate_hour


@dataclass(frozen=True, slots=True)
class LiveWindow:
    """Immutable context, safe to retain across independent replay branches."""

    scaler: ClientScaler
    hours: tuple[tuple[datetime, float], ...] = ()

    def __post_init__(self):
        if (type(self.scaler) is not ClientScaler or type(self.hours) is not tuple
                or len(self.hours) > WIDTH):
            raise ValueError("Invalid live context")
        mean, sd = _vector([self.scaler.mean, self.scaler.sd], 2)
        if sd <= 0:
            raise ValueError("Nonpositive demand scale")
        previous = None
        for stamp, value in self.hours:
            validate_hour(self.scaler.client_id, stamp)
            if previous is not None and stamp - previous != timedelta(hours=1):
                raise ValueError("Duplicate or missing hour")
            if _vector([value], 1)[0] < 0:
                raise ValueError("Negative demand")
            previous = stamp
        object.__setattr__(self, "hours", tuple((t, float(y)) for t, y in self.hours))

    def warm(self, stamp: datetime, actual_kw: float) -> "LiveWindow":
        if len(self.hours) == WIDTH:
            raise ValueError("Warm-up complete. Supply a scored observation")
        return LiveWindow(self.scaler, self.hours + ((stamp, actual_kw),))

    def inputs(self, event: Event) -> tuple[np.ndarray, tuple[float, ...]]:
        """Return a fresh normalized expert row and the original seven float32 features."""
        if (type(event) is not Event or event.client != self.scaler.client_id
                or len(self.hours) != WIDTH or self.hours[-1][0] != event.origin):
            raise ValueError("Expected 48 consecutive hours ending at the forecast origin")
        raw = np.array([[value for _, value in self.hours]])
        z = self.scaler.normalize(raw)
        features = gate_features(z).astype(np.float32)[0]
        return z.astype(np.float32), _vector(features, len(features))

    def advance(self, result: Completed) -> "LiveWindow":
        """Only the current scored event can shift the window by one hour."""
        if type(result) is not Completed:
            raise ValueError("Expected a completed forecast")
        obs = result.observation
        inputs = result.forecast.inputs
        if (obs.event != inputs.event or obs.actual_kw is None or not isfinite(result.crps_z)
                or not isfinite(result.nll_z) or self.scaler.normalize(obs.actual_kw) != obs.actual_z
                or self.inputs(obs.event)[1] != inputs.features):
            raise ValueError("Inconsistent completed event or demand")
        return LiveWindow(self.scaler, self.hours[1:] + ((obs.event.target, obs.actual_kw),))
