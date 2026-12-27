"""Bounded, chronological inputs for the two inner gate splits."""

import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from aegisloop import complementarity as phase
from aegisloop.model_ready import FEATURES, ClientScaler, _load_slice, gate_features
from aegisloop.npz_rows import read_rows

TRAIN = (17192, 18859)
SELECTION = (18859, 19573)
CUTOFF = np.datetime64("2013-03-11T00:00:00")


def _features(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty (N, 7) features")
    return x


@dataclass(frozen=True)
class FeatureScaler:
    """Immutable population moments for one client's inner training histories."""

    client: str
    mean: tuple[float, ...]
    sd: tuple[float, ...]
    names: tuple[str, ...] = FEATURES
    rows: tuple[int, int] = TRAIN

    def __post_init__(self):
        for values in (self.mean, self.sd):
            if (not isinstance(values, tuple) or len(values) != len(FEATURES)
                    or any(type(v) not in (int, float) or not -np.inf < v < np.inf for v in values)):
                raise ValueError("Invalid feature scaler moments")
        if (not isinstance(self.client, str) or not self.client or self.names != FEATURES
                or self.rows != TRAIN or any(type(i) is not int for i in self.rows)
                or any(v < 0 for v in self.sd)):
            raise ValueError("Invalid feature scaler")

    @classmethod
    def fit(cls, client: str, features: np.ndarray) -> "FeatureScaler":
        x = _features(features)
        if len(x) != TRAIN[1] - TRAIN[0]:
            raise ValueError("Expected 1667 inner-training rows")
        mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
        constant = np.ptp(x, axis=0) == 0
        mean[constant], sd[constant] = x[0, constant], 0.
        return cls(client, tuple(mean.tolist()), tuple(sd.tolist()))

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Keep training-constant columns at zero on every subsequent split."""
        x = _features(features)
        out = np.divide(x - self.mean, self.sd, out=np.zeros_like(x), where=np.asarray(self.sd) > 0)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite scaled features")
        return out

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), allow_nan=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureScaler":
        record = json.loads(path.read_text(encoding="utf-8"))
        for key in ("mean", "sd", "names", "rows"):
            record[key] = tuple(record[key])
        return cls(**record)


@dataclass(frozen=True)
class GateBatch:
    features: Tensor
    means: Tensor
    scales: Tensor
    targets: Tensor
    client: str
    rows: tuple[int, int]
    origins: np.ndarray
    timestamps: np.ndarray


def _inner(client: str, bounds: tuple[int, int], scaler: FeatureScaler | None) -> tuple[GateBatch, FeatureScaler]:
    if type(bounds) is not tuple or len(bounds) != 2 or any(type(i) is not int for i in bounds):
        raise ValueError("Expected two integer row boundaries")
    if bounds not in (TRAIN, SELECTION) or (bounds == TRAIN) != (scaler is None):
        raise ValueError("Unexpected split or scaler")
    if scaler is not None and scaler.client != client:
        raise ValueError("Feature scaler client mismatch")
    manifest, protocol = phase.verified_development_source(client)
    info = manifest["clients"][client]
    first, end = protocol["rows"][client]["development_fit"]
    if (first, end) != (TRAIN[0], SELECTION[1]) or TRAIN[1] != SELECTION[0]:
        raise ValueError("Inconsistent inner splits")
    data = _load_slice(phase.SOURCE, manifest, client, "gate_development", list(bounds))
    t = data["target_timestamps"]
    start = np.datetime64(protocol["gate_start"]) if bounds == TRAIN else CUTOFF
    end_time = CUTOFF if bounds == TRAIN else np.datetime64(protocol["fit_end_exclusive"])
    if t[0] != start or t[-1] + phase.STEP != end_time:
        raise ValueError("Unexpected inner timestamps")
    demand = ClientScaler(**info["scaler"])
    x = demand.normalize(data["X_raw"])
    if (not np.array_equal(x.astype("float32"), data["X_normalized"])
            or not np.array_equal(gate_features(x).astype("float32"), data["gate_features"])):
        raise ValueError("Causal features disagree with histories")
    with zipfile.ZipFile(phase.ACCEPTED_RUN / f"{client}_development_fit.npz") as issued:
        lo, hi = bounds[0] - first, bounds[1] - first
        for key in ("target_timestamps", "forecast_origins", "gate_features"):
            if not np.array_equal(read_rows(issued, key, lo, hi), data[key]):
                raise ValueError("Issued rows disagree with source")
        means = read_rows(issued, "means_z", lo, hi).copy()
        scales = read_rows(issued, "scales_z", lo, hi).copy()
    if scaler is None:
        scaler = FeatureScaler.fit(client, data["gate_features"])
    features = scaler.transform(data["gate_features"])
    targets = demand.normalize(data["y_raw"])
    batch = GateBatch(torch.from_numpy(features), torch.from_numpy(means), torch.from_numpy(scales),
                      torch.from_numpy(targets), client, bounds, data["forecast_origins"], t)
    return batch, scaler


def load_inner_training(client: str) -> tuple[GateBatch, FeatureScaler]:
    """Read through row 18858 and fit the feature scaler once."""
    return _inner(client, TRAIN, None)


def load_inner_selection(scaler: FeatureScaler) -> GateBatch:
    """Use the frozen training scaler through row 19572 inclusive."""
    return _inner(scaler.client, SELECTION, scaler)[0]
