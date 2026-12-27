"""Frozen client standardization and causal features for development windows."""

import json
import platform
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from aegisloop.config import Config
from aegisloop.data import PAYLOAD_LIMIT, fingerprint
from aegisloop.npz_rows import read_rows
from aegisloop.run_logging import create_run_dir, run_logger
from aegisloop.windows import STEP, Series, read_development

FEATURES = ("mean", "population_sd", "slope_per_hour", "pearson_lag1", "pearson_lag24",
            "latest_difference", "last6_sd_over_full_sd_plus_epsilon")
EPSILON = 1e-8
WIDTH = 48


@dataclass(frozen=True)
class ClientScaler:
    """Population moments in kW, with inclusive valid-observation endpoints."""

    client_id: str
    mean: float
    sd: float
    count: int
    fit_start: str
    fit_end: str
    source_sha256: str

    def normalize(self, values):
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.sd

    def inverse_point(self, values):
        return self.mean + self.sd * np.asarray(values, dtype=np.float64)

    inverse_mean = inverse_point

    def inverse_sd(self, values):
        return self.sd * np.asarray(values, dtype=np.float64)

    def inverse_variance(self, values):
        return self.sd ** 2 * np.asarray(values, dtype=np.float64)


def fit_scaler(client: str, series: Series, digest: str) -> ClientScaler:
    """Count each valid expert-fit hour once. Fail on degenerate scale."""
    fit = (series.partitions == "expert_fit") & np.isfinite(series.demand)
    times = series.timestamps[fit]
    if not len(times) or np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, "s")):
        raise ValueError(f"{client}: expected unique ascending valid expert-fit hours")
    values = series.demand[fit].astype(np.float64)
    mean, sd = float(values.mean()), float(values.std(ddof=0))
    if not np.isfinite([mean, sd]).all() or sd <= 1e-12 * max(1., abs(mean)):
        raise ValueError(f"{client}: zero or near-zero expert-fit standard deviation")
    return ClientScaler(client, mean, sd, len(values), str(times[0]), str(times[-1]), digest)


def gate_features(history: np.ndarray) -> np.ndarray:
    """Compute one ordered feature row per 48-hour normalized history in float64."""
    x = np.asarray(history, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("expected finite (N, 48) historical inputs")

    def pearson(lag: int) -> np.ndarray:
        left, right = x[:, :-lag], x[:, lag:]
        a = left - left.mean(axis=1, keepdims=True)
        b = right - right.mean(axis=1, keepdims=True)
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        defined = (np.ptp(left, axis=1) > 0) & (np.ptp(right, axis=1) > 0) & (denominator > 0)
        return np.divide((a * b).sum(axis=1), denominator, out=np.zeros(len(x)), where=defined)

    hours = np.arange(WIDTH) - (WIDTH - 1) / 2
    sd = x.std(axis=1)
    slope = ((x - x[:, :1]) * hours).sum(axis=1) / (hours @ hours)
    ratio = x[:, -6:].std(axis=1) / (sd + EPSILON)
    constant = np.ptp(x, axis=1) == 0
    sd[constant] = ratio[constant] = 0
    return np.column_stack((x.mean(axis=1), sd, slope, pearson(1), pearson(24),
                            x[:, -1] - x[:, -2], ratio))


def _checked(path: Path, reference: dict) -> None:
    if fingerprint(path, PAYLOAD_LIMIT) != reference:
        raise ValueError(f"fingerprint mismatch: {path}")


def _validate(arrays: dict[str, np.ndarray]) -> None:
    n = len(arrays["y_raw"])
    for name, shape in (("X_raw", (n, WIDTH)), ("y_raw", (n,)), ("X_normalized", (n, WIDTH)),
                        ("y_normalized", (n,)), ("gate_features", (n, len(FEATURES)))):
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"invalid values or dimensions in {name}")
    origins, targets = arrays["forecast_origins"], arrays["target_timestamps"]
    if (origins.shape != (n,) or targets.shape != (n,) or np.any(targets - origins != STEP)
            or np.any(np.diff(targets) <= np.timedelta64(0, "s"))):
        raise ValueError("invalid forecast timestamps")


def load_partition(directory: Path, client: str, partition: str) -> dict[str, np.ndarray]:
    """Load an expert partition. Gate development requires the restricted reader."""
    if partition not in ("expert_fit", "expert_validation", "expert_calibration"):
        raise KeyError(partition)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return _load_slice(directory, manifest, client, partition, manifest["clients"][client]["slices"][partition])


def _load_slice(directory: Path, manifest: dict, client: str, partition: str,
                bounds: list[int]) -> dict[str, np.ndarray]:
    """Read a verified slice within a declared calendar block."""
    info = manifest["clients"][client]
    start, stop = bounds
    first, last = info["slices"][partition]
    if not first <= start < stop <= last:
        raise ValueError("Slice outside partition")
    archive = directory / info["artifact"]["path"]
    _checked(archive, info["artifact"])
    with zipfile.ZipFile(archive) as data:
        arrays = {key: read_rows(data, key, start, stop).copy() for key in
                  ("X_raw", "X_normalized", "y_raw", "y_normalized", "gate_features",
                   "forecast_origins", "target_timestamps")}
    _validate(arrays)
    block = next(b for b in manifest["development_blocks"] if b["name"] == partition)
    targets = arrays["target_timestamps"]
    if (len(targets) != stop - start or np.any(targets < np.datetime64(block["start"]))
            or np.any(targets >= np.datetime64(block["end_exclusive"]))):
        raise ValueError("samples disagree with partition bounds")
    return arrays


def build_dataset(source: Path, stage: Path) -> None:
    """Bind Phase 2B.1 windows to their hourly source and serialize all client arrays."""
    previous = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if (previous["lookback_hours"], previous["horizon_hours"]) != (WIDTH, 1):
        raise ValueError("Phase 2B.2 requires 48-hour histories and a one-hour horizon")
    prepared = Path(previous["phase2a"])
    for name in ("development_hourly.csv", "splits.json", "selected_clients.json"):
        _checked(prepared / name, previous["phase2a_inputs"][name])
    series = read_development(prepared)
    blocks = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))["blocks"][:-1]
    reference = previous["artifacts"]["windows.npz"]
    _checked(source / "windows.npz", reference)
    with np.load(source / "windows.npz", allow_pickle=False) as raw:
        clients, partitions = raw["client_id"], raw["partition"]
        targets, origins = raw["target_timestamp"], raw["forecast_origin"]
        if (not np.isin(clients, list(series)).all()
                or not np.isin(partitions, [b["name"] for b in blocks]).all()
                or np.any(targets >= np.datetime64(blocks[-1]["end_exclusive"]))):
            raise ValueError("unexpected client or non-development window")
        X, y = raw["X"], raw["y"]
    manifest = {
        "schema_version": 1, "source_windows": reference, "source_inputs": previous["phase2a_inputs"],
        "phase2b1_directory": str(source), "phase2a_directory": str(prepared),
        "lookback_hours": WIDTH, "horizon_hours": 1, "gate_feature_order": FEATURES,
        "ratio_epsilon": EPSILON, "development_blocks": blocks, "clients": {},
        "python": platform.python_version(), "numpy": np.__version__, "random_seed": None,
    }
    for client, observations in series.items():
        scaler = fit_scaler(client, observations, previous["phase2a_inputs"]["development_hourly.csv"]["sha256"])
        mask = clients == client
        x_raw, y_raw = X[mask], y[mask]
        x_z = scaler.normalize(x_raw)
        arrays = {"X_raw": x_raw, "y_raw": y_raw, "X_normalized": x_z.astype("float32"),
                  "y_normalized": scaler.normalize(y_raw).astype("float32"),
                  "gate_features": gate_features(x_z).astype("float32"),
                  "forecast_origins": origins[mask], "target_timestamps": targets[mask]}
        _validate(arrays)
        slices = {}
        times = arrays["target_timestamps"]
        for block in blocks:
            start, stop = times.searchsorted(np.array([block["start"], block["end_exclusive"]], dtype=times.dtype))
            if np.count_nonzero(partitions[mask] == block["name"]) != stop - start or not np.all(
                    partitions[mask][start:stop] == block["name"]):
                raise ValueError("raw partition labels disagree with target timestamps")
            slices[block["name"]] = [int(start), int(stop)]
        archive = stage / f"{client}.npz"
        np.savez_compressed(archive, **arrays)
        manifest["clients"][client] = {"scaler": asdict(scaler), "slices": slices,
                                        "artifact": fingerprint(archive, PAYLOAD_LIMIT)}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_model_ready(config: Config, windows_dir: Path) -> Path:
    """Publish a new run only after every partition passes a saved-array check."""
    directory = create_run_dir(Path(config.experiment.output_dir), "data-model-ready")
    with run_logger(directory) as logger, tempfile.TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        build_dataset(windows_dir, stage)
        manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
        for client, info in manifest["clients"].items():
            for partition in info["slices"]:
                _load_slice(stage, manifest, client, partition, info["slices"][partition])
        result = directory / "results"
        stage.rename(result)
        logger.info("model_ready_verified", extra={"details": {"directory": str(result)}})
    return result
