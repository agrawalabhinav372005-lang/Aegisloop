"""Load and validate the settings shared by AegisLoop experiments."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

MAX_SEED = 2**32 - 1


class ConfigError(ValueError):
    """An invalid or unreadable experiment configuration."""


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    device: str = "cpu"
    deterministic: bool = True
    output_dir: str = "runs"


@dataclass(frozen=True)
class ForecastConfig:
    lookback_hours: int = 48
    horizon_hours: int = 1


@dataclass(frozen=True)
class ControllerConfig:
    history_window: int = 32
    update_steps: int = 3
    decision_cadence: int = 24
    counterfactual_horizon: int = 24


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str = "data/raw"
    timeout_seconds: int = 30
    max_attempts: int = 3


@dataclass(frozen=True)
class PreparationConfig:
    output_dir: str = "data/processed"
    min_coverage_pct: int = 95
    max_activation_days: int = 30
    min_std_kw: float = 0.001
    min_cv: float = 0.001
    min_lag_pairs: int = 48
    selection_strategy: str = "stratified"


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig = ExperimentConfig()
    forecast: ForecastConfig = ForecastConfig()
    controller: ControllerConfig = ControllerConfig()
    data: DataConfig = DataConfig()
    preparation: PreparationConfig = PreparationConfig()


class _ConfigLoader(yaml.SafeLoader):
    """Use safe YAML types and reject duplicate settings."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        mapping: dict = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConfigError("configuration keys must be strings")
            if key in mapping:
                raise ConfigError(f"duplicate configuration key: {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def validate_seed(seed: int) -> None:
    """Enforce the seed range shared by Python, NumPy, and PyTorch."""
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}")


def _check_keys(values: dict, defaults: dict, location: str) -> None:
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ConfigError(f"unknown settings in {location}: {', '.join(sorted(unknown))}")


def _section(root: dict, name: str, defaults: dict) -> dict:
    values = root.get(name, {})
    if not isinstance(values, dict):
        raise ConfigError(f"{name} must be a mapping")
    _check_keys(values, defaults, name)
    for key, value in values.items():
        expected = type(defaults[key])
        if type(value) is not expected:
            raise ConfigError(f"{name}.{key} must have type {expected.__name__}")
        if expected is int and key != "seed" and value <= 0:
            raise ConfigError(f"{name}.{key} must be positive")
    return defaults | values


def load_config(path: Path | str | None = None) -> Config:
    """Load an optional YAML mapping over the built-in defaults."""
    defaults = Config()
    if path is None:
        return defaults
    try:
        root = yaml.load(Path(path).read_text(encoding="utf-8-sig"), Loader=_ConfigLoader)
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as exc:
        raise ConfigError(f"could not read configuration {path}: {exc}") from exc
    if not isinstance(root, dict):
        raise ConfigError("configuration must be a YAML mapping")

    sections = asdict(defaults)
    _check_keys(root, sections, "configuration")
    experiment = ExperimentConfig(**_section(root, "experiment", sections["experiment"]))
    forecast = ForecastConfig(**_section(root, "forecast", sections["forecast"]))
    controller = ControllerConfig(**_section(root, "controller", sections["controller"]))
    try:
        validate_seed(experiment.seed)
    except ValueError as exc:
        raise ConfigError(f"experiment.{exc}") from exc
    if experiment.device != "cpu":
        raise ConfigError("experiment.device must be cpu")
    if not experiment.output_dir.strip() or "\0" in experiment.output_dir:
        raise ConfigError("experiment.output_dir must be a non-blank path")
    data = DataConfig(**_section(root, "data", sections["data"]))
    if not data.raw_dir.strip() or "\0" in data.raw_dir:
        raise ConfigError("data.raw_dir must be a non-blank path")
    if data.max_attempts > 10:
        raise ConfigError("data.max_attempts must be at most 10")
    preparation = PreparationConfig(**_section(root, "preparation", sections["preparation"]))
    if not preparation.output_dir.strip() or "\0" in preparation.output_dir:
        raise ConfigError("preparation.output_dir must be a non-blank path")
    if preparation.min_coverage_pct > 100:
        raise ConfigError("preparation.min_coverage_pct must be at most 100")
    if not all(0 < value < float("inf") for value in (preparation.min_std_kw, preparation.min_cv)):
        raise ConfigError("preparation variability thresholds must be finite and positive")
    if preparation.min_lag_pairs < 2:
        raise ConfigError("preparation.min_lag_pairs must be at least 2")
    if preparation.selection_strategy not in ("stratified", "rank_quartile"):
        raise ConfigError("preparation.selection_strategy must be stratified or rank_quartile")
    return Config(experiment, forecast, controller, data, preparation)
