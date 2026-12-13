from pathlib import Path

import pytest

from aegisloop.config import Config, ConfigError, load_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_base_yaml_matches_builtin_defaults() -> None:
    assert load_config(CONFIGS / "base.yaml") == load_config() == Config()


def test_smoke_config_overrides_subset_of_defaults() -> None:
    config = load_config(CONFIGS / "smoke.yaml")
    assert config.experiment.seed == 7
    assert config.experiment.output_dir == "runs/smoke"
    assert config.experiment.device == "cpu"
    assert config.experiment.deterministic is True
    assert config.forecast == Config().forecast
    assert config.controller == Config().controller


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_seed_boundaries(tmp_path: Path, seed: int) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(f"experiment: {{seed: {seed}}}", encoding="utf-8")
    assert load_config(path).experiment.seed == seed


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "must be a YAML mapping"),
        ("[seed, 7]", "must be a YAML mapping"),
        ("other: {}", "unknown settings in configuration"),
        ("experiment: null", "experiment must be a mapping"),
        ("experiment: {sead: 7}", "unknown settings in experiment"),
        ("experiment: {seed: true}", "experiment.seed must have type int"),
        ('experiment: {deterministic: "true"}', "deterministic must have type bool"),
        ("experiment: {seed: -1}", "seed must be an integer"),
        ("experiment: {seed: 4294967296}", "seed must be an integer"),
        ("experiment: {seed: 7, seed: 8}", "duplicate configuration key"),
        ("experiment: {device: cuda}", "device must be cpu"),
        ('experiment: {output_dir: " "}', "output_dir must be a non-blank path"),
        ("forecast: {horizon_hours: 0}", "horizon_hours must be positive"),
        ("controller: {history_window: -1}", "history_window must be positive"),
        ("experiment: [", "could not read configuration"),
        ("1: 2", "configuration keys must be strings"),
    ],
)
def test_invalid_config(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not read configuration"):
        load_config(tmp_path / "missing.yaml")
