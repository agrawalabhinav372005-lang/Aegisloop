"""Exercise the experiment setup and random number generators on CPU."""

import json
import platform
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from aegisloop.config import Config
from aegisloop.reproducibility import seed_everything
from aegisloop.run_logging import create_run_dir, run_logger


def _random_samples() -> dict[str, float]:
    return {
        "python": random.random(),
        "numpy": np.random.random(),
        "torch": torch.rand((), device="cpu").item(),
    }


def run_smoke(config: Config) -> Path:
    """Verify repeatable CPU samples and save the resolved run configuration."""
    experiment = config.experiment
    run_dir = create_run_dir(Path(experiment.output_dir), "smoke")
    with run_logger(run_dir) as logger:
        logger.info("smoke_started", extra={"details": {"seed": experiment.seed}})
        try:
            seed_everything(experiment.seed, deterministic=experiment.deterministic)
            samples = _random_samples()
            seed_everything(experiment.seed, deterministic=experiment.deterministic)
            if samples != _random_samples():
                raise RuntimeError("reseeded random samples differ")

            metadata = {
                "run_id": run_dir.name,
                "command": "smoke",
                "status": "passed",
                "config": asdict(config),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "versions": {
                    name: version(name)
                    for name in ("aegisloop", "numpy", "PyYAML", "scikit-learn", "torch")
                },
                "samples": samples,
            }
            (run_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("smoke_failed", extra={"details": {"error": str(exc)}})
            raise
        logger.info("smoke_passed", extra={"details": {"run_dir": str(run_dir)}})
    return run_dir
