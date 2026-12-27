"""Define the command-line entry point for AegisLoop experiments."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aegisloop.config import ConfigError, load_config

FUTURE_COMMANDS = (
    "backtest",
    "counterfactuals",
    "train-controller",
    "evaluate",
    "report",
)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse and dispatch commands, returning a process exit code."""
    parser = argparse.ArgumentParser(prog="aegisloop", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="check configuration, seeding, and run logging")
    smoke.add_argument("--config", type=Path, help="YAML overrides for the built-in defaults")
    data = commands.add_parser("data", help="acquire, verify, and prepare UCI data")
    operations = data.add_subparsers(dest="operation", required=True)
    acquire = operations.add_parser("acquire", help="download or import the original ZIP")
    acquire.add_argument("--archive", type=Path, help="import an existing UCI ZIP offline")
    verify = operations.add_parser("verify", help="verify the local dataset offline")
    prepare = operations.add_parser("prepare", help="prepare development-only hourly data")
    windows = operations.add_parser("windows", help="generate development windows and expert-fit EDA")
    windows.add_argument("--prepared-dir", type=Path, required=True, help="verified stratified hourly dataset")
    ready = operations.add_parser("model-ready", help="standardize verified development windows and build gate features")
    ready.add_argument("--windows-dir", required=True, type=Path, help="verified forecasting windows directory")
    for operation in (acquire, verify, prepare, windows, ready):
        operation.add_argument("--config", type=Path, help="YAML configuration overrides")
    experts = commands.add_parser("train-experts", help="run forecasting benchmarks, training and calibration")
    modes = experts.add_subparsers(dest="mode", required=True)
    base = modes.add_parser("baselines", help="evaluate persistence and seasonal naive")
    base.add_argument("--model-ready-dir", required=True, type=Path)
    base.add_argument("--config", type=Path)
    calibrate = modes.add_parser("calibrate-baselines", help="fit Gaussian scales on expert calibration")
    calibrate.add_argument("--model-ready-dir", required=True, type=Path)
    calibrate.add_argument("--config", type=Path)
    calibrate.add_argument("--scale-floor-fraction", type=float, default=.001,
                           help="minimum scale as a fraction of the frozen training SD (default 0.001)")
    ridge = modes.add_parser("ridge-smoke", help="fit one client Ridge point expert on expert_fit")
    ridge.add_argument("--model-ready-dir", type=Path, required=True)
    ridge.add_argument("--config", type=Path)
    ridge.add_argument("--client", choices=("MT_313", "MT_306", "MT_161", "MT_131"), default="MT_313")
    ridge.add_argument("--alpha", type=float, default=1.0)
    sweep = modes.add_parser("ridge-training", help="compare Ridge strengths on expert validation")
    sweep.add_argument("--model-ready-dir", required=True, type=Path)
    sweep.add_argument("--baseline-dir", required=True, type=Path)
    sweep.add_argument("--config", type=Path)
    revision = modes.add_parser("ridge-revision", help="diagnose Ridge coefficient training-size effects")
    revision.add_argument("--original-run", required=True, type=Path)
    revision.add_argument("--config", type=Path)
    ridge_cal = modes.add_parser("calibrate-ridge", help="calibrate four accepted Ridge point experts")
    ridge_cal.add_argument("--model-ready-dir", required=True, type=Path)
    ridge_cal.add_argument("--ridge-dir", required=True, type=Path)
    ridge_cal.add_argument("--baseline-dir", required=True, type=Path)
    ridge_cal.add_argument("--config", type=Path)
    mlp = modes.add_parser("mlp-initial", help="train Gaussian MLPs on expert_fit")
    mlp.add_argument("--settings", type=Path, default=Path("configs/mlp_initial.yaml"))
    mlp.add_argument("--config", type=Path)
    mlp.add_argument("--model-ready-dir", type=Path, required=True)
    mlp.add_argument("--ridge-dir", type=Path, required=True)
    gate = commands.add_parser("train-gate", help="fit and select gates using the inner development splits")
    gate.add_argument("--config", type=Path)
    gate.add_argument("--settings", type=Path, default=Path("configs/gate_training.yaml"))
    for name in FUTURE_COMMANDS:
        commands.add_parser(name, help="reserved for a later phase")

    args = parser.parse_args(argv)
    if args.command in FUTURE_COMMANDS:
        parser.error(f"{args.command} is reserved for a later phase and is not implemented")
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))

    try:
        if args.command == "train-gate":
            from aegisloop.gate_training import run_training

            run_training(config, args.settings)
        elif args.command == "train-experts" and args.mode == "mlp-initial":
            from aegisloop.mlp_training import run_training

            run_training(config, args.settings, args.model_ready_dir, args.ridge_dir)
        elif args.command == "train-experts" and args.mode == "calibrate-ridge":
            from aegisloop.ridge_calibration import run_calibration

            run_calibration(config, args.model_ready_dir, args.ridge_dir, args.baseline_dir)
        elif args.command == "train-experts" and args.mode == "ridge-revision":
            from aegisloop.ridge_revision import run_revision

            run_revision(config, args.original_run)
        elif args.command == "train-experts" and args.mode == "ridge-training":
            from aegisloop.ridge_training import run_training

            run_training(config, args.model_ready_dir, args.baseline_dir)
        elif args.command == "train-experts" and args.mode == "ridge-smoke":
            from aegisloop.ridge import run_ridge_smoke

            run_ridge_smoke(config, args.model_ready_dir, args.client, args.alpha)
        elif args.command == "train-experts" and args.mode == "calibrate-baselines":
            from aegisloop.calibration import run_calibration

            run_calibration(config, args.model_ready_dir, args.scale_floor_fraction)
        elif args.command == "train-experts":
            from aegisloop.baselines import run_baselines

            run_baselines(config, args.model_ready_dir)
        elif args.command == "data" and args.operation == "model-ready":
            from aegisloop.model_ready import run_model_ready

            run_model_ready(config, args.windows_dir)
        elif args.command == "data" and args.operation == "windows":
            from aegisloop.windows import run_windows

            run_windows(config, args.prepared_dir)
        elif args.command == "data" and args.operation == "prepare":
            from aegisloop.preprocessing import run_preparation

            run_preparation(config)
        elif args.command == "data":
            from aegisloop.data import run_data

            run_data(config, args.operation, getattr(args, "archive", None))
        else:
            from aegisloop.smoke import run_smoke

            run_smoke(config)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"aegisloop {args.command}: {exc}", file=sys.stderr)
        return 1
    return 0
