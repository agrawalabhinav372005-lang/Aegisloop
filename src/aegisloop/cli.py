"""Define the command-line entry point for AegisLoop experiments."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aegisloop.config import ConfigError, load_config

FUTURE_COMMANDS = (
    "train-experts",
    "train-gate",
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
    windows.add_argument("--prepared-dir", type=Path, required=True, help="verified stratified Phase 2A directory")
    ready = operations.add_parser("model-ready", help="standardize verified development windows and build gate features")
    ready.add_argument("--windows-dir", required=True, type=Path, help="verified Phase 2B.1 results directory")
    for operation in (acquire, verify, prepare, windows, ready):
        operation.add_argument("--config", type=Path, help="YAML configuration overrides")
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
        if args.command == "data" and args.operation == "model-ready":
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
