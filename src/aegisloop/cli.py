"""Define the command-line entry point for AegisLoop experiments."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aegisloop.config import ConfigError, load_config

FUTURE_COMMANDS = (
    "data",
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
    for name in FUTURE_COMMANDS:
        commands.add_parser(name, help="reserved for a later phase")

    args = parser.parse_args(argv)
    if args.command != "smoke":
        parser.error(f"{args.command} is reserved for a later phase and is not implemented")
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        smoke.error(str(exc))

    try:
        from aegisloop.smoke import run_smoke

        run_smoke(config)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"aegisloop smoke: {exc}", file=sys.stderr)
        return 1
    return 0
