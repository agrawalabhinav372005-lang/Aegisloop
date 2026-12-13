"""Create experiment run directories and write structured run events."""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def create_run_dir(output_dir: Path, command: str) -> Path:
    """Reserve an experiment directory with a UTC timestamp and a UUID."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / f"{command}-{timestamp}-{uuid4().hex}"
    run_dir.mkdir(parents=True)
    return run_dir


class _EventFormatter(logging.Formatter):
    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "run_id": self.run_id,
            "event": record.getMessage(),
            **getattr(record, "details", {}),
        })


@contextmanager
def run_logger(run_dir: Path) -> Iterator[logging.Logger]:
    """Send JSON Lines to stdout and the run's event file without global handlers."""
    logger = logging.Logger("aegisloop.run", level=logging.INFO)
    formatter = _EventFormatter(run_dir.name)
    console = logging.StreamHandler(sys.stdout)
    file = logging.FileHandler(run_dir / "events.jsonl", mode="x", encoding="utf-8")
    handlers = (console, file)
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
