"""Logging: human-readable console logs plus a structured JSONL event log per run.

The JSONL file (logs/run-<run_id>.jsonl) is the source of truth for the latency,
cost and reliability metrics: every model call, validation failure and verification
result is one line, so evaluation can aggregate it without re-running anything.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOGGER_NAME = "contract_investigator"


class EventLog:
    """Append-only JSONL writer. One instance per run."""

    def __init__(self, log_dir: Path, run_id: str | None = None):
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"run-{self.run_id}.jsonl"

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": time.time(), "run_id": self.run_id, "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")


class _NullEventLog(EventLog):
    def __init__(self):  # noqa: D401 - no file
        self.run_id = "none"
        self.path = None

    def emit(self, event: str, **fields: Any) -> None:
        return None


NULL_EVENT_LOG: EventLog = _NullEventLog()


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")
