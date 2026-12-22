"""Structured logging configuration for Harness."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StructuredFormatter(logging.Formatter):
    """Format log records as structured JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "session_id": getattr(record, "session_id", None),
            "request_id": getattr(record, "request_id", None),
            "node_name": getattr(record, "node_name", None),
            "status": getattr(record, "status", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "error_type": getattr(record, "error_type", None),
        }
        for key in (
            "execution_id",
            "task_id",
            "agent_id",
            "process_id",
            "traceback_reference",
            "tool",
        ):
            payload[key] = getattr(record, key, None)
        # Remove None values for cleaner logs
        clean_payload = {k: v for k, v in payload.items() if v is not None}
        return json.dumps(clean_payload, ensure_ascii=False)


def setup_logging(
    log_dir: Path | str = "logs", log_level: str = "INFO"
) -> logging.Logger:
    """Configure file-based structured logging for Harness."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    log_file = log_path / "harness.log"

    logger = logging.getLogger("harness")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    # Avoid duplicate handlers if called multiple times
    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(StructuredFormatter())
        logger.addHandler(file_handler)

    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    session_id: str | None = None,
    request_id: str | None = None,
    node_name: str | None = None,
    status: str | None = None,
    duration_ms: float | None = None,
    error_type: str | None = None,
    execution_id: str | None = None,
    task_id: str | None = None,
    agent_id: str | None = None,
    process_id: str | None = None,
    traceback_reference: str | None = None,
    tool: dict | None = None,
) -> None:
    """Log a structured event with Harness context fields."""
    extra = {
        "session_id": session_id,
        "request_id": request_id,
        "node_name": node_name,
        "status": status,
        "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
        "error_type": error_type,
        "execution_id": execution_id,
        "task_id": task_id,
        "agent_id": agent_id,
        "process_id": process_id,
        "traceback_reference": traceback_reference,
        "tool": tool,
    }
    logger.log(level, message, extra=extra)
