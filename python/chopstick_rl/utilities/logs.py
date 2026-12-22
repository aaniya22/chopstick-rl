"""Logging setup shared by the training and comparison commands."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from chopstick_rl.errors import classify

LOGGER_NAME = "chopstick_rl"
CONTEXT_FIELDS = (
    "algorithm",
    "seed",
    "run_dir",
    "episode",
    "episode_id",
    "step_index",
    "reward",
    "success",
    "error_code",
)


class JsonFormatter(logging.Formatter):
    """Render one record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in CONTEXT_FIELDS:
            if hasattr(record, name):
                payload[name] = getattr(record, name)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    """Plain messages for progress; context is appended to errors."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if record.levelno < logging.ERROR:
            return text
        context = " ".join(
            f"{name}={getattr(record, name)}"
            for name in CONTEXT_FIELDS
            if hasattr(record, name)
        )
        return f"{record.levelname} {context}\n{text}"


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the logging flags shared by the CLIs."""
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        type=str.upper,
        default="INFO",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="log file, appended to (default: run.log in --output-dir)",
    )
    parser.add_argument(
        "--json-logs", action="store_true", help="write log records as JSON lines"
    )


@contextmanager
def cli_logging(args: argparse.Namespace) -> Iterator[logging.Logger]:
    """Send package logs to the console and the log file for one CLI call."""
    logger = logging.getLogger(LOGGER_NAME)
    formatter = JsonFormatter() if args.json_logs else TextFormatter()
    stdout = logging.StreamHandler(sys.stdout)
    stdout.addFilter(lambda record: record.levelno < logging.WARNING)
    stderr = logging.StreamHandler(sys.stderr)
    stderr.setLevel(logging.WARNING)
    handlers: list[logging.Handler] = [stdout, stderr]
    previous = logger.level, logger.propagate
    logger.setLevel(args.log_level)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        path = Path(args.log_file or Path(args.output_dir) / "run.log")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path, encoding="utf-8")
        except OSError as exc:
            # The run can still report its own failure on the console.
            logger.warning("cannot open log file %s: %s", path, exc)
        else:
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            handlers.append(file_handler)
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous[0])
        logger.propagate = previous[1]


def log_failure(logger: logging.Logger, exc: Exception, **context: object) -> int:
    """Log a failed command with its error code and return the exit code."""
    code, exit_code = classify(exc)
    logger.error(
        "%s: %s",
        code,
        exc,
        exc_info=exc,
        extra={**context, **getattr(exc, "log_context", {}), "error_code": code},
    )
    return exit_code