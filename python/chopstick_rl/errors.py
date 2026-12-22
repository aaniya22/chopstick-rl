"""Project exceptions, stable error codes and CLI exit codes.

Codes are part of the CLI contract (see docs/DEVELOPMENT.md): add new ones, but
do not rename or reuse existing ones. Each class also keeps the built-in base it
replaced, so ``except ValueError`` and ``except RuntimeError`` still work.
"""

from __future__ import annotations

from typing import Any

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_CONFIG = 3
EXIT_ENVIRONMENT = 4
EXIT_TRAINING = 5
EXIT_IO = 6


class ChopstickError(Exception):
    """Base class for errors that carry a stable code."""

    code: str
    exit_code: int


class UsageError(ChopstickError, ValueError):
    """A command-line value is out of range."""

    code = "E_USAGE"
    exit_code = EXIT_USAGE


class ConfigError(ChopstickError, ValueError):
    """The resolved run configuration cannot be used."""

    code = "E_CONFIG_INVALID"
    exit_code = EXIT_CONFIG


class CheckpointError(ChopstickError, ValueError):
    """A checkpoint cannot be read or does not match the agent."""

    code = "E_CHECKPOINT_INCOMPATIBLE"
    exit_code = EXIT_CONFIG


class DeviceError(ChopstickError, RuntimeError):
    """The requested torch device is not available."""

    code = "E_DEVICE_UNAVAILABLE"
    exit_code = EXIT_ENVIRONMENT


class BridgeTimeoutError(ChopstickError, RuntimeError):
    """Raised when Unity does not answer a request in time."""

    code = "E_BRIDGE_TIMEOUT"
    exit_code = EXIT_ENVIRONMENT


class BridgeProtocolError(ChopstickError, RuntimeError):
    """Raised when Unity returns a malformed response."""

    code = "E_BRIDGE_PROTOCOL"
    exit_code = EXIT_ENVIRONMENT


class EnvironmentProtocolError(ChopstickError, RuntimeError):
    """Raised when a bridge returns a malformed environment response."""

    code = "E_ENV_PROTOCOL"
    exit_code = EXIT_ENVIRONMENT

    def __init__(self, field: str, expected: str, value: Any = None) -> None:
        self.field = field
        self.expected = expected
        self.value = value
        super().__init__(
            f"invalid response field {field!r}: expected {expected}, "
            f"got {value!r} ({type(value).__name__})"
        )


def classify(exc: BaseException) -> tuple[str, int]:
    """Return the error code and exit code for any exception."""
    if isinstance(exc, ChopstickError):
        return exc.code, exc.exit_code
    if isinstance(exc, OSError):
        return "E_IO", EXIT_IO
    return "E_TRAINING", EXIT_TRAINING