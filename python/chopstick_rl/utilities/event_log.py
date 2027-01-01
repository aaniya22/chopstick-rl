"""TensorBoard scalar logging that never opens an existing file.

``SummaryWriter`` opens its event file by name in ``wb`` mode, and again for each
later write, so it follows a symlink or hard link already at that name. This
writer creates the file exclusively and keeps the one handle until ``close``.
"""

from __future__ import annotations

import os
import secrets
import socket
import time
from pathlib import Path

from tensorboard.compat.proto import event_pb2
from tensorboard.summary.writer.record_writer import RecordWriter
from torch.utils.tensorboard.summary import scalar

from chopstick_rl.utilities.artifacts import UnsafeArtifactPathError


class ScalarLog:
    """Write scalars to a new TensorBoard event file in ``log_dir``."""

    def __init__(self, log_dir: str | Path) -> None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (
            f"events.out.tfevents.{int(time.time()):010d}."
            f"{socket.gethostname()}.{os.getpid()}.{secrets.token_hex(8)}"
        )
        try:
            # "x" is O_CREAT | O_EXCL: it fails on any existing entry, links included.
            self._records = RecordWriter(path.open("xb"))
        except FileExistsError as error:
            raise UnsafeArtifactPathError(f"refusing to write over {path}") from error
        self._write(event_pb2.Event(file_version="brain.Event:2"))

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self._write(event_pb2.Event(summary=scalar(tag, value), step=int(step)))

    def close(self) -> None:
        self._records.close()

    def _write(self, event: event_pb2.Event) -> None:
        event.wall_time = time.time()
        self._records.write(event.SerializeToString())
        self._records.flush()
