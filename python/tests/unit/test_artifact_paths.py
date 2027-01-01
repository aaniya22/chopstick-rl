"""Run artifacts must stay inside the chosen directory."""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.evaluation.compare import COMPARISON_FILES, compare_runs
from chopstick_rl.training.train import CHECKPOINT_FILE, RUN_FILES, build_parser, run
from chopstick_rl.training.workers import WorkerSpec, validate_worker_specs
from chopstick_rl.utilities import event_log
from chopstick_rl.utilities.artifacts import (
    UnsafeArtifactPathError,
    atomic_write,
    check_artifact_paths,
)
from chopstick_rl.visualization.plots import plot_summary
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = "do not touch"


def _can_symlink() -> bool:
    """Windows needs Developer Mode or elevation to create symlinks."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            (Path(folder) / "link").symlink_to(folder)
        except OSError:
            return False
    return True


pytestmark = pytest.mark.skipif(not _can_symlink(), reason="cannot create symlinks")


def _train(output: Path, *extra: str) -> None:
    run(
        build_parser().parse_args(
            [
                "--algorithm", "ppo",
                "--config", str(ROOT / "python" / "configs" / "ppo.yaml"),
                "--use-mock",
                "--episodes", "1",
                "--max-steps", "4",
                "--output-dir", str(output),
                *extra,
            ]
        )
    )


def _snapshot(root: Path) -> dict[str, str | None]:
    """Record every entry below ``root`` without following symlinks."""
    entries: dict[str, str | None] = {}
    for directory, folders, files in os.walk(root):
        for name in (*folders, *files):
            path = Path(directory) / name
            regular = path.is_file() and not path.is_symlink()
            entries[str(path.relative_to(root))] = path.read_text() if regular else None
    return entries


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "victim").write_text(ORIGINAL)
    return folder


@pytest.mark.parametrize("name", [*RUN_FILES, CHECKPOINT_FILE])
def test_symlinked_artifact_fails_before_any_write(
    tmp_path: Path, outside: Path, name: str
) -> None:
    output = tmp_path / "run"
    (output / name).parent.mkdir(parents=True)
    (output / name).symlink_to(outside / "victim")
    before = _snapshot(tmp_path)

    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        _train(output)

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("name", ["checkpoints", "tensorboard"])
def test_symlinked_artifact_directory_is_rejected(
    tmp_path: Path, outside: Path, name: str
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    (output / name).symlink_to(outside, target_is_directory=True)
    before = _snapshot(tmp_path)

    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        _train(output)

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize(("name", "as_directory"), [("checkpoints", False), ("summary.json", True)])
def test_wrong_existing_type_is_rejected(tmp_path: Path, name: str, as_directory: bool) -> None:
    output = tmp_path / "run"
    output.mkdir()
    if as_directory:
        (output / name).mkdir()
    else:
        (output / name).write_text(ORIGINAL)
    before = _snapshot(tmp_path)

    with pytest.raises(UnsafeArtifactPathError):
        _train(output)

    assert _snapshot(tmp_path) == before


def test_unusable_roots_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "file").write_text(ORIGINAL)
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    for name in ("file", "file/child", "dangling", "loop"):
        with pytest.raises((UnsafeArtifactPathError, OSError, RuntimeError)):
            _train(tmp_path / name)
    assert not (tmp_path / "nowhere").exists()


@pytest.mark.parametrize("name", ["../escape", "/etc/passwd", "a/../../b", ""])
def test_artifact_names_cannot_leave_the_root(tmp_path: Path, name: str) -> None:
    with pytest.raises(UnsafeArtifactPathError):
        check_artifact_paths(tmp_path, files=[name])


def test_dot_dot_after_a_missing_directory_is_still_checked(
    tmp_path: Path, outside: Path
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    (output / "summary.json").symlink_to(outside / "victim")

    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        _train(tmp_path / "missing" / ".." / "run")

    assert (outside / "victim").read_text() == ORIGINAL


@pytest.mark.parametrize(
    "name", ["", "summary.json", "checkpoints", "checkpoints/latest.pt/tb"]
)
def test_log_dir_cannot_collide_with_an_artifact(tmp_path: Path, name: str) -> None:
    output = tmp_path / "run"
    with pytest.raises(UnsafeArtifactPathError, match="collides"):
        _train(output, "--log-dir", str(output / name))
    assert not output.exists()


def test_external_symlinked_output_and_log_dirs_keep_working(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    link = tmp_path / "link"
    link.symlink_to(storage, target_is_directory=True)
    logs = tmp_path / "elsewhere" / "logs"

    _train(link, "--log-dir", str(logs))
    _train(link, "--log-dir", str(logs), "--resume")

    for name in (*RUN_FILES, CHECKPOINT_FILE):
        assert (storage / name).is_file()
    assert list(logs.iterdir())
    assert not list(storage.rglob("*.tmp"))


def test_eval_may_read_a_symlinked_checkpoint(tmp_path: Path) -> None:
    _train(tmp_path / "train")
    checkpoint = tmp_path / "train" / CHECKPOINT_FILE
    before = checkpoint.read_bytes()
    (tmp_path / "eval" / "checkpoints").mkdir(parents=True)
    (tmp_path / "eval" / CHECKPOINT_FILE).symlink_to(checkpoint)

    _train(tmp_path / "eval", "--eval")

    assert checkpoint.read_bytes() == before


def test_save_does_not_follow_symlinks_or_hard_links(tmp_path: Path, outside: Path) -> None:
    agent = PPOAgent(36, {"hidden_sizes": (8, 8)})
    (tmp_path / "link.pt").symlink_to(outside / "victim")
    with pytest.raises(UnsafeArtifactPathError):
        agent.save(tmp_path / "link.pt")

    os.link(outside / "victim", tmp_path / "hard.pt")
    agent.save(tmp_path / "hard.pt")

    agent.load(tmp_path / "hard.pt")
    assert (outside / "victim").read_text() == ORIGINAL


@pytest.mark.parametrize("name", ["link/model.pt", "link/new/model.pt", "link/../model.pt"])
def test_save_rejects_symlinked_parents(tmp_path: Path, outside: Path, name: str) -> None:
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    before = _snapshot(tmp_path)

    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        PPOAgent(36, {"hidden_sizes": (8, 8)}).save(tmp_path / name)

    assert _snapshot(tmp_path) == before


def test_plots_reject_a_symlinked_parent(tmp_path: Path, outside: Path) -> None:
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    before = _snapshot(tmp_path)
    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        plot_summary(pd.DataFrame(), tmp_path / "link" / "plots")

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_link_at_the_exact_event_file_name_is_refused(
    tmp_path: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
    link: Callable[[Path, Path], None],
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    # Fix every part of the generated name, then plant a link exactly there.
    monkeypatch.setattr(event_log, "time", SimpleNamespace(time=lambda: 1_000_000_000.0))
    monkeypatch.setattr(event_log, "secrets", SimpleNamespace(token_hex=lambda _: "known"))
    name = f"events.out.tfevents.1000000000.{socket.gethostname()}.{os.getpid()}.known"
    link(outside / "victim", logs / name)

    with pytest.raises(UnsafeArtifactPathError, match=name):
        _train(tmp_path / "run", "--log-dir", str(logs))

    assert (outside / "victim").read_text() == ORIGINAL


def test_event_file_is_readable_by_tensorboard(tmp_path: Path) -> None:
    _train(tmp_path / "run")

    (path,) = (tmp_path / "run" / "tensorboard").iterdir()
    events = list(EventFileLoader(str(path)).Load())
    assert events[0].file_version == "brain.Event:2"
    tags = {value.tag for event in events for value in event.summary.value}
    assert {"episode/reward", "episode/loss", "steps/real"} <= tags


def test_failed_write_keeps_the_old_file(tmp_path: Path) -> None:
    target = tmp_path / "summary.json"
    target.write_text(ORIGINAL)
    with pytest.raises(RuntimeError), atomic_write(target) as temporary:
        temporary.write_text("partial")
        raise RuntimeError("interrupted")
    assert target.read_text() == ORIGINAL
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_replaced_file_keeps_its_mode(tmp_path: Path) -> None:
    target = tmp_path / "summary.json"
    target.write_text(ORIGINAL)
    target.chmod(0o640)
    with atomic_write(target) as temporary:
        temporary.write_text("new")
    assert target.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("name", COMPARISON_FILES)
def test_comparison_rejects_symlinked_outputs(tmp_path: Path, outside: Path, name: str) -> None:
    _train(tmp_path / "train")
    output = tmp_path / "comparison"
    output.mkdir()
    (output / name).symlink_to(outside / "victim")
    before = _snapshot(output)

    with pytest.raises(UnsafeArtifactPathError, match="symlink"):
        compare_runs([tmp_path / "train"], output)

    assert _snapshot(output) == before
    assert (outside / "victim").read_text() == ORIGINAL


def test_comparison_writes_every_listed_file(tmp_path: Path) -> None:
    _train(tmp_path / "train")
    compare_runs([tmp_path / "train"], tmp_path / "comparison")
    written = sorted(path.name for path in (tmp_path / "comparison").iterdir())
    assert written == sorted(COMPARISON_FILES)


@pytest.mark.parametrize("alias", ["a/../run", "link"])
def test_workers_cannot_share_a_directory_through_an_alias(tmp_path: Path, alias: str) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "run", target_is_directory=True)
    specs = [
        WorkerSpec(0, "127.0.0.1", 56001, 1, tmp_path / "run"),
        WorkerSpec(1, "127.0.0.1", 56002, 2, tmp_path / alias),
    ]
    with pytest.raises(ValueError, match="duplicate output directory"):
        validate_worker_specs(specs)
