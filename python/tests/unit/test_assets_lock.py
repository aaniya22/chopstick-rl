"""Checks behind blender/assets.lock.json. None of these need Blender."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import assets_lock

FBX = "unity/Chopstick/Assets/Models/Rocket/SuperHeavy.fbx"


@pytest.fixture
def lock() -> dict:
    return json.loads(assets_lock.LOCK_PATH.read_text(encoding="utf-8"))


def test_committed_assets_match_lock(lock: dict) -> None:
    assert assets_lock.compare(lock, assets_lock.current_state()) == []


def test_source_change_without_rebuild_fails(lock: dict) -> None:
    state = copy.deepcopy(assets_lock.current_state())
    state["sources"]["blender/common.py"] = "changed"
    assert "differs from lock (sources): blender/common.py" in assets_lock.compare(lock, state)
    assert FBX in assets_lock.not_rebuilt(lock, state)


@pytest.mark.parametrize(
    ("section", "value", "message"),
    [
        ("outputs", "changed", "differs from lock (outputs)"),
        ("outputs", None, "missing from outputs"),
        ("meta_guids", "changed", "differs from lock (meta_guids)"),
    ],
)
def test_bad_output_fails(lock: dict, section: str, value: str | None, message: str) -> None:
    state = copy.deepcopy(assets_lock.current_state())
    state[section][FBX] = value
    assert f"{message}: {FBX}" in assets_lock.compare(lock, state)


def test_rebuild_ignores_model_bytes(lock: dict) -> None:
    state = copy.deepcopy(assets_lock.current_state())
    state["outputs"][FBX] = "changed"
    assert assets_lock.compare(lock, state, rebuilt=True) == []


def test_line_endings_do_not_change_source_hash(tmp_path: Path) -> None:
    unix, windows = tmp_path / "unix.py", tmp_path / "windows.py"
    unix.write_bytes(b"a = 1\n")
    windows.write_bytes(b"a = 1\r\n")
    assert assets_lock.file_hash(unix) == assets_lock.file_hash(windows)