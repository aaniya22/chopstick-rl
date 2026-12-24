"""Hashes and checks behind blender/assets.lock.json. Does not need Blender."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "blender" / "assets.lock.json"
BLENDER_VERSION = "4.5.10"
BUILD_OPTIONS = {"texture_seed": 42, "fbx_axis_forward": "-Z", "fbx_axis_up": "Y"}

_ASSETS = "unity/Chopstick/Assets"
SOURCES = (
    "blender/common.py",
    "blender/rocket/build_rocket.py",
    "blender/tower/build_tower.py",
    "blender/environment/build_environment.py",
    "blender/textures/generate_textures.py",
)
UNITY_OUTPUTS = (
    f"{_ASSETS}/Models/Rocket/SuperHeavy.fbx",
    f"{_ASSETS}/Models/Mechazilla/Mechazilla.fbx",
    f"{_ASSETS}/Models/Environment/LaunchSite.fbx",
    *(
        f"{_ASSETS}/Textures/{name}.png"
        for name in (
            "steel_albedo",
            "steel_normal",
            "steel_roughness",
            "engine_metal_albedo",
            "concrete_albedo",
            "concrete_normal",
            "concrete_roughness",
            "sky_equirect",
        )
    ),
)
OUTPUTS = (
    "blender/rocket/super_heavy.blend",
    "blender/tower/mechazilla.blend",
    "blender/environment/launch_site.blend",
    *UNITY_OUTPUTS,
)
# Blender writes different bytes for these on every build.
MODEL_SUFFIXES = (".blend", ".fbx")


def file_hash(path: Path) -> str | None:
    """SHA-256 of a file, or None if it is missing."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    if path.suffix == ".py":
        # A Windows checkout may hold CRLF, which must not count as a change.
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def meta_guid(path: Path) -> str | None:
    """GUID from the Unity .meta file beside an asset."""
    meta = path.with_name(f"{path.name}.meta")
    if not meta.is_file():
        return None
    match = re.search(r"^guid: (\w+)", meta.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


def current_state(root: Path = ROOT) -> dict[str, dict[str, str | None]]:
    """Hash every source and output as it is on disk."""
    return {
        "sources": {name: file_hash(root / name) for name in SOURCES},
        "outputs": {name: file_hash(root / name) for name in OUTPUTS},
        "meta_guids": {name: meta_guid(root / name) for name in UNITY_OUTPUTS},
    }


def missing(state: dict[str, Any]) -> list[str]:
    """Files or GUIDs that are not there at all."""
    return [
        f"missing from {section}: {name}"
        for section, entries in state.items()
        for name, value in entries.items()
        if value is None
    ]


def compare(lock: dict[str, Any], state: dict[str, Any], *, rebuilt: bool = False) -> list[str]:
    """Differences between the lock and disk.

    After a rebuild, model bytes are skipped; verify_assets.py compares their
    contents through Blender instead.
    """
    problems = missing(state)
    if lock.get("blender_version") != BLENDER_VERSION:
        problems.append(f"lock was not written for Blender {BLENDER_VERSION}")
    if lock.get("build_options") != BUILD_OPTIONS:
        problems.append("build options differ from lock")
    for section, entries in state.items():
        for name, value in entries.items():
            if rebuilt and section == "outputs" and name.endswith(MODEL_SUFFIXES):
                continue
            if value is not None and lock.get(section, {}).get(name) != value:
                problems.append(f"differs from lock ({section}): {name}")
    return problems


def not_rebuilt(lock: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """Models left untouched although a source changed since the lock."""
    if not lock or lock["sources"] == state["sources"]:
        return []
    return [
        name
        for name, value in state["outputs"].items()
        if name.endswith(".fbx") and lock["outputs"].get(name) == value
    ]