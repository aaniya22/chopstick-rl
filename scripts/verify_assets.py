#!/usr/bin/env python3
"""Verify the generated CHOPSTICK assets without needing the Unity Editor.

Files are first compared with blender/assets.lock.json. The FBX files are then
re-imported in Blender headlessly to check parts, scale and material slots.
Textures are opened with Pillow.

Usage:
    python/.venv/Scripts/python.exe scripts/verify_assets.py [--blender PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import assets_lock
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "unity" / "Chopstick" / "Assets" / "Models"
TEXTURES = ROOT / "unity" / "Chopstick" / "Assets" / "Textures"
FBX_FILES = (
    MODELS / "Rocket" / "SuperHeavy.fbx",
    MODELS / "Mechazilla" / "Mechazilla.fbx",
    MODELS / "Environment" / "LaunchSite.fbx",
)
# name: (size, Pillow mode, sRGB flag in the Unity .meta)
EXPECTED_TEXTURES = {
    "steel_albedo.png": ((1024, 1024), "RGB", 1),
    "steel_normal.png": ((1024, 1024), "RGB", 0),
    "steel_roughness.png": ((1024, 1024), "L", 0),
    "engine_metal_albedo.png": ((512, 512), "RGB", 1),
    "concrete_albedo.png": ((1024, 1024), "RGB", 1),
    "concrete_normal.png": ((1024, 1024), "RGB", 0),
    "concrete_roughness.png": ((1024, 1024), "L", 0),
    "sky_equirect.png": ((2048, 1024), "RGB", 1),
}


def find_blender(explicit: str | None) -> Path | None:
    """Locate a Blender executable from CLI, environment, cache or PATH."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("CHOPSTICK_BLENDER")
    if env:
        candidates.append(Path(env))
    temp = Path(os.environ.get("TEMP", "/tmp")) / "chopstick-tools"
    candidates.extend(
        sorted(temp.glob("blender-*/blender.exe"), reverse=True)
        if os.name == "nt"
        else sorted(temp.glob("blender-*/blender"))
    )
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def blender_version(blender: Path) -> str | None:
    """Version reported by `blender --version`."""
    result = subprocess.run(
        [str(blender), "--version"], capture_output=True, text=True, check=True
    )
    match = re.search(r"^Blender (\d+\.\d+\.\d+)", result.stdout, re.MULTILINE)
    return match.group(1) if match else None


def check_fbx(blender: Path) -> dict[str, dict[str, Any]]:
    """Re-import FBX files and return the per-object report."""
    command = [
        str(blender),
        "--background",
        "--python",
        str(ROOT / "blender" / "verify_fbx.py"),
        "--",
        *(str(path) for path in FBX_FILES),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = result.stdout
    start = output.index("ASSET_REPORT_BEGIN") + len("ASSET_REPORT_BEGIN")
    end = output.index("ASSET_REPORT_END")
    return json.loads(output[start:end].strip())


def model_fingerprints(report: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Condense each model's objects, scale and materials into a hash."""
    return {
        filename: {
            "objects": len(objects),
            "sha256": hashlib.sha256(
                json.dumps(objects, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        for filename, objects in report.items()
    }


def assert_names(
    report: dict[str, dict[str, Any]],
    filename: str,
    needles: list[str],
    minimums: dict[str, int],
) -> None:
    """Check that expected objects survived the FBX round trip."""
    names = report.get(filename)
    if names is None:
        raise AssertionError(f"no import report for {filename}")
    for needle in needles:
        if not any(needle in name for name in names):
            raise AssertionError(f"{filename}: missing object containing '{needle}'")
    for needle, count in minimums.items():
        actual = sum(1 for name in names if name.startswith(needle))
        if actual < count:
            raise AssertionError(f"{filename}: expected >= {count} '{needle}*' objects, found {actual}")
    print(f"[verify] {filename}: {len(names)} objects OK")


def check_textures() -> None:
    """Check each texture's resolution, mode and Unity color space."""
    for name, (size, mode, srgb) in EXPECTED_TEXTURES.items():
        path = TEXTURES / name
        with Image.open(path) as image:
            if image.size != size or image.mode != mode:
                raise AssertionError(
                    f"{name}: expected {size} {mode}, got {image.size} {image.mode}"
                )
        meta = path.with_name(f"{name}.meta").read_text(encoding="utf-8")
        if f"sRGBTexture: {srgb}" not in meta:
            raise AssertionError(f"{name}.meta: expected sRGBTexture: {srgb}")
        print(f"[verify] {name}: {size[0]}x{size[1]} {mode} OK")


def main() -> int:
    """Run all asset checks and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", help="path to a Blender executable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write-lock",
        action="store_true",
        help="record the files on disk in the lock, accepting any changes",
    )
    mode.add_argument(
        "--rebuilt",
        action="store_true",
        help="compare rebuilt models by content instead of bytes",
    )
    args = parser.parse_args()

    lock_path = assets_lock.LOCK_PATH
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else {}
    state = assets_lock.current_state()
    if args.write_lock:
        problems = assets_lock.missing(state) + [
            f"not rebuilt after a source change: {name}"
            for name in assets_lock.not_rebuilt(lock, state)
        ]
    else:
        problems = assets_lock.compare(lock, state, rebuilt=args.rebuilt)
    if problems:
        for problem in problems:
            print(f"[verify] {problem}")
        return 1

    blender = find_blender(args.blender)
    if blender is None:
        print("[verify] Blender not found; pass --blender or set CHOPSTICK_BLENDER")
        return 1
    version = blender_version(blender)
    if version != assets_lock.BLENDER_VERSION:
        print(f"[verify] need Blender {assets_lock.BLENDER_VERSION}, found {version}")
        return 1
    print(f"[verify] Blender: {blender}")

    report = check_fbx(blender)
    assert_names(
        report,
        "SuperHeavy.fbx",
        [
            "Rocket_Barrel",
            "Rocket_CatchPin_PosY",
            "Rocket_CatchPin_NegY",
            "Rocket_GridFin_0",
            "Rocket_GridFin_0_Pivot",
        ],
        {"Rocket_Engine_": 33, "Rocket_GridFin_": 4, "Rocket_GridFin_0_Pivot": 1},
    )
    assert_names(
        report,
        "Mechazilla.fbx",
        ["ChopstickArm_PosY_Pivot", "ChopstickArm_NegY_Pivot", "Tower_Crown"],
        {"Chopstick_Arm_": 10},
    )
    assert_names(
        report,
        "LaunchSite.fbx",
        ["Env_Ground", "Env_LaunchPad", "Env_WaterTank"],
        {"Env_TargetMarker_": 24},
    )
    check_textures()

    models = model_fingerprints(report)
    if args.write_lock:
        lock = {
            "blender_version": assets_lock.BLENDER_VERSION,
            "build_options": assets_lock.BUILD_OPTIONS,
            **state,
            "models": models,
        }
        lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[verify] wrote {lock_path}")
    elif models != lock.get("models"):
        for name, fingerprint in models.items():
            if lock.get("models", {}).get(name) != fingerprint:
                print(f"[verify] model contents differ from lock: {name}")
        return 1
    print("[verify] all asset checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())