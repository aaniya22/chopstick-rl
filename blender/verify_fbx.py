"""Re-import generated FBX files in Blender and report their object names.

Used by scripts/verify_assets.py. Pass FBX paths after a `--` separator:

    blender --background --python blender/verify_fbx.py -- path/to/a.fbx path/to/b.fbx
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    """Import each path in a clean scene and emit a JSON name report."""
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    report: dict[str, dict[str, object]] = {}
    for raw in args:
        path = Path(raw)
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        before = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=str(path))
        bpy.context.view_layer.update()
        report[path.name] = {
            obj.name: {
                "dimensions": [round(value, 3) for value in obj.dimensions],
                "position": [round(value, 3) for value in obj.matrix_world.translation],
                "materials": [
                    slot.material.name if slot.material else None for slot in obj.material_slots
                ],
            }
            for obj in bpy.data.objects
            if obj not in before
        }
    print("ASSET_REPORT_BEGIN")
    print(json.dumps(report))
    print("ASSET_REPORT_END")


if __name__ == "__main__":
    import bpy

    main()
