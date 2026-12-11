"""Render the actual upgraded USD assets in Blender, without accessing the VM.

Run with Blender, after make_brunson.py, make_ball.py and prepare_visual_upgrade.py:

    Blender --background --factory-startup --python scripts/preview_visual_upgrade.py

The preview uses local studio lights and Blender Cycles. It is an asset review,
not an Isaac Sim screenshot. All model geometry and materials come from the USD
files that the draft machine config references.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.brunson import FB_HAND_OFFSET_M, hand_position


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def material(name, color, roughness=0.5, metallic=0.0):
    value = bpy.data.materials.new(name)
    value.use_nodes = True
    shader = value.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    return value


def light(name, location, energy, size, color, target):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.shape, data.size, data.color = energy, "DISK", size, color
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    point_at(obj, target)


def import_asset(path, name, position):
    before = set(bpy.data.objects)
    bpy.ops.wm.usd_import(
        filepath=str(path), import_cameras=False, import_lights=False,
        import_visible_only=True, import_proxy=False, import_guide=False,
        import_materials=True, import_usd_preview=True, import_textures_mode="IMPORT_PACK",
    )
    objects = set(bpy.data.objects) - before
    parent = bpy.data.objects.new(name + "_placement", None)
    bpy.context.collection.objects.link(parent)
    for obj in objects:
        if obj.parent not in objects:
            obj.parent = parent
    parent.location = position
    return parent, objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "local" / "visual-upgrade" / "machine-config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "local" / "visual-upgrade" / "previews")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--views", default="brunson-full,brunson-face,basketball-detail")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.output.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.35
    scene.world.color = (0.055, 0.065, 0.09)
    bpy.context.preferences.filepaths.save_version = 0

    config = json.loads(args.config.read_text())
    world = next(value for value in config["components"] if value["name"] == "sim-world")
    props = {value["name"]: value for value in world["attributes"]["props"]}
    if "brunson" in props:
        figure = props["brunson"]
        import_asset(Path(figure["usd_path"]), "brunson", figure["position"])
        feet = figure["position"]
        center = (feet[0], feet[1], feet[2] + 1.25)
        arm = (feet[0], feet[1] - 0.29, feet[2] + 1.28)
        ball_position = tuple(a + b for a, b in zip(feet, FB_HAND_OFFSET_M))
    else:
        for name in ("brunson_leg_l", "brunson_leg_r", "brunson_torso", "brunson_arm_l", "brunson_arm_r", "brunson_head"):
            prop = props[name]
            import_asset(Path(prop["usd_path"]), name, prop["position"])
        center = props["brunson_torso"]["position"]
        arm = props["brunson_arm_r"]["position"]
        ball_position = hand_position(arm)
    import_asset(Path(props["ball"]["usd_path"]), "basketball", ball_position)

    # Keep the existing court's geometry and materials in the context shot.
    court_path = ROOT / "assets" / "court.usda"
    if court_path.is_file():
        import_asset(court_path, "court", props["court"]["position"])

    ground = material("Preview ground", (0.014, 0.025, 0.045), 0.7)
    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, -0.005))
    bpy.context.object.name = "Preview_ground"
    bpy.context.object.data.materials.append(ground)

    x, y, _ = center
    light("Key", (x - 3.0, y - 3.0, 5.0), 300, 4.0, (1.0, 0.94, 0.87), (x, y, 1.0))
    light("Fill", (x - 1.0, y + 3.5, 3.0), 140, 3.0, (0.82, 0.88, 1.0), (x, y, 1.1))
    light("Rim", (x + 2.0, y + 1.0, 4.0), 260, 2.5, (0.88, 0.94, 1.0), (x, y, 1.1))
    light("Top", (x, y, 5.5), 150, 3.0, (1.0, 1.0, 1.0), (x, y, 0.0))

    camera_data = bpy.data.cameras.new("Asset review camera")
    camera = bpy.data.objects.new("Asset review camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    camera_data.clip_start, camera_data.clip_end = 0.01, 200
    camera_data.lens = 58

    views = (
        ("brunson-full", (x - 3.7, y - 2.25, 2.12), (x, y, 0.96), (1200, 1500)),
        ("brunson-face", (x - 0.95, y - 0.40, 1.80), (x - 0.015, y, 1.73), (1100, 1100)),
        ("basketball-detail", (x - 0.67, arm[1] - 0.51, ball_position[2] + 0.19), ball_position, (1100, 1100)),
        ("brunson-hair", (x + 0.82, y - 0.62, 1.91), (x + 0.015, y, 1.68), (1100, 1000)),
    )
    requested = set(args.views.split(","))
    render_manifest = {"renderer": "Blender Cycles CPU", "vm_accessed": False, "views": {}}
    for name, position, target, size in views:
        if name not in requested:
            continue
        camera.location = position
        point_at(camera, target)
        camera_data.lens = 58 if name != "brunson-face" else 65
        scene.render.resolution_x, scene.render.resolution_y = size
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(args.output / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        pixel = world_to_camera_view(scene, camera, Vector(ball_position))
        render_manifest["views"][name] = {
            "file": scene.render.filepath,
            "ball_center_px": [pixel.x * size[0], (1 - pixel.y) * size[1]],
            "size": size,
        }
        print(f"Rendered {scene.render.filepath}", flush=True)

    (args.output / "render-manifest.json").write_text(json.dumps(render_manifest, indent=2) + "\n")
    camera.location = views[0][1]
    point_at(camera, views[0][2])
    camera_data.lens = 58
    scene.render.resolution_x, scene.render.resolution_y = views[0][3]
    scene.render.filepath = str(args.output / "brunson-full.png")
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "visual-upgrade.blend"))


if __name__ == "__main__":
    main()
