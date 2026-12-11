"""Original, lightweight basketball assets and an opt-in Isaac scene config.

The figures are stylized props, not humanoid robots. Player and basketball
motion is scripted by ``basketball_play`` using set_prop_pose; these assets do
not claim to model walking, ball contacts, or dribbling physics. No cloud calls
or asset uploads are performed here. All authored geometry is Apache-2.0.
"""

from __future__ import annotations

import math
from pathlib import Path

from models.basketball_play import DEFENSE, OFFENSE, frame_at


ASSET_FILES = {
    "court": "court.usda",
    "player-a": "player-blue.usda",
    "player-b": "brunson-blue.usda",
    "player-c": "player-blue.usda",
    **{name: "player-red.usda" for name in DEFENSE},
    "basketball": "basketball.usda",
}
HOME_JOINTS_DEG = [-90, -90, 90, -90, -90, 0]
ISAAC_VERSION = "0.0.7-rc6"


def _tuple(values) -> str:
    return "(" + ", ".join(f"{value:.8g}" for value in values) + ")"


def _prim(kind, name, position, color, attributes, scale=None, rotation=None):
    transforms = ['"xformOp:translate"']
    lines = [f'    def {kind} "{name}"', "    {",
             f"        double3 xformOp:translate = {_tuple(position)}"]
    if rotation is not None:
        lines.append(f"        float3 xformOp:rotateXYZ = {_tuple(rotation)}")
        transforms.append('"xformOp:rotateXYZ"')
    if scale is not None:
        lines.append(f"        double3 xformOp:scale = {_tuple(scale)}")
        transforms.append('"xformOp:scale"')
    lines.extend([
        f"        uniform token[] xformOpOrder = [{', '.join(transforms)}]",
        f"        color3f[] primvars:displayColor = [{_tuple(color)}]",
        *[f"        {attribute}" for attribute in attributes],
        "    }",
    ])
    return "\n".join(lines)


def _box(name, position, size, color):
    return _prim("Cube", name, position, color, ["double size = 1"], scale=size)


def _sphere(name, position, radius, color):
    return _prim("Sphere", name, position, color, [f"double radius = {radius}"])


def _capsule(name, position, radius, height, color):
    return _prim("Capsule", name, position, color,
                 [f"double radius = {radius}", f"double height = {height}",
                  'uniform token axis = "Z"'])


def _ring(name, position, radius, tube, color, rotation=None):
    """A small triangle-free torus mesh, avoiding renderer-specific schemas."""
    around, section = 40, 6
    vertices = []
    faces = []
    for i in range(around):
        angle = 2 * math.pi * i / around
        for j in range(section):
            cross = 2 * math.pi * j / section
            radial = radius + tube * math.cos(cross)
            vertices.append((radial * math.cos(angle), radial * math.sin(angle),
                             tube * math.sin(cross)))
            faces.extend((i * section + j, ((i + 1) % around) * section + j,
                          ((i + 1) % around) * section + (j + 1) % section,
                          i * section + (j + 1) % section))
    return _prim("Mesh", name, position, color, [
        'uniform token subdivisionScheme = "none"',
        "point3f[] points = [" + ", ".join(_tuple(p) for p in vertices) + "]",
        "int[] faceVertexCounts = [" + ", ".join(["4"] * around * section) + "]",
        "int[] faceVertexIndices = [" + ", ".join(map(str, faces)) + "]",
    ], rotation=rotation)


def _asset(parts) -> str:
    return ('#usda 1.0\n(\n    defaultPrim = "Asset"\n'
            '    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
            '# Procedurally authored for the basketball demo; Apache-2.0.\n'
            'def Xform "Asset"\n{\n' + "\n".join(parts) + "\n}\n")


def _court() -> str:
    wood = (0.55, 0.31, 0.13)
    white = (0.92, 0.93, 0.88)
    parts = [_box("Floor", (2.5, 0, -0.04), (4, 4, 0.08), wood)]
    for name, position, size in [
        ("Baseline", (4.4, 0, 0.006), (0.025, 3.8, 0.008)),
        ("Halfway", (0.6, 0, 0.006), (0.025, 3.8, 0.008)),
        ("SidelineLeft", (2.5, -1.9, 0.006), (3.8, 0.025, 0.008)),
        ("SidelineRight", (2.5, 1.9, 0.006), (3.8, 0.025, 0.008)),
        ("LaneLeft", (3.55, -0.65, 0.006), (1.7, 0.025, 0.008)),
        ("LaneRight", (3.55, 0.65, 0.006), (1.7, 0.025, 0.008)),
        ("FreeThrowLine", (2.7, 0, 0.006), (0.025, 1.3, 0.008)),
    ]:
        parts.append(_box(name, position, size, white))
    parts.extend([
        _ring("FreeThrowCircle", (2.7, 0, 0.015), 0.65, 0.012, white),
        _box("HoopPost", (4.45, 0, 1.24), (0.10, 0.10, 2.48), (0.1, 0.12, 0.14)),
        _box("Backboard", (4.2, 0, 2.40), (0.05, 1.05, 0.65), white),
        _box("BackboardTargetTop", (4.165, 0, 2.51), (0.015, 0.45, 0.025), (0.1, 0.1, 0.1)),
        _box("BackboardTargetLeft", (4.165, -0.225, 2.38), (0.015, 0.025, 0.28), (0.1, 0.1, 0.1)),
        _box("BackboardTargetRight", (4.165, 0.225, 2.38), (0.015, 0.025, 0.28), (0.1, 0.1, 0.1)),
        _ring("Rim", (3.94, 0, 2.22), 0.23, 0.018, (1, 0.22, 0.02)),
    ])
    return _asset(parts)


def _player(jersey, number=1) -> str:
    skin = (0.48, 0.28, 0.17)
    dark = (0.04, 0.045, 0.06)
    white = (0.94, 0.94, 0.92)
    parts = [
        _box("Jersey", (0, 0, 1.12), (0.24, 0.43, 0.51), jersey),
        _box("Shorts", (0, 0, 0.80), (0.25, 0.44, 0.23), jersey),
        _sphere("Head", (0, 0, 1.56), 0.145, skin),
        _capsule("Neck", (0, 0, 1.38), 0.065, 0.08, skin),
        _sphere("LeftEye", (0.136, -0.055, 1.59), 0.018, dark),
        _sphere("RightEye", (0.136, 0.055, 1.59), 0.018, dark),
        _box("JerseyNumber", (0.126, 0, 1.13), (0.008, 0.035, 0.18), white),
    ]
    if number == 11:
        parts.append(_box("JerseyNumberSecondOne", (0.126, 0.08, 1.13),
                          (0.008, 0.035, 0.18), white))
    for side, y in [("Left", -0.15), ("Right", 0.15)]:
        parts.extend([
            _capsule(side + "Leg", (0, y, 0.43), 0.07, 0.43, skin),
            _box(side + "Sock", (0, y, 0.17), (0.14, 0.14, 0.16), white),
            _box(side + "Shoe", (0.055, y, 0.055), (0.28, 0.17, 0.11), dark),
        ])
    for side, y in [("Left", -0.30), ("Right", 0.30)]:
        parts.extend([
            _sphere(side + "Shoulder", (0, y, 1.29), 0.085, jersey),
            _capsule(side + "Arm", (0.02, y, 1.06), 0.06, 0.31, skin),
            _sphere(side + "Hand", (0.02, y, 0.86), 0.07, skin),
        ])
    return _asset(parts)


def _basketball() -> str:
    black = (0.025, 0.02, 0.015)
    return _asset([
        _sphere("Ball", (0, 0, 0), 0.12, (0.95, 0.28, 0.015)),
        _ring("SeamEquator", (0, 0, 0), 0.12, 0.002, black),
        _ring("SeamVertical", (0, 0, 0), 0.12, 0.002, black, (90, 0, 0)),
        _ring("SeamCross", (0, 0, 0), 0.12, 0.002, black, (0, 90, 0)),
    ])


def write_assets(output_dir: Path) -> dict[str, Path]:
    """Write self-contained USDA files locally; never upload anything."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contents = {"court": _court(), "basketball": _basketball(),
                **{name: _player((0.025, 0.16, 0.62), 11 if name == "player-b" else 1) for name in OFFENSE},
                **{name: _player((0.68, 0.035, 0.055)) for name in DEFENSE}}
    paths = {}
    for key, filename in ASSET_FILES.items():
        path = output_dir / filename
        path.write_text(contents[key], encoding="utf-8")
        paths[key] = path
    return paths


def build_config(asset_base: str) -> dict:
    """Return an explicit local draft, using assets reachable by the simulator.

    ``asset_base`` may be an absolute simulator-local directory or hosted URI.
    A laptop's absolute paths will not resolve on a cloud machine. This is a
    scene-only draft, not a working task service: control and scoring still
    require integration before deployment. Nothing is published or deployed.
    """
    if not asset_base or not (asset_base.startswith("/") or "://" in asset_base):
        raise ValueError("asset_base must be an absolute directory or hosted URI")
    base = asset_base.rstrip("/")
    initial = frame_at(0).poses
    props = [{"name": "court", "type": "usd", "usd_path": f"{base}/{ASSET_FILES['court']}",
              "position": [0, 0, 0], "fixed": True, "world_state": False}]
    for name, pose in initial.items():
        props.append({"name": name, "type": "usd", "usd_path": f"{base}/{ASSET_FILES[name]}",
                      "position": list(pose.position),
                      "orientation_wxyz": list(pose.orientation_wxyz), "world_state": False})
    components = [
        {"name": "sim-world", "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:world",
         "attributes": {"headless": True, "livestream": False, "dome_light": True,
                        "real_time": True, "props": props}},
        {"name": "camera-arm", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
         "attributes": {"world": "sim-world", "asset": "ur5e",
                        "initial_joint_positions_deg": HOME_JOINTS_DEG.copy(),
                        "max_joint_deg_s": 20, "max_joint_deg_s2": 40},
         "frame": {"parent": "world", "translation": {"x": 0, "y": 0, "z": 0}}},
        {"name": "wrist-cam", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
         "attributes": {"world": "sim-world", "parent_prim": "/World/camera_arm/wrist_3_link",
                        "width": 640, "height": 480},
         "frame": {"parent": "camera-arm", "translation": {"x": 0, "y": 150, "z": 30}}},
        {"name": "scene-cam", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
         "attributes": {"world": "sim-world", "target": [2.2, 0, 0.8], "width": 1280, "height": 720},
         "frame": {"parent": "world", "translation": {"x": 6500, "y": -6500, "z": 5500}}},
    ]
    modules = [{"type": "registry", "name": "isaac-sim", "module_id": "viam-labs:isaac-sim",
                "version": ISAAC_VERSION, "first_run_timeout": "2h0m0s"}]
    return {"modules": modules, "components": components, "services": []}
