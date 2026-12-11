"""The stadium stands and seated fans (#39): scenery that can't change the task.

Checks the generated file against its generator, that it has no physics, that
nothing of it is on the court, in the ball's way, in any arm's reach or
between any camera and the ball, and that none of its colours reads as the
ball. Geometry helpers come from test_court_scene.py, which already models
the arms, the cameras and the ball's path.
"""

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import test_court_scene as scene
from models.detect import find_ball

ROOT = Path(__file__).resolve().parent.parent
ASSET = ROOT / "assets" / "stadium.usda"
CONFIG = ROOT / "machine-configs" / "isaac.json"

_spec = importlib.util.spec_from_file_location("make_stadium", ROOT / "scripts" / "make_stadium.py")
stadium = importlib.util.module_from_spec(_spec)
sys.modules["make_stadium"] = stadium  # dataclasses needs the module registered
_spec.loader.exec_module(stadium)

BRUNSON_PARTS = ("brunson_leg_l", "brunson_leg_r", "brunson_torso", "brunson_arm_l", "brunson_arm_r", "brunson_head")


def boxes_in_world():
    ox, oy, oz = scene.prop("stadium")["position"]
    return [
        (b, (b.low[0] + ox, b.low[1] + oy, b.low[2] + oz), (b.high[0] + ox, b.high[1] + oy, b.high[2] + oz))
        for b in stadium.boxes()
    ]


def all_arms():
    return [c["name"] for c in scene.config()["components"] if c.get("api") == "rdk:component:arm"]


# --- the asset -------------------------------------------------------------------

def test_the_committed_file_is_what_the_generator_writes():
    assert ASSET.read_text() == stadium.render()


def test_the_generator_is_repeatable():
    assert stadium.render() == stadium.render()


def test_there_are_stands_on_three_sides_with_fans_in_them():
    boxes = stadium.boxes()
    fans = stadium.fans()
    seats = sum(len(seats) for stand in stadium.STANDS for _, seats in stadium.sections(stand.span, stand.section_seats)) * stadium.ROWS
    assert 150 <= fans <= seats
    assert 0.45 <= fans / seats <= 0.75
    assert any(b.part == "arm" for b in boxes)
    # every fan has a head on top of their body
    assert sum(b.part == "head" for b in boxes) == fans
    # the three stands: behind the baseline, and along each sideline
    concrete = [b for b in boxes if b.part == "concrete"]
    assert any(b.high[0] <= stadium.BASELINE_FRONT_X for b in concrete)
    assert any(b.low[1] >= stadium.SIDELINE_FRONT_Y for b in concrete)
    assert any(b.high[1] <= -stadium.SIDELINE_FRONT_Y for b in concrete)


def test_each_row_is_higher_than_the_one_in_front():
    for stand in stadium.STANDS:
        tops = [stadium.ROW_RISE * (row + 1) for row in range(stadium.ROWS)]
        assert tops == sorted(tops)
        front = stand.to_world(0, sum(stand.span) / 2, 0)
        back = stand.to_world(stadium.ROWS * stadium.ROW_DEPTH, sum(stand.span) / 2, 0)
        # rising away from the court
        assert math.dist(front[:2], (2.2, 0)) < math.dist(back[:2], (2.2, 0))


def test_sections_fit_their_stand_and_leave_aisles():
    for stand in stadium.STANDS:
        layout = stadium.sections(stand.span, stand.section_seats)
        assert len(layout) >= 2
        for (start, seats), (next_start, _) in zip(layout, layout[1:]):
            end = start + len(seats) * stadium.SEAT_PITCH
            assert next_start - end == pytest.approx(stadium.AISLE)
        assert layout[0][0] >= stand.span[0] - 1e-9
        assert layout[-1][0] + stand.section_seats * stadium.SEAT_PITCH <= stand.span[1] + 1e-9


def test_every_box_has_size():
    for b in stadium.boxes():
        assert all(b.high[i] > b.low[i] for i in range(3)), b
        assert b.low[2] >= 0, b


def test_the_stadium_has_no_physics():
    text = ASSET.read_text().lower()
    assert "physics" not in text.replace("(no physics)", "")
    assert "physx" not in text


def test_the_file_is_small_enough_to_keep_in_git():
    assert ASSET.stat().st_size < 250_000


def test_one_mesh_per_colour():
    meshes = re.findall(r'def Mesh "(\w+)"', ASSET.read_text())
    assert sorted(meshes) == sorted({b.material for b in stadium.boxes()})


def test_the_file_opens_as_usd():
    pytest.importorskip("pxr", reason="usd-core is not installed")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(ASSET))
    assert stage.GetDefaultPrim().GetPath() == "/stadium"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert meshes
    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    for prim in meshes:
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        assert sum(counts) == len(indices)
        assert max(indices) < len(mesh.GetPointsAttr().Get())
        assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0], prim.GetPath()


# --- colours ---------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(stadium.MATERIALS))
@pytest.mark.parametrize("brightness", [0.4, 0.6, 1.0, 1.5, 2.0])
def test_no_stadium_colour_reads_as_the_ball(name, brightness):
    rgb = [min(255, round(255 * c * brightness)) for c in stadium.MATERIALS[name]]
    assert find_ball(np.full((480, 640, 3), rgb, dtype=np.uint8)) is None


@pytest.mark.parametrize("name", sorted(stadium.MATERIALS))
def test_stadium_colours_keep_a_margin_from_the_detector(name):
    # The court's rule: anything within 40 degrees of the ball's hue must be clearly unsaturated.
    r, g, b = stadium.MATERIALS[name]
    high, low = max(r, g, b), min(r, g, b)
    if high == low:
        return
    saturation = (high - low) / high
    if high == r:
        hue = 60 * (((g - b) / (high - low)) % 6)
    elif high == g:
        hue = 60 * ((b - r) / (high - low) + 2)
    else:
        hue = 60 * ((r - g) / (high - low) + 4)
    distance = min(abs(hue - 38.8), 360 - abs(hue - 38.8))
    assert distance >= 40 or saturation <= 0.3, f"{name}: hue {hue:.0f}, saturation {saturation:.2f}"


def test_a_crowd_frame_has_no_ball_in_it():
    """A frame filled with fans' heads and jerseys, as the far stands look in a wide camera."""
    rng = np.random.default_rng(0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    names = list(stadium.JERSEYS) + list(stadium.SKINS) + ["seat", "concrete"]
    for y in range(0, 480, 16):
        for x in range(0, 640, 16):
            frame[y:y + 16, x:x + 16] = [round(255 * c) for c in stadium.MATERIALS[names[rng.integers(len(names))]]]
    assert find_ball(frame) is None


# --- where it is -----------------------------------------------------------------

def test_the_stadium_is_one_usd_scenery_prop_pinned_to_a_commit():
    p = scene.prop("stadium")
    assert p["type"] == "usd"
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/ryanlin/simjam-module-template/[0-9a-f]{40}/assets/stadium\.usda",
        p["usd_path"],
    )
    assert "mass" not in p
    assert p["world_state"] is False


def test_nothing_is_on_the_court_or_its_apron():
    apron = [(low, high) for name, low, high, _ in scene.court_elements_in_world() if name == "apron"]
    (alow, ahigh), = apron
    for b, low, high in boxes_in_world():
        overlaps = low[0] < ahigh[0] and high[0] > alow[0] and low[1] < ahigh[1] and high[1] > alow[1]
        assert not overlaps, b


def test_nothing_is_near_the_balls_path_or_the_basket():
    for b, low, high in boxes_in_world():
        for point in ((1.5, -0.97, 0.3), (1.5, 0.97, 0.3), (2.2, 0.0, 3.05)):
            assert scene.distance_to_box(point, low, high) > 4.0, b


def test_no_arm_can_reach_the_stadium():
    for arm in all_arms():
        base = scene.arm_base(arm)
        for b, low, high in boxes_in_world():
            assert scene.distance_to_box(base, low, high) > scene.UR5E_REACH_M + 0.2, (arm, b)


def test_the_stadium_clears_every_fixed_prop_and_the_court_structures():
    others = [(name, low, high) for name, low, high in scene.occluders()]
    for b, low, high in boxes_in_world():
        for name, olow, ohigh in others:
            gap = max(max(olow[i] - high[i], low[i] - ohigh[i]) for i in range(3))
            assert gap > 0.5, (b, name)


def test_the_stadium_never_comes_between_a_camera_and_the_ball():
    stadium_boxes = [(f"stadium_{b.part}", low, high) for b, low, high in boxes_in_world()]
    views = [scene.wrist_view("wrist-cam"), scene.fixed_view("scene-cam")]
    views += [scene.wrist_view(name) for name in scene.NEW_WRIST_CAMS]
    for view in views:
        for point in scene.BALL_SAMPLES[::5]:
            for name, low, high in stadium_boxes:
                t0, t1, hit = 0.0, 1.0, True
                for i in range(3):
                    a, d = view.origin[i], point[i] - view.origin[i]
                    if abs(d) < 1e-12:
                        if not low[i] <= a <= high[i]:
                            hit = False
                            break
                        continue
                    u, v = sorted(((low[i] - a) / d, (high[i] - a) / d))
                    t0, t1 = max(t0, u), min(t1, v)
                    if t0 > t1:
                        hit = False
                        break
                assert not hit, (view.origin, point, name)


def test_the_broadcast_camera_sees_the_crowd():
    view = scene.wrist_view("broadcast-cam")
    heads = [b for b, _, _ in boxes_in_world() if b.part == "head"]
    centres = [tuple((b.low[i] + b.high[i]) / 2 for i in range(3)) for b in heads]
    assert sum(view.in_image(c) for c in centres) >= 30


# --- what it leaves alone --------------------------------------------------------

def test_the_brunson_figure_is_unchanged():
    """#39 leaves the figure alone: its parts are still in the config and fixed, and the stadium has nothing of his."""
    props = {p["name"]: p for p in scene.world()["props"]}
    for name in BRUNSON_PARTS:
        assert name in props, name
        assert props[name]["fixed"] is True
    assert "brunson" not in ASSET.read_text().lower()
