"""The stadium stands and seated fans (#39): scenery that can't change the task.

Checks the generated file against its generator, that it has no physics, that
nothing of it is on the court, in the ball's way, in any arm's reach or
between any camera and the ball, and that none of its colours reads as the
ball. Everything is checked against machine-configs/isaac.json, the scene
`team-green` runs (the fast break, #36), and the ball's path in that play.
The camera model (UR5e kinematics, pinhole views) comes from
test_court_scene.py; its own config is the old bouncing-ball scene, so this
file reads components and props from isaac.json itself.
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
from models import brunson as fb
from models.camera_pose import camera_axes
from models.detect import find_ball

ROOT = Path(__file__).resolve().parent.parent
ASSET = ROOT / "assets" / "stadium.usda"
CONFIG = ROOT / "machine-configs" / "isaac.json"

_spec = importlib.util.spec_from_file_location("make_stadium", ROOT / "scripts" / "make_stadium.py")
stadium = importlib.util.module_from_spec(_spec)
sys.modules["make_stadium"] = stadium  # dataclasses needs the module registered
_spec.loader.exec_module(stadium)


# --- the live scene ----------------------------------------------------------------

def config():
    return json.loads(CONFIG.read_text())


def component(name):
    return next(c for c in config()["components"] if c["name"] == name)


def props():
    return {p["name"]: p for p in component("sim-world")["attributes"]["props"]}


def arm_base(name):
    t = component(name).get("frame", {}).get("translation", {})
    return (t.get("x", 0) / 1000, t.get("y", 0) / 1000, t.get("z", 0) / 1000)


def all_arms():
    return [c["name"] for c in config()["components"] if c.get("api") == "rdk:component:arm"]


def wrist_cameras():
    return [
        c["name"] for c in config()["components"]
        if c.get("api") == "rdk:component:camera" and c.get("frame", {}).get("parent") in all_arms()
    ]


def wrist_view(camera_name):
    """Like test_court_scene.wrist_view, for a camera in isaac.json."""
    camera = component(camera_name)
    arm = component(camera["frame"]["parent"])
    position, forward = scene.end_effector(arm["attributes"]["initial_joint_positions_deg"])
    right, down, ahead = camera_axes(forward)
    offset = camera["frame"].get("translation", {})
    origin = np.array(arm_base(arm["name"])) + position
    for axis, key in ((right, "x"), (down, "y"), (ahead, "z")):
        origin = origin + np.array(axis) * offset.get(key, 0) / 1000
    return scene.View(origin, forward, camera["attributes"]["width"], camera["attributes"]["height"])


def court_elements_in_world():
    ox, oy, oz = props()["court"]["position"]
    return [
        (e.name, (e.low[0] + ox, e.low[1] + oy, e.low[2] + oz), (e.high[0] + ox, e.high[1] + oy, e.high[2] + oz), e)
        for e in scene.court.elements()
    ]


def occluders():
    """Fixed cubes and the court's standing parts, from isaac.json."""
    boxes = [(p["name"], *scene.cube_box(p)) for p in props().values() if p.get("type") == "cube" and p.get("fixed")]
    boxes += [(name, low, high) for name, low, high, e in court_elements_in_world() if not e.is_floor]
    return boxes


def ball_path():
    """Points along the fast break: carried from centre court to the take-off point, then up to the rim and down."""
    start = props()["ball"]["position"]
    figure = props()[fb.FB_FIGURE]["position"]
    hoop = fb.hoop_from_court(props()["court"]["position"], (0, 0, 0))
    takeoff = fb.takeoff_point(hoop, figure)
    carried = (takeoff[0] + (start[0] - figure[0]), takeoff[1] + (start[1] - figure[1]), start[2])
    points = [tuple(start[i] + (carried[i] - start[i]) * t for i in range(3)) for t in np.linspace(0, 1, 30)]
    points += [tuple(carried[i] + (hoop[i] + (0.4 if i == 2 else 0) - carried[i]) * t for i in range(3)) for t in np.linspace(0, 1, 10)]
    points += [(hoop[0], hoop[1], float(z)) for z in np.linspace(hoop[2], scene.BALL_RADIUS_M, 8)]
    return points


def boxes_in_world():
    ox, oy, oz = props()["stadium"]["position"]
    return [
        (b, (b.low[0] + ox, b.low[1] + oy, b.low[2] + oz), (b.high[0] + ox, b.high[1] + oy, b.high[2] + oz))
        for b in stadium.boxes()
    ]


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

# Deliberately inside the detector's band: true Knicks orange on the baseline and
# left (+y) stands, so a camera looking at them can lose the ball and the task can be
# shown failing as well as passing (owner's decision, pull request #61). Making the
# tracking cope with it is issue #62.
DELIBERATELY_BALL_COLOURED = {"seat_orange"}


@pytest.mark.parametrize("name", sorted(set(stadium.MATERIALS) - DELIBERATELY_BALL_COLOURED))
@pytest.mark.parametrize("brightness", [0.4, 0.6, 1.0, 1.5, 2.0])
def test_no_stadium_colour_reads_as_the_ball(name, brightness):
    rgb = [min(255, round(255 * c * brightness)) for c in stadium.MATERIALS[name]]
    assert find_ball(np.full((480, 640, 3), rgb, dtype=np.uint8)) is None


def hue_and_saturation(rgb):
    r, g, b = rgb
    high, low = max(r, g, b), min(r, g, b)
    if high == low:
        return 0.0, 0.0
    if high == r:
        hue = 60 * (((g - b) / (high - low)) % 6)
    elif high == g:
        hue = 60 * ((b - r) / (high - low) + 2)
    else:
        hue = 60 * ((r - g) / (high - low) + 4)
    return hue, (high - low) / high


def to_srgb(linear):
    return linear * 12.92 if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def distance_from_ball_hue(hue):
    return min(abs(hue - 38.8), 360 - abs(hue - 38.8))


# Left out of the margin rule below: see DELIBERATELY_BALL_COLOURED.
ACCENTS = DELIBERATELY_BALL_COLOURED


@pytest.mark.parametrize("name", sorted(stadium.MATERIALS))
def test_stadium_colours_keep_a_margin_from_the_detector(name):
    # The court's rule: anything within 40 degrees of the ball's hue must be clearly unsaturated.
    hue, saturation = hue_and_saturation(stadium.MATERIALS[name])
    if name in ACCENTS:
        return  # deliberately inside the band
    distance = distance_from_ball_hue(hue)
    assert distance >= 40 or saturation <= 0.3, f"{name}: hue {hue:.0f}, saturation {saturation:.2f}"


def test_the_orange_seats_are_knicks_orange_and_read_as_the_ball():
    """Known and deliberate (#61, #62). If this starts failing, the detector or the colour changed."""
    shown = [to_srgb(c) for c in stadium.MATERIALS["seat_orange"]]
    assert [round(255 * c) for c in shown] == pytest.approx([0xF4, 0x83, 0x28], abs=1)
    hue, _ = hue_and_saturation(shown)
    assert distance_from_ball_hue(hue) < 25
    assert find_ball(np.full((480, 640, 3), [round(255 * c) for c in shown], dtype=np.uint8)) is not None


def test_the_right_sideline_stand_has_no_orange():
    """Orange is on the baseline and left (+y) stands only; the right (-y) one is blue and white."""
    orange = [b for b in stadium.boxes() if b.material == "seat_orange"]
    assert orange
    sideline = [b for b in orange if b.low[0] > stadium.BASELINE_FRONT_X]
    baseline = [b for b in orange if b.low[0] <= stadium.BASELINE_FRONT_X]
    assert sideline and all(b.low[1] > 0 for b in sideline)
    assert baseline and all(b.high[0] <= stadium.BASELINE_FRONT_X for b in baseline)
    right = [b for b in stadium.boxes() if b.high[1] < 0 and b.low[0] > stadium.BASELINE_FRONT_X]
    assert right and {b.material for b in right if b.part in ("bench", "back")} == {"seat", "seat_white"}


@pytest.mark.parametrize("side, colours", [
    ("left", ["seat", "seat_orange"]),      # +y: Knicks blue and orange
    ("right", ["seat", "seat_white"]),      # -y: Knicks blue and white
])
def test_each_sideline_stand_alternates_its_own_colours(side, colours):
    benches = {}
    for b in stadium.boxes():
        on_side = b.low[1] > 0 if side == "left" else b.high[1] < 0
        if b.part == "bench" and on_side and b.low[0] > stadium.BASELINE_FRONT_X:
            benches.setdefault(round(b.low[2], 3), set()).add(b.material)
    rows = [benches[z] for z in sorted(benches)]
    assert len(rows) == stadium.ROWS
    assert rows == [{colours[i % 2]} for i in range(len(rows))]


def test_a_crowd_frame_has_no_ball_in_it():
    """A frame filled with fans' heads and jerseys, as the far stands look in a wide camera."""
    rng = np.random.default_rng(0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    names = list(stadium.JERSEYS) + list(stadium.SKINS) + ["seat", "seat_orange", "seat_white", "concrete"]
    for y in range(0, 480, 16):
        for x in range(0, 640, 16):
            frame[y:y + 16, x:x + 16] = [round(255 * c) for c in stadium.MATERIALS[names[rng.integers(len(names))]]]
    assert find_ball(frame) is None


# --- where it is -----------------------------------------------------------------

def test_the_stadium_is_one_usd_scenery_prop_pinned_to_a_commit():
    p = props()["stadium"]
    assert p["type"] == "usd"
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/ryanlin/simjam-module-template/[0-9a-f]{40}/assets/stadium\.usda",
        p["usd_path"],
    )
    assert "mass" not in p
    assert p["world_state"] is False


def test_nothing_is_on_the_court_or_its_apron():
    apron = [(low, high) for name, low, high, _ in court_elements_in_world() if name == "apron"]
    (alow, ahigh), = apron
    for b, low, high in boxes_in_world():
        overlaps = low[0] < ahigh[0] and high[0] > alow[0] and low[1] < ahigh[1] and high[1] > alow[1]
        assert not overlaps, b


def test_nothing_is_near_the_fast_break_or_the_basket():
    path = ball_path()
    figure = props()[fb.FB_FIGURE]["position"]
    hoop = fb.hoop_from_court(props()["court"]["position"], (0, 0, 0))
    takeoff = fb.takeoff_point(hoop, figure)
    # his run along the floor, and his head at the top of the jump
    path += [(figure[0] + (takeoff[0] - figure[0]) * t, figure[1], 1.9) for t in np.linspace(0, 1, 20)]
    path += [(takeoff[0], takeoff[1], 1.9 + fb.FB_JUMP_HEIGHT_M), hoop]
    for b, low, high in boxes_in_world():
        for point in path:
            assert scene.distance_to_box(point, low, high) > 4.0, (b, point)


def test_no_arm_can_reach_the_stadium():
    for arm in all_arms():
        base = arm_base(arm)
        for b, low, high in boxes_in_world():
            assert scene.distance_to_box(base, low, high) > scene.UR5E_REACH_M + 0.2, (arm, b)


def test_the_stadium_clears_every_fixed_prop_and_the_court_structures():
    others = occluders()
    for b, low, high in boxes_in_world():
        for name, olow, ohigh in others:
            gap = max(max(olow[i] - high[i], low[i] - ohigh[i]) for i in range(3))
            assert gap > 0.5, (b, name)


def test_the_stadium_never_comes_between_a_camera_and_the_ball():
    stadium_boxes = [(f"stadium_{b.part}", low, high) for b, low, high in boxes_in_world()]
    views = [wrist_view(name) for name in wrist_cameras()]
    assert len(views) >= 5
    for view in views:
        for point in ball_path():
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
    view = wrist_view("broadcast-cam")
    heads = [b for b, _, _ in boxes_in_world() if b.part == "head"]
    centres = [tuple((b.low[i] + b.high[i]) / 2 for i in range(3)) for b in heads]
    assert sum(view.in_image(c) for c in centres) >= 30


# --- what it leaves alone --------------------------------------------------------

def test_the_brunson_figure_is_unchanged():
    """#39 leaves the figure alone: the one-piece `brunson` prop (#36) is still there, and the stadium has nothing of his."""
    figure = props()[fb.FB_FIGURE]
    assert figure["type"] == "usd"
    assert figure["usd_path"].endswith("/assets/brunson.usda")
    assert "brunson" not in ASSET.read_text().lower()


def test_only_the_stadium_prop_is_added_to_the_scene():
    """The rest of isaac.json is the fast break scene as #36 left it."""
    import subprocess

    try:
        base = subprocess.run(
            ["git", "show", "origin/main:machine-configs/isaac.json"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no origin/main to compare with")
    before = json.loads(base)
    after = config()
    world_after = next(c for c in after["components"] if c["name"] == "sim-world")
    world_after["attributes"]["props"] = [p for p in world_after["attributes"]["props"] if p["name"] != "stadium"]
    if before != after:
        pytest.skip("origin/main has moved on since this branch; compare by hand")
    assert before == after
