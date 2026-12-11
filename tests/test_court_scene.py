"""Checks on the basketball court and the camera arms around it (issue #24).

The court is scenery and the extra arms only watch, so none of it may change
the judged task. These tests cover what can be checked without the simulator:

- the court has regulation dimensions and matches its generator;
- it has no physics, stays clear of the ball and the arms, and has no colour
  the ball detector would take for the ball;
- the judged arm, its camera, the walls and the figure are unchanged, and the
  ball differs only in being regulation size;
- every arm stands off the playing area, the added ones on a stand or tower;
- each added wrist camera can see the ball's path at its home pose, with the
  walls, the figure, the basket and the stands taken into account.

Wrist camera positions come from the UR5e's forward kinematics. The check at
the top of that section ties the kinematics to what was measured on the
machine for `pick-arm`.
"""

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from models.camera_pose import camera_axes, world_to_camera
from models.detect import find_ball
from models.scoring import project_to_pixel

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "machine-configs" / "isaac-bounce.json"  # the bouncing-ball scene, kept but no longer on the machine (#36)
ASSET = ROOT / "assets" / "court.usda"

_spec = importlib.util.spec_from_file_location("make_court", ROOT / "scripts" / "make_court.py")
court = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["make_court"] = court  # dataclasses needs the module registered
_spec.loader.exec_module(court)

FT = 0.3048

# The ball's path: x stays at 1.5 m, y sweeps between the walls (their inside
# faces are at +-1.09 m), z bounces from the floor to its start height.
BALL_RADIUS_M = 0.119   # a regulation basketball, 29.5 in around
BALL_X_M = 1.5
BALL_Y_M = (-0.97, 0.97)
BALL_Z_M = (BALL_RADIUS_M, 0.60)
BALL_SAMPLES = [
    (BALL_X_M, float(y), float(z))
    for y in np.linspace(*BALL_Y_M, 42)
    for z in np.linspace(*BALL_Z_M, 7)
]

UR5E_REACH_M = 0.85
CAMERA_FOV_DEG = 70.0  # the Isaac module's default horizontal field of view

# camera -> the arm whose wrist it is on
NEW_WRIST_CAMS = {
    "baseline-cam-left": "baseline-arm-left",
    "baseline-cam-right": "baseline-arm-right",
    "sky-cam": "sky-arm",
    "broadcast-cam": "broadcast-arm",
}
NEW_ARMS = tuple(NEW_WRIST_CAMS.values())
# arm -> the cube prop it stands on
STANDS = {
    "baseline-arm-left": "stand_left",
    "baseline-arm-right": "stand_right",
    "sky-arm": "sky_tower",
    "broadcast-arm": "broadcast_tower",
}


def config():
    return json.loads(CONFIG.read_text())


def component(name):
    return next(c for c in config()["components"] if c["name"] == name)


def world():
    return component("sim-world")["attributes"]


def prop(name):
    return next(p for p in world()["props"] if p["name"] == name)


def court_position():
    return tuple(prop("court")["position"])


def court_elements_in_world():
    """(name, low, high) of each court element, in world coordinates."""
    ox, oy, oz = court_position()
    return [
        (e.name, (e.low[0] + ox, e.low[1] + oy, e.low[2] + oz), (e.high[0] + ox, e.high[1] + oy, e.high[2] + oz), e)
        for e in court.elements()
    ]


# --- the court asset ---------------------------------------------------------

def test_the_committed_file_is_what_the_generator_writes():
    assert ASSET.read_text() == court.render(), "run: python scripts/make_court.py"


def test_the_playing_area_is_94_by_50_feet():
    planks = [e for e in court.elements() if e.name.startswith("plank_")]
    assert min(e.low[0] for e in planks) == pytest.approx(-47 * FT)
    assert max(e.high[0] for e in planks) == pytest.approx(47 * FT)
    assert min(e.low[1] for e in planks) == pytest.approx(-25 * FT)
    assert max(e.high[1] for e in planks) == pytest.approx(25 * FT)


def test_boundary_lines_lie_outside_the_playing_area():
    named = {e.name: e for e in court.elements()}
    assert named["baseline_a"].low[0] == pytest.approx(47 * FT)
    assert named["baseline_b"].high[0] == pytest.approx(-47 * FT)
    assert named["sideline_left"].low[1] == pytest.approx(25 * FT)
    assert named["sideline_right"].high[1] == pytest.approx(-25 * FT)


@pytest.mark.parametrize("end, sign", [("a", 1), ("b", -1)])
def test_each_basket_is_regulation(end, sign):
    named = {e.name: e for e in court.elements()}
    baseline = sign * 47 * FT

    rim = named[f"rim_{end}"]
    centre = [(rim.low[i] + rim.high[i]) / 2 for i in range(3)]
    assert rim.high[2] == pytest.approx(10 * FT)                      # top of the rim
    assert abs(baseline - centre[0]) == pytest.approx(5.25 * FT)      # 5 ft 3 in from the baseline
    assert centre[1] == pytest.approx(0)
    inner = (rim.high[1] - rim.low[1]) / 2 - 2 * court.RIM_TUBE_RADIUS
    assert inner == pytest.approx(9 * 0.0254)                         # 18 in across

    board = named[f"backboard_{end}"]
    face = board.low[0] if sign > 0 else board.high[0]
    assert abs(baseline - face) == pytest.approx(4 * FT)
    assert board.high[1] - board.low[1] == pytest.approx(6 * FT)
    assert board.high[2] - board.low[2] == pytest.approx(3.5 * FT)
    assert board.low[2] == pytest.approx(9.5 * FT)

    key = named[f"key_{end}"]
    assert key.high[1] - key.low[1] == pytest.approx(16 * FT)
    assert key.high[0] - key.low[0] == pytest.approx(19 * FT)


def test_the_three_point_line_is_22_feet_in_the_corners_and_23_9_at_the_top():
    named = {e.name: e for e in court.elements()}
    hoop_x = 47 * FT - 5.25 * FT
    arc = named["three_point_arc_a"]
    assert hoop_x - arc.low[0] == pytest.approx(23.75 * FT)
    assert named["three_point_corner_left_a"].high[1] == pytest.approx(22 * FT)
    assert named["three_point_corner_right_a"].low[1] == pytest.approx(-22 * FT)
    # the arc ends where the corner lines begin
    assert arc.high[1] == pytest.approx(22 * FT, abs=1e-6)
    outer_end = arc.points[1]   # outer edge of the arc at its first angle
    assert outer_end[0] == pytest.approx(named["three_point_corner_left_a"].low[0], abs=1e-6)
    assert outer_end[1] == pytest.approx(22 * FT, abs=1e-6)


def test_the_two_ends_mirror_each_other():
    named = {e.name: e for e in court.elements()}
    ends = [n[:-2] for n in named if n.endswith("_a")]
    assert ends and all(f"{n}_b" in named for n in ends)
    for n in ends:
        a, b = named[f"{n}_a"], named[f"{n}_b"]
        assert a.low[0] == pytest.approx(-b.high[0])
        assert a.low[1] == pytest.approx(-b.high[1])
        assert (a.low[2], a.high[2]) == pytest.approx((b.low[2], b.high[2]))


def test_names_are_unique_and_valid_usd_identifiers():
    names = [e.name for e in court.elements()]
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in names)


def test_sponsor_logo_is_centred_and_clear_of_the_court_markings():
    logo = next(e for e in court.elements() if e.name == "viam_centre_logo")
    assert logo.is_floor
    assert logo.low[0] == pytest.approx(-4)
    assert logo.high[0] == pytest.approx(4)
    assert logo.low[1] == pytest.approx(-logo.high[1])
    assert (logo.high[1] - logo.low[1]) / 8 == pytest.approx(57.16 / 294.07)
    assert court.Z_LINE < logo.low[2] == logo.high[2] <= 0.01


def test_sponsor_panels_cover_four_sides_and_stay_off_court():
    named = {e.name: e for e in court.elements()}
    panels = [e for e in named.values() if re.fullmatch(r"viam_panel_\d+", e.name)]
    assert len(panels) == 10
    counts = [0, 0, 0, 0]
    for i, panel in enumerate(panels, 1):
        centre = (np.array(panel.low) + np.array(panel.high)) / 2
        side_axis = 1 if abs(centre[1]) > court.HALF_WIDTH else 0
        tangent = 1 - side_axis
        boundary = court.HALF_WIDTH if side_axis == 1 else court.HALF_LENGTH
        assert min(abs(panel.low[side_axis]), abs(panel.high[side_axis])) > boundary + court.LINE_WIDTH
        counts[2 * side_axis + int(centre[side_axis] > 0)] += 1
        for prefix in ("viam_panel_logo_", "viam_panel_rear_logo_"):
            logo = named[f"{prefix}{i}"]
            assert logo.low[side_axis] == logo.high[side_axis]
            assert abs(logo.low[side_axis] - centre[side_axis]) > court.SPONSOR_PANEL_DEPTH / 2
            for axis in (tangent, 2):
                assert panel.low[axis] < logo.low[axis] < logo.high[axis] < panel.high[axis]
    assert counts == [2, 2, 3, 3]


def test_sponsor_triangles_have_nonzero_area_and_face_the_viewer():
    for element in court.elements():
        if "logo" not in element.name:
            continue
        for face in element.faces:
            a, b, c = (np.array(element.points[i]) for i in face)
            normal = np.cross(b - a, c - a)
            assert np.linalg.norm(normal) > 1e-8
            if element.is_floor:
                assert normal[2] > 0
            else:
                centre = (np.array(element.low) + np.array(element.high)) / 2
                inward = np.dot(normal[:2], -centre[:2])
                assert inward < 0 if "rear_logo" in element.name else inward > 0


def test_every_face_refers_to_points_that_exist():
    for e in court.elements():
        assert e.material in court.MATERIALS
        assert all(0 <= i < len(e.points) for face in e.faces for i in face), e.name
        assert all(len(face) >= 3 for face in e.faces), e.name


def test_the_court_has_no_physics():
    # No collider and no rigid body: the simulator treats it as scenery, so
    # the ball still lands on the ground plane and its path can't change.
    text = ASSET.read_text().lower()
    assert "physics" not in text.replace("(no physics)", "")
    assert "physx" not in text


def test_the_file_is_small_enough_to_keep_in_git():
    assert ASSET.stat().st_size < 250_000


def test_the_file_opens_as_usd():
    pxr = pytest.importorskip("pxr", reason="usd-core is not installed")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(ASSET))
    assert stage.GetDefaultPrim().GetPath() == "/court"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == len(court.elements())
    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    for prim in meshes:
        mesh = UsdGeom.Mesh(prim)
        assert sum(mesh.GetFaceVertexCountsAttr().Get()) == len(mesh.GetFaceVertexIndicesAttr().Get())
        assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0], prim.GetPath()
    assert pxr is not None


# --- colours -----------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(court.MATERIALS))
@pytest.mark.parametrize("brightness", [0.4, 0.6, 1.0, 1.5, 2.0])
def test_no_court_colour_reads_as_the_ball(name, brightness):
    # A whole frame of the colour, darker and brighter than authored, because
    # the renderer's lighting changes how bright a surface comes out.
    rgb = [min(255, round(255 * c * brightness)) for c in court.MATERIALS[name][0]]
    frame = np.full((480, 640, 3), rgb, dtype=np.uint8)
    assert find_ball(frame) is None


@pytest.mark.parametrize("name", sorted(court.MATERIALS))
def test_court_colours_keep_a_margin_from_the_detector(name):
    # Stricter than the detector's own rule (25 degrees of hue, saturation
    # 0.4), to leave room for what rendering does to a colour: anything with
    # a hue within 40 degrees of the ball's must be clearly unsaturated.
    r, g, b = court.MATERIALS[name][0]
    high, low = max(r, g, b), min(r, g, b)
    saturation = 0 if high == 0 else (high - low) / high
    if high == low:
        return
    if high == r:
        hue = 60 * (((g - b) / (high - low)) % 6)
    elif high == g:
        hue = 60 * ((b - r) / (high - low) + 2)
    else:
        hue = 60 * ((r - g) / (high - low) + 4)
    ball_hue = 38.8  # DEFAULT_BALL_COLOR (255, 165, 0)
    distance = min(abs(hue - ball_hue), 360 - abs(hue - ball_hue))
    assert distance >= 40 or saturation <= 0.3, f"{name}: hue {hue:.0f}, saturation {saturation:.2f}"


def test_the_floor_is_matte():
    # A glossy floor would mirror the orange ball, and the detector averages
    # every orange pixel into one centre.
    for name in ("wood_a", "wood_b", "wood_c", "paint", "line"):
        assert court.MATERIALS[name][1] >= 0.8


# --- the scene that was already there ------------------------------------------

def test_everything_that_was_in_the_scene_is_still_there():
    components = {c["name"] for c in config()["components"]}
    assert {"sim-world", "pick-arm", "wrist-cam", "scene-cam"} <= components
    props = {p["name"] for p in world()["props"]}
    assert {"ball", "wall_left", "wall_right"} <= props
    assert len([p for p in props if p.startswith("brunson_")]) == 6
    services = {s["name"]: s for s in config()["services"]}
    assert services["simjam-test"]["attributes"] == {"world": "sim-world", "arm": "pick-arm", "camera": "wrist-cam"}
    assert "world-state" in services


def test_the_judged_arm_walls_and_cameras_are_unchanged():
    assert component("pick-arm")["frame"] == {"parent": "world"}
    assert component("pick-arm")["attributes"] == {
        "max_joint_deg_s": 120,
        "world": "sim-world",
        "initial_joint_positions_deg": [180, -90, 90, -173, -90, 0],
        "max_joint_deg_s2": 480,
        "asset": "ur5e",
    }
    assert component("wrist-cam")["frame"] == {"parent": "pick-arm", "translation": {"y": 150, "x": 0, "z": 30}}
    assert component("wrist-cam")["attributes"] == {
        "parent_prim": "/World/pick_arm/wrist_3_link",
        "height": 480,
        "width": 640,
        "world": "sim-world",
        "depth": True,
    }
    assert component("scene-cam")["frame"]["translation"] == {"y": -1200, "x": -2200, "z": 1900}
    assert component("scene-cam")["attributes"]["target"] == [1.3, 0, 0.4]
    assert prop("wall_left")["position"] == [1.5, 1.1, 0.5]
    assert prop("wall_right")["position"] == [1.5, -1.1, 0.5]
    assert world()["real_time"] is True


def test_the_ball_starts_where_it_did_and_is_regulation_size():
    ball = prop("ball")
    assert ball["position"] == [1.5, -0.9, 0.6]
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/ryanlin/simjam-module-template/[0-9a-f]{40}/assets/ball\.usda",
        ball["usd_path"],
    )
    text = (ROOT / "assets" / "ball.usda").read_text()
    assert f"double radius = {BALL_RADIUS_M}" in text
    assert "float physics:mass = 0.62" in text
    # what makes it bounce and sweep is untouched
    assert "vector3f physics:velocity = (0, 0.6, 0)" in text
    assert "float physics:restitution = 1.0" in text
    # 29.5 in around
    assert 2 * math.pi * BALL_RADIUS_M == pytest.approx(29.5 * 0.0254, abs=0.002)
    # it starts clear of the wall and the floor
    wall = prop("wall_right")
    inside_face = wall["position"][1] + wall["size"] * wall["scale"][1] / 2
    assert ball["position"][1] - BALL_RADIUS_M > inside_face
    assert ball["position"][2] > BALL_RADIUS_M


def test_names_are_unique():
    names = [c["name"] for c in config()["components"]] + [s["name"] for s in config()["services"]]
    assert len(names) == len(set(names))
    props = [p["name"] for p in world()["props"]]
    assert len(props) == len(set(props))


# --- the court in the scene ----------------------------------------------------

def playing_area():
    """(low, high) of the playing area in world x and y: the hardwood inside the boundary lines."""
    planks = [(low, high) for name, low, high, _ in court_elements_in_world() if name.startswith("plank_")]
    return (
        (min(low[0] for low, _ in planks), min(low[1] for low, _ in planks)),
        (max(high[0] for _, high in planks), max(high[1] for _, high in planks)),
    )


def on_the_playing_area(x, y, margin=0.0):
    low, high = playing_area()
    return low[0] - margin < x < high[0] + margin and low[1] - margin < y < high[1] + margin


def test_the_court_is_one_usd_prop_pinned_to_a_commit():
    p = prop("court")
    assert p["type"] == "usd"
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/ryanlin/simjam-module-template/[0-9a-f]{40}/assets/court\.usda",
        p["usd_path"],
    )
    # scenery: no mass, and not published to the world state store as one huge box
    assert "mass" not in p
    assert p["world_state"] is False
    # not turned: the tests place its parts by adding its position
    assert "orientation_wxyz" not in p


def test_the_ball_bounces_in_the_paint_under_the_basket():
    named = {name: (low, high) for name, low, high, _ in court_elements_in_world()}
    low, high = named["key_b"]
    assert low[0] < BALL_X_M - BALL_RADIUS_M and BALL_X_M + BALL_RADIUS_M < high[0]
    assert low[1] < BALL_Y_M[0] and BALL_Y_M[1] < high[1]
    low, high = named["rim_b"]
    hoop = ((low[0] + high[0]) / 2, (low[1] + high[1]) / 2)
    assert hoop == pytest.approx((2.2, 0.0), abs=0.01)
    assert 0 < hoop[0] - BALL_X_M < 1.0        # the ball's line is just in front of the hoop
    assert on_the_playing_area(BALL_X_M, BALL_Y_M[0]) and on_the_playing_area(BALL_X_M, BALL_Y_M[1])


def test_the_figure_stands_on_the_court():
    for p in world()["props"]:
        if p["name"].startswith("brunson_"):
            assert on_the_playing_area(p["position"][0], p["position"][1]), p["name"]


def test_the_floor_markings_stay_under_the_ball():
    for name, low, high, element in court_elements_in_world():
        if element.is_floor:
            assert 0 < low[2] and high[2] <= 0.01, name   # above the ground plane, far below the ball


def test_nothing_on_the_court_is_in_the_balls_way():
    # The basket hangs over the ball's line. Everything that stands up is
    # either well above the top of the bounce or well away from the line.
    for name, low, high, element in court_elements_in_world():
        if element.is_floor:
            continue
        above = low[2] > BALL_Z_M[1] + BALL_RADIUS_M + 1.0
        beside = low[0] > BALL_X_M + 1.0 or high[0] < BALL_X_M - 1.0
        assert above or beside, name


# --- camera geometry -----------------------------------------------------------

# UR5e Denavit-Hartenberg parameters (a, d, alpha), from Universal Robots.
_DH = (
    (0.0, 0.1625, math.pi / 2),
    (-0.425, 0.0, 0.0),
    (-0.3922, 0.0, 0.0),
    (0.0, 0.1333, math.pi / 2),
    (0.0, 0.0997, -math.pi / 2),
    (0.0, 0.0996, 0.0),
)


def end_effector(joints_deg):
    """(position, forward) of the UR5e's end effector in its base frame, in metres."""
    pose = np.eye(4)
    for (a, d, alpha), q in zip(_DH, np.radians(joints_deg)):
        c, s, ca, sa = math.cos(q), math.sin(q), math.cos(alpha), math.sin(alpha)
        pose = pose @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
    return pose[:3, 3], pose[:3, 2]


def arm_base(name):
    t = component(name)["frame"].get("translation", {})
    return (t.get("x", 0) / 1000, t.get("y", 0) / 1000, t.get("z", 0) / 1000)


class View:
    """A camera: where it is, where it points and its image size."""

    def __init__(self, origin, forward, width, height):
        self.origin = tuple(float(v) for v in origin)
        self.forward = tuple(float(v) for v in forward)
        self.width, self.height = width, height
        self.focal = width / 2 / math.tan(math.radians(CAMERA_FOV_DEG) / 2)

    def pixel(self, point):
        in_camera = world_to_camera(point, self.origin, self.forward, offset_m=(0, 0, 0))
        return project_to_pixel(in_camera, self.focal, self.focal, self.width / 2, self.height / 2)

    def in_image(self, point, margin_px=0):
        uv = self.pixel(point)
        return (
            uv is not None
            and margin_px <= uv[0] <= self.width - margin_px
            and margin_px <= uv[1] <= self.height - margin_px
        )


def wrist_view(camera_name):
    camera = component(camera_name)
    arm = component(camera["frame"]["parent"])
    position, forward = end_effector(arm["attributes"]["initial_joint_positions_deg"])
    right, down, ahead = camera_axes(forward)
    offset = camera["frame"]["translation"]
    origin = np.array(arm_base(arm["name"])) + position
    for axis, key in ((right, "x"), (down, "y"), (ahead, "z")):
        origin = origin + np.array(axis) * offset[key] / 1000
    return View(origin, forward, camera["attributes"]["width"], camera["attributes"]["height"])


def fixed_view(camera_name):
    camera = component(camera_name)
    t = camera["frame"]["translation"]
    origin = (t["x"] / 1000, t["y"] / 1000, t["z"] / 1000)
    forward = [camera["attributes"]["target"][i] - origin[i] for i in range(3)]
    return View(origin, forward, camera["attributes"]["width"], camera["attributes"]["height"])


def cube_box(p):
    half = [p["size"] * s / 2 for s in p["scale"]]
    return (
        tuple(p["position"][i] - half[i] for i in range(3)),
        tuple(p["position"][i] + half[i] for i in range(3)),
    )


def occluders():
    """(name, low, high) boxes that can hide the ball: fixed cubes and the court's standing parts."""
    boxes = [(p["name"], *cube_box(p)) for p in world()["props"] if p.get("type") == "cube" and p.get("fixed")]
    boxes += [(name, low, high) for name, low, high, e in court_elements_in_world() if not e.is_floor]
    return boxes


def blocked_by(origin, point, pad=BALL_RADIUS_M / 2):
    """Names of the boxes the line from origin to point passes through.

    Boxes are grown by half the ball's radius, so "visible" means most of the
    ball shows, not just its centre.
    """
    hits = []
    for name, low, high in occluders():
        t0, t1 = 0.0, 1.0
        for i in range(3):
            lo, hi, a, d = low[i] - pad, high[i] + pad, origin[i], point[i] - origin[i]
            if abs(d) < 1e-12:
                if a < lo or a > hi:
                    break
                continue
            u, v = sorted(((lo - a) / d, (hi - a) / d))
            t0, t1 = max(t0, u), min(t1, v)
            if t0 > t1:
                break
        else:
            hits.append(name)
    return hits


def sees(view, point):
    return view.in_image(point) and not blocked_by(view.origin, point)


def share_seen(view):
    return sum(sees(view, p) for p in BALL_SAMPLES) / len(BALL_SAMPLES)


def distance_to_box(point, low, high):
    return math.sqrt(sum(max(low[i] - point[i], 0, point[i] - high[i]) ** 2 for i in range(3)))


def test_the_kinematics_match_what_was_measured_for_pick_arm():
    # AGENTS.md: at home the wrist camera faces +x, tilted 7 degrees down.
    position, forward = end_effector(component("pick-arm")["attributes"]["initial_joint_positions_deg"])
    assert forward == pytest.approx((math.cos(math.radians(7)), 0, -math.sin(math.radians(7))), abs=1e-6)
    assert position == pytest.approx((0.503, 0.133, 0.674), abs=0.001)
    # ...and the ball's bounce is centred in its image, as measured.
    view = wrist_view("wrist-cam")
    u, v = view.pixel((BALL_X_M, 0.0, sum(BALL_Z_M) / 2))
    assert abs(v - view.height / 2) < 40
    assert view.focal == pytest.approx(457.0, abs=0.1)   # the intrinsics the camera reports


# --- the judged view is not disturbed -------------------------------------------

def test_nothing_new_comes_between_the_judged_camera_and_the_ball():
    view = wrist_view("wrist-cam")
    for p in BALL_SAMPLES:
        assert blocked_by(view.origin, p) == [], p


def test_nothing_new_comes_between_scene_cam_and_the_ball():
    view = fixed_view("scene-cam")
    added = set(STANDS.values()) | {name for name, _, _, e in court_elements_in_world() if not e.is_floor}
    for p in BALL_SAMPLES:
        assert not set(blocked_by(view.origin, p)) & added, p


# --- every arm is off the court, the added ones on something ---------------------

def test_no_arm_stands_on_the_playing_area():
    assert not on_the_playing_area(0.0, 0.0, margin=0.3)   # pick-arm, behind the baseline
    for name in NEW_ARMS:
        x, y, _ = arm_base(name)
        assert not on_the_playing_area(x, y, margin=0.3), name


@pytest.mark.parametrize("arm, stand", sorted(STANDS.items()))
def test_each_added_arm_stands_on_a_fixed_stand(arm, stand):
    p = prop(stand)
    assert p["type"] == "cube" and p["fixed"] is True
    assert p["world_state"] is False
    low, high = cube_box(p)
    x, y, z = arm_base(arm)
    assert low[2] == pytest.approx(0)            # the stand is on the ground
    assert high[2] == pytest.approx(z)           # and the arm's base is on its top
    assert low[0] + 0.1 <= x <= high[0] - 0.1 and low[1] + 0.1 <= y <= high[1] - 0.1
    assert z >= 1.0                              # the point of a stand is height
    # no part of the stand is on the playing area
    for cx in (low[0], high[0]):
        for cy in (low[1], high[1]):
            assert not on_the_playing_area(cx, cy), (cx, cy)


@pytest.mark.parametrize("stand", sorted(STANDS.values()))
@pytest.mark.parametrize("brightness", [0.4, 1.0, 2.0, 4.0])
def test_no_stand_reads_as_the_ball(stand, brightness):
    rgb = [min(255, round(255 * c * brightness)) for c in prop(stand)["color"]]
    assert find_ball(np.full((480, 640, 3), rgb, dtype=np.uint8)) is None


def test_the_stands_are_out_of_the_balls_way():
    # at least a metre, on the floor plan, from anywhere the ball goes
    for stand in STANDS.values():
        low, high = cube_box(prop(stand))
        dx = max(low[0] - BALL_X_M, 0, BALL_X_M - high[0])
        dy = max(low[1] - BALL_Y_M[1], 0, BALL_Y_M[0] - high[1])
        assert math.hypot(dx, dy) > 1.0 + BALL_RADIUS_M, stand


@pytest.mark.parametrize("name", NEW_ARMS)
def test_an_added_arm_is_a_copy_of_pick_arm_somewhere_else(name):
    arm = component(name)
    judged = component("pick-arm")
    assert arm["api"] == judged["api"] and arm["model"] == judged["model"]
    assert arm["frame"]["parent"] == "world"
    theirs, ours = dict(judged["attributes"]), dict(arm["attributes"])
    ours_home, theirs_home = ours.pop("initial_joint_positions_deg"), theirs.pop("initial_joint_positions_deg")
    # only the pan (joint 0) and the tilt (joint 3) differ: the same pan-tilt head, aimed elsewhere
    assert [ours_home[i] for i in (1, 2, 4, 5)] == [theirs_home[i] for i in (1, 2, 4, 5)]
    assert ours == theirs


def test_no_arm_can_reach_another_arm_or_anything_fixed():
    bases = {"pick-arm": (0.0, 0.0, 0.0), **{n: arm_base(n) for n in NEW_ARMS}}
    names = sorted(bases)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert math.dist(bases[a], bases[b]) > 2 * UR5E_REACH_M, (a, b)
    for name, base in bases.items():
        for box, low, high in occluders():
            if box == STANDS.get(name):
                continue   # what it stands on
            assert distance_to_box(base, low, high) > UR5E_REACH_M, (name, box)


# --- what the added wrist cameras see ---------------------------------------------

def test_every_added_camera_is_on_an_arms_wrist():
    cameras = [c for c in config()["components"] if c["api"] == "rdk:component:camera"]
    assert {c["name"] for c in cameras} == {"wrist-cam", "scene-cam", *NEW_WRIST_CAMS}
    for c in cameras:
        if c["name"] != "scene-cam":   # the fixed camera the scene started with
            assert "parent_prim" in c["attributes"], c["name"]
            assert "target" not in c["attributes"], c["name"]


@pytest.mark.parametrize("name, arm", sorted(NEW_WRIST_CAMS.items()))
def test_an_added_camera_is_mounted_like_wrist_cam(name, arm):
    camera, judged = component(name), component("wrist-cam")
    assert camera["api"] == judged["api"] and camera["model"] == judged["model"]
    assert camera["frame"] == {"parent": arm, "translation": judged["frame"]["translation"]}
    theirs, ours = dict(judged["attributes"]), dict(camera["attributes"])
    # the Isaac module names an arm's prim after the component, with "-" as "_"
    assert ours.pop("parent_prim") == f"/World/{arm.replace('-', '_')}/wrist_3_link"
    theirs.pop("parent_prim")
    size = (ours.pop("width"), ours.pop("height"))
    assert size in ((640, 480), (1280, 720))
    theirs.pop("width"), theirs.pop("height")
    # No depth, unlike wrist-cam. Measured on the machine: streaming one added
    # camera with depth during a run halved the judged loop's rate (to 3 to 4 Hz)
    # and the run could fail for too few samples. Colour only costs what
    # scene-cam costs.
    assert "depth" not in ours
    theirs.pop("depth")
    assert ours == theirs


@pytest.mark.parametrize("name", ["baseline-cam-left", "baseline-cam-right"])
def test_each_baseline_camera_sees_most_of_the_balls_path(name):
    # all but the stretch right behind the wall on its own side
    assert share_seen(wrist_view(name)) >= 0.85


def test_between_them_the_baseline_cameras_see_all_of_the_balls_path():
    views = [wrist_view(n) for n in ("baseline-cam-left", "baseline-cam-right")]
    hidden = [p for p in BALL_SAMPLES if not any(sees(v, p) for v in views)]
    assert hidden == []


def test_the_baseline_cameras_are_either_side_of_the_judged_arm_behind_the_baseline():
    left, right = arm_base("baseline-arm-left"), arm_base("baseline-arm-right")
    assert left[1] > 0 > right[1]
    assert left[0] == right[0] and left[1] == -right[1] and left[2] == right[2]
    assert left[0] < playing_area()[0][0]


def test_the_sky_camera_sees_all_of_the_balls_path_from_above():
    view = wrist_view("sky-cam")
    assert view.origin[2] > 4
    for p in BALL_SAMPLES:
        assert view.in_image(p, margin_px=40), p
        assert blocked_by(view.origin, p) == [], p


def test_the_broadcast_camera_shows_the_arm_the_figure_and_the_basket():
    view = wrist_view("broadcast-cam")
    named = {name: (low, high) for name, low, high, _ in court_elements_in_world()}
    points = {
        "pick-arm base": (0.0, 0.0, 0.0),
        "pick-arm wrist": (0.5, 0.13, 0.67),
        "figure's head": (2.3, 0.0, 1.88),
        "figure's feet": (2.3, 0.0, 0.0),
        "one end of the ball's path": (BALL_X_M, BALL_Y_M[0], BALL_RADIUS_M),
        "other end of the ball's path": (BALL_X_M, BALL_Y_M[1], BALL_RADIUS_M),
    }
    low, high = named["backboard_b"]
    points["backboard, one top corner"] = (high[0], low[1], high[2])
    points["backboard, other top corner"] = (high[0], high[1], high[2])
    low, high = named["rim_b"]
    points["rim"] = ((low[0] + high[0]) / 2, 0.0, high[2])
    for what, point in points.items():
        assert view.in_image(point, margin_px=10), what
    # A wide shot from the sideline, for video. The wall on its side hides the
    # ball for the near part of each sweep; sky-cam is the one that never loses it.
    assert share_seen(view) >= 0.55


def test_the_broadcast_camera_looks_at_the_front_of_the_basket():
    view = wrist_view("broadcast-cam")
    named = {name: (low, high) for name, low, high, _ in court_elements_in_world()}
    low, high = named["backboard_b"]
    assert view.origin[0] > high[0] + 2.0          # on the court side of the backboard
    assert not on_the_playing_area(view.origin[0], view.origin[1])


@pytest.mark.parametrize("name", sorted(NEW_WRIST_CAMS))
def test_the_ball_is_big_enough_for_the_detector_in_each_added_camera(name):
    view = wrist_view(name)
    for p in BALL_SAMPLES:
        if sees(view, p):
            radius_px = view.focal * BALL_RADIUS_M / math.dist(view.origin, p)
            assert math.pi * radius_px**2 > 8 * 25   # eight times find_ball's min_pixels


def test_no_camera_sits_inside_something():
    for name in NEW_WRIST_CAMS:
        origin = wrist_view(name).origin
        assert blocked_by(origin, origin, pad=0.1) == [], name


def test_cameras_nobody_reads_stop_rendering():
    # Each rendering camera costs the simulator 11 to 17 ms a step. With six
    # cameras the judged loop would slow down unless idle ones are paused.
    cameras = [c for c in config()["components"] if c["api"] == "rdk:component:camera"]
    assert len(cameras) == 6
    idle = world()["camera_idle_sec"]
    assert 0.5 <= idle <= 10   # the module rejects values between 0 and 0.5
