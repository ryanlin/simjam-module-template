"""The fast break (#36): the scene in machine-configs/isaac.json, the two assets, and the sequence."""

import asyncio
import json
import re
from pathlib import Path

import pytest

import test_multirun as mr
from models import brunson as b
from models.multirun import Params, View

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "machine-configs" / "isaac.json").read_text())
WORLD = next(c for c in CONFIG["components"] if c["name"] == "sim-world")["attributes"]
PROPS = {p["name"]: p for p in WORLD["props"]}
SERVICE = next(s for s in CONFIG["services"] if s["name"] == "simjam-test")["attributes"]
FIGURE_USD = (ROOT / "assets" / "brunson.usda").read_text()
BALL_USD = (ROOT / "assets" / "fastbreak_ball.usda").read_text()

COURT = PROPS["court"]["position"]
START = PROPS[b.FB_FIGURE]["position"]
HOOP = b.hoop_from_court(COURT, (0, 0, 0))


def velocity(usd):
    return tuple(float(v) for v in re.search(r"physics:velocity = \(([^)]*)\)", usd).group(1).split(","))


# --- the scene ----------------------------------------------------------------

def test_the_walls_and_the_six_part_figure_are_gone():
    assert not [name for name in PROPS if name.startswith("wall_") or name.startswith("brunson_")]


def test_the_figure_is_one_usd_prop_standing_at_centre_court():
    figure = PROPS[b.FB_FIGURE]
    assert figure["type"] == "usd" and figure["usd_path"].endswith("/assets/brunson.usda")
    assert figure["position"] == [COURT[0], 0, 0]


def test_the_ball_spawns_at_his_hand_and_loads_the_fast_break_asset():
    ball = PROPS["ball"]
    assert ball["usd_path"].endswith("/assets/fastbreak_ball.usda")
    assert ball["position"] == pytest.approx(b.add(START, b.FB_HAND_OFFSET_M), abs=1e-3)


def test_both_assets_are_pinned_to_the_same_commit():
    commit = lambda p: re.search(r"/([0-9a-f]{40})/assets/", p["usd_path"]).group(1)  # noqa: E731
    assert commit(PROPS["ball"]) == commit(PROPS[b.FB_FIGURE])


def test_the_bouncing_ball_asset_is_kept_but_not_used():
    assert (ROOT / "assets" / "ball.usda").exists()
    assert "physics:velocity = (0, 0.6, 0)" in (ROOT / "assets" / "ball.usda").read_text()
    assert not any(p.get("usd_path", "").endswith("/assets/ball.usda") for p in PROPS.values())


def test_the_service_runs_the_fast_break_with_cameras_whose_bases_match_their_arms():
    assert SERVICE["play"] == "fast_break"
    frames = {c["name"]: c.get("frame", {}).get("translation") or {} for c in CONFIG["components"]}
    assert len(SERVICE["cameras"]) >= 2
    for entry in SERVICE["cameras"]:
        t = frames[entry["arm"]]
        assert entry["base_m"] == pytest.approx([t.get("x", 0) / 1000, t.get("y", 0) / 1000, t.get("z", 0) / 1000])


# --- the assets ---------------------------------------------------------------

def test_figure_and_ball_launch_at_the_same_velocity_toward_the_near_hoop():
    assert velocity(FIGURE_USD) == velocity(BALL_USD)
    vx, vy, vz = velocity(FIGURE_USD)
    assert vy == 0 and vz == 0
    assert (HOOP[0] - START[0]) * vx > 0   # heading for the hoop the cameras are at
    assert 2.0 <= abs(vx) <= 4.5           # a run, not a walk


@pytest.mark.parametrize("usd", [FIGURE_USD, BALL_USD])
def test_neither_has_gravity(usd):
    assert "physxRigidBody:disableGravity = 1" in usd


def test_the_figure_has_no_colliders_and_the_same_six_parts_as_the_cubes():
    assert "PhysicsCollisionAPI" not in FIGURE_USD
    assert re.findall(r'def Cube "(\w+)"', FIGURE_USD) == ["leg_l", "leg_r", "torso", "arm_l", "arm_r", "head"]


def test_the_ball_is_regulation_size():
    assert "double radius = 0.119" in BALL_USD
    assert b.BALL_RADIUS_M == 0.119


def test_the_held_ball_is_clear_of_his_arm_and_legs():
    # boxes in the figure's own frame: centre, half size
    boxes = {
        "leg_r": ((0, -0.11, 0.45), (0.08, 0.08, 0.45)),
        "arm_r": ((0, -0.29, 1.28), (0.06, 0.06, 0.30)),
        "torso": ((0, 0, 1.25), (0.11, 0.23, 0.35)),
    }
    for name, (centre, half) in boxes.items():
        nearest = [max(c - h, min(c + h, o)) for c, h, o in zip(centre, half, b.FB_HAND_OFFSET_M)]
        gap = sum((n - o) ** 2 for n, o in zip(nearest, b.FB_HAND_OFFSET_M)) ** 0.5
        assert gap >= b.BALL_RADIUS_M - 1e-9, name


# --- the path -----------------------------------------------------------------

def test_takeoff_is_short_of_the_hoop_on_the_side_he_comes_from():
    takeoff = b.takeoff_point(HOOP, START)
    assert takeoff == pytest.approx((HOOP[0] + b.FB_TAKEOFF_FROM_HOOP_M, 0, 0))
    assert HOOP[0] < takeoff[0] < START[0]


def test_the_run_stays_clear_of_every_prop_and_arm_base():
    takeoff = b.takeoff_point(HOOP, START)
    x0, x1 = sorted((takeoff[0], START[0]))
    reach = 0.23 + 0.119 + 0.3   # half his width, the ball, and a margin
    things = [(p["name"], p["position"], p.get("scale", [0, 0, 0])) for p in PROPS.values()
              if p["name"] not in ("court", "ball", b.FB_FIGURE)]
    for c in CONFIG["components"]:
        t = c.get("frame", {}).get("translation")
        if "arm" in c["name"] and c.get("frame", {}).get("parent") == "world":
            t = t or {}
            things.append((c["name"], [t.get("x", 0) / 1000, t.get("y", 0) / 1000, 0], [0.3, 0.3, 0]))
    for name, position, scale in things:
        in_x = x0 - scale[0] / 2 - reach < position[0] < x1 + scale[0] / 2 + reach
        in_y = abs(position[1]) < scale[1] / 2 + reach
        assert not (in_x and in_y), f"{name} is in his way"


def test_reached_is_measured_along_the_run():
    takeoff = b.takeoff_point(HOOP, START)
    assert not b.reached(START, START, takeoff)
    assert not b.reached((takeoff[0] + 0.01, 0, 0), START, takeoff)
    assert b.reached(takeoff, START, takeoff)
    assert b.reached((takeoff[0] - 0.4, 0, 0), START, takeoff)   # overshot between two checks


def test_the_jump_peaks_in_the_middle_and_lands_exactly_on_the_floor():
    heights = b.jump_heights()
    assert len(heights) % 2 == 0
    assert max(heights) == heights[len(heights) // 2 - 1] == pytest.approx(b.FB_JUMP_HEIGHT_M)
    assert heights[-1] == 0.0
    assert all(h >= 0 for h in heights)


def test_the_shot_passes_through_the_rim_centre_without_touching_the_rim():
    hand = b.add(b.add(b.takeoff_point(HOOP, START), (0, 0, b.FB_JUMP_HEIGHT_M)), b.FB_HAND_OFFSET_M)
    arc = b.shot_steps(hand, HOOP, b.FB_SHOT_SPEED_M_S, b.FB_STEP_HZ)
    assert any(point == pytest.approx(HOOP) for point in arc)
    assert max(p[2] for p in arc) > HOOP[2]                       # it comes down into the rim from above
    rim_radius = 0.2286
    for x, y, z in arc:
        if abs(z - HOOP[2]) < b.BALL_RADIUS_M:                    # level with the rim
            from_centre = ((x - HOOP[0]) ** 2 + (y - HOOP[1]) ** 2) ** 0.5
            inside = from_centre + b.BALL_RADIUS_M < rim_radius   # going down through it
            outside = from_centre - b.BALL_RADIUS_M > rim_radius  # passing its height on the way up, clear of it
            assert inside or outside


def test_the_drop_ends_at_rest_on_the_floor_under_the_rim():
    fall = b.drop_steps((HOOP[0], HOOP[1], HOOP[2] - 0.3))
    assert fall[-1] == pytest.approx((HOOP[0], HOOP[1], b.BALL_RADIUS_M))
    assert [p[2] for p in fall] == sorted((p[2] for p in fall), reverse=True)


# --- the sequence, against a fake world -----------------------------------------

class World:
    """Figure and ball glide at the assets' launch velocity after a reset, until one is placed."""

    def __init__(self, moves=True):
        self.spawn = {b.FB_FIGURE: list(START), "ball": list(PROPS["ball"]["position"]), "court": list(COURT)}
        self.position = {k: list(v) for k, v in self.spawn.items()}
        self.gliding = set()
        self.velocity = velocity(FIGURE_USD) if moves else (0.0, 0.0, 0.0)
        self.commands = []
        self.placed = []
        self.now = 0.0

    async def do_command(self, command):
        name = command["command"]
        self.commands.append(name)
        if name == "status":
            return {"sim_time": self.now, "playing": True}
        if name == "reset":
            self.position = {k: list(v) for k, v in self.spawn.items()}
            self.gliding = {b.FB_FIGURE, "ball"}
        elif name == "park_props":
            for prop in command["props"]:
                self.position[prop] = list(self.spawn[prop])
                self.gliding.discard(prop)
        elif name == "get_prop_pose":
            return {"pose": {"position": list(self.position[command["prop"]]), "orientation_wxyz": [1, 0, 0, 0]}}
        elif name == "set_prop_pose":
            self.position[command["prop"]] = list(command["position"])
            self.gliding.discard(command["prop"])
            self.placed.append((command["prop"], tuple(command["position"])))
        return {}

    async def sleep(self, seconds):
        self.now += seconds
        for prop in self.gliding:
            self.position[prop] = [p + v * seconds for p, v in zip(self.position[prop], self.velocity)]

    def clock(self):
        return self.now


def play(world, **kwargs):
    stages = []
    show = b.FastBreak(world, sleep=world.sleep, clock=world.clock, on_stage=stages.append, **kwargs)
    return show, stages


def test_hold_pins_figure_and_ball_at_their_spawn_poses():
    world = World()
    asyncio.run(world.do_command({"command": "reset"}))
    asyncio.run(world.sleep(0.5))
    show, _ = play(world)
    asyncio.run(show.hold())
    assert world.position[b.FB_FIGURE] == list(START)
    assert world.position["ball"] == PROPS["ball"]["position"]
    asyncio.run(world.sleep(5.0))
    assert world.position[b.FB_FIGURE] == list(START)   # nothing moves until the launch


def test_the_whole_play_runs_jumps_scores_and_ends_where_it_should():
    world = World()
    show, stages = play(world)
    result = asyncio.run(show.run())
    takeoff = b.takeoff_point(HOOP, START)

    assert result["scored"] is True and result["fast_break"] is True
    assert stages == ["launch", "run", "gather", "jump", "shot", "drop", "done"]
    assert world.commands[0] == "reset"                               # the launch
    assert result["hoop"] == pytest.approx(HOOP) and result["hoop_from"] == "court"
    assert world.position[b.FB_FIGURE] == pytest.approx(takeoff)        # he landed where he took off
    assert world.position["ball"] == pytest.approx((HOOP[0], HOOP[1], b.BALL_RADIUS_M))
    assert any(prop == "ball" and position == pytest.approx(HOOP) for prop, position in world.placed)
    assert max(p[2] for prop, p in world.placed if prop == b.FB_FIGURE) == pytest.approx(b.FB_JUMP_HEIGHT_M)
    assert result["updates"] < 70  # paired placements keep ball and figure together while running
    assert json.loads(json.dumps(result)) == result


def test_the_ball_stays_in_his_hand_until_the_top_of_the_jump():
    world = World()
    show, _ = play(world)
    asyncio.run(show.run())
    figure_height = None
    for prop, position in world.placed:
        # The running dribble and stationary gather precede the jump.
        if figure_height is None and not (prop == b.FB_FIGURE and position[2] > 0):
            continue
        if prop == b.FB_FIGURE:
            figure_height = position[2]
        elif figure_height is not None and position[2] <= b.FB_HAND_OFFSET_M[2] + b.FB_JUMP_HEIGHT_M + 1e-9:
            if position[0] == pytest.approx(b.takeoff_point(HOOP, START)[0] + b.FB_HAND_OFFSET_M[0]):
                assert position[2] == pytest.approx(figure_height + b.FB_HAND_OFFSET_M[2])


def test_two_plays_in_a_row_are_the_same():
    first, second = World(), World()
    asyncio.run(play(first)[0].run())
    asyncio.run(play(second)[0].run())
    assert first.placed == second.placed


def test_a_figure_that_does_not_move_is_reported_not_scored():
    world = World(moves=False)
    result = asyncio.run(play(world)[0].run())
    assert result["scored"] is False
    assert "did not move" in result["summary"]
    assert world.placed == []


def test_a_given_hoop_is_used_as_is():
    world = World()
    hoop = (2.5, 0.0, 3.0)
    result = asyncio.run(play(world, hoop=hoop)[0].run())
    assert result["hoop"] == list(hoop) and result["hoop_from"] == "argument"


# --- in the multi-camera run ----------------------------------------------------

class Play:
    """Stands in for FastBreak: records the launch, then takes a few loops."""

    def __init__(self, scored=True, loops=30):
        self.scored, self.loops = scored, loops
        self.launched = False

    async def launch(self):
        self.launched = True

    async def run(self):
        for _ in range(self.loops):
            await asyncio.sleep(0)
        return {"scored": self.scored, "summary": "fake play", "time_s": 1.0}


def test_the_run_launches_the_play_first_and_passes_when_he_scores(rigs):
    world = mr.World()
    rigs.world = world
    show = Play()
    result = mr.go(world, [View("a", mr.Cam(), mr.Arm(world))], Params(play="fast_break", window_s=3.0),
                   make_play=lambda: show)
    assert show.launched
    assert result["passed"] is True
    assert result["metrics"]["fast_break_scored"] is True
    assert "layup_scored" not in result["metrics"]


def test_the_run_fails_when_the_cameras_do_their_job_but_he_does_not_score(rigs):
    world = mr.World()
    rigs.world = world
    result = mr.go(world, [View("a", mr.Cam(), mr.Arm(world))], Params(play="fast_break", window_s=3.0),
                   make_play=lambda: Play(scored=False))
    assert result["passed"] is False
    assert "fast break did not finish" in result["summary"]


rigs = mr.rigs


@pytest.mark.parametrize("fraction", [0, 0.25, 0.5, 0.75, 1])
def test_scripted_dribble_follows_the_figure_and_clears_the_floor(fraction):
    feet = (8.0, 0.0, 0.0)
    ball = b.fastbreak_dribble_position(feet, fraction * b.FB_DRIBBLE_PERIOD_S)
    assert ball[:2] == pytest.approx(b.add(feet, b.FB_HAND_OFFSET_M)[:2])
    assert b.BALL_RADIUS_M <= ball[2] <= b.FB_HAND_OFFSET_M[2]
    if fraction == 0.5:
        assert ball[2] == pytest.approx(b.BALL_RADIUS_M)
    if fraction in (0, 1):
        assert ball == pytest.approx(b.add(feet, b.FB_HAND_OFFSET_M))


def test_running_ball_dribbles_and_is_gathered_before_the_jump():
    world = World()
    snapshots = {}
    show = b.FastBreak(world, sleep=world.sleep, clock=world.clock,
                       on_stage=lambda stage: snapshots.update({stage: (len(world.placed), dict(world.position))}))
    asyncio.run(show.run())
    gather_index = snapshots["gather"][0]
    running_ball = [p for name, p in world.placed[:gather_index] if name == "ball"]
    assert len(running_ball) >= 10
    assert min(p[2] for p in running_ball) == pytest.approx(b.BALL_RADIUS_M)
    assert max(p[0] for p in running_ball) - min(p[0] for p in running_ball) > 5
    assert any(name == b.FB_FIGURE for name, _ in world.placed[:gather_index])
    _, at_jump = snapshots["jump"]
    assert at_jump["ball"] == pytest.approx(b.add(at_jump[b.FB_FIGURE], b.FB_HAND_OFFSET_M))


def test_dribble_uses_simulator_time_and_rejects_backwards_clock():
    world = World()
    original = world.do_command
    times = iter([1.0, 0.5])
    async def command(cmd):
        if cmd["command"] == "status":
            return {"sim_time": next(times)}
        return await original(cmd)
    world.do_command = command
    with pytest.raises(RuntimeError, match="backwards"):
        asyncio.run(play(world)[0].run())


def test_command_latency_does_not_separate_running_ball_from_figure():
    class LatentWorld(World):
        async def do_command(self, command):
            await self.sleep(0.1)
            return await super().do_command(command)
    world = LatentWorld()
    running = []
    show = b.FastBreak(world, sleep=world.sleep, clock=world.clock)
    original = show._place
    async def place(positions):
        await original(positions)
        if show.stage == "run":
            feet, ball = world.position[b.FB_FIGURE], world.position["ball"]
            running.append((feet, ball))
            assert ball[:2] == pytest.approx(b.add(feet, b.FB_HAND_OFFSET_M)[:2])
    show._place = place
    result = asyncio.run(show.run())
    assert result["scored"]
    assert len(running) > 5
