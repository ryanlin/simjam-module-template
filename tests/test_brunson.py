import asyncio
import json
import pathlib
import subprocess

import pytest

from models import brunson
from models.brunson import (
    CARRY_DY_M,
    HAND_ARM,
    PARTS,
    Show,
    can_grab,
    hand_position,
    line_steps,
    shifted,
)

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "machine-configs" / "isaac-bounce.json"  # the bouncing-ball scene, kept but no longer on the machine (#36)


def config_props():
    world = next(c for c in json.loads(CONFIG.read_text())["components"] if c["name"] == "sim-world")
    return {p["name"]: p for p in world["attributes"]["props"]}


# --- pure helpers -------------------------------------------------------------

def test_line_steps_end_exactly_at_the_end():
    steps = line_steps((0, 0, 0), (0.5, 0, 0), speed_m_s=0.5, hz=10)
    assert len(steps) == 10
    assert steps[-1] == pytest.approx((0.5, 0, 0))
    assert steps[0] == pytest.approx((0.05, 0, 0))


def test_line_steps_with_no_distance_is_empty():
    assert line_steps((1, 2, 3), (1, 2, 3), speed_m_s=0.5) == []


def test_line_steps_backwards():
    steps = line_steps((-0.5, 0.5, 0), (0, 0, 0), speed_m_s=1.0, hz=4)
    assert steps[-1] == pytest.approx((0, 0, 0))


def test_shifted_moves_every_part():
    moved = shifted({"a": (1, 2, 3), "b": (0, 0, 0)}, (0.1, -0.2, 0))
    assert moved["a"] == pytest.approx((1.1, 1.8, 3))
    assert moved["b"] == pytest.approx((0.1, -0.2, 0))


def test_ball_is_held_under_the_arm():
    assert hand_position((1.8, -0.29, 1.28)) == pytest.approx((1.8, -0.29, 0.861))  # 0.30 m of arm, 0.119 m of ball


def test_can_grab_needs_the_ball_beside_the_hand_and_high_enough():
    hand = (1.8, -0.29, 0.92)
    assert can_grab((1.5, -0.25, 0.5), hand)
    assert not can_grab((1.5, 0.3, 0.5), hand)   # too far sideways
    assert not can_grab((1.5, -0.29, 0.1), hand)  # too low, near the floor


# --- the figure in the machine config ------------------------------------------

def test_every_part_is_in_the_machine_config():
    props = config_props()
    for name in PARTS:
        assert name in props, name


def test_figure_stays_clear_of_the_ball_line_and_walls_while_moving():
    props = config_props()
    torso_x = props[brunson.TORSO]["position"][0]
    forward_dx = brunson.APPROACH_X_M - torso_x
    wall_y = abs(props["wall_left"]["position"][1]) - props["wall_left"]["scale"][1] / 2
    for name in PARTS:
        x, y, _ = props[name]["position"]
        sx, sy, _ = props[name]["scale"]
        front = x + forward_dx - sx / 2
        assert front > 1.5 + brunson.BALL_RADIUS_M, f"{name} would hit the ball's line"
        for dy in (0.0, CARRY_DY_M):
            assert abs(y + dy) + sy / 2 < wall_y, f"{name} would hit a wall"


def test_arm_length_constant_matches_config():
    arm = config_props()[HAND_ARM]
    assert arm["scale"][2] / 2 == pytest.approx(brunson.ARM_HALF_LENGTH_M)


# --- the sequence against a fake world -------------------------------------------

class FakeWorld:
    """Props stay where set_prop_pose puts them; the ball follows `ball_path` over calls."""

    def __init__(self, ball_path, props=None, court=True):
        props = props or config_props()
        self.poses = {name: list(props[name]["position"]) for name in PARTS}
        if court and "court" in props:
            self.poses["court"] = list(props["court"]["position"])
        self.ball_path = list(ball_path)
        self.ball_reads = 0
        self.ball_set = None
        self.calls = []

    async def do_command(self, command):
        self.calls.append(command)
        cmd = command["command"]
        if cmd == "get_prop_pose":
            name = command["prop"]
            if name == "ball":
                if self.ball_set is not None:
                    position = self.ball_set
                else:
                    position = self.ball_path[min(self.ball_reads, len(self.ball_path) - 1)]
                    self.ball_reads += 1
            elif name not in self.poses:
                raise RuntimeError(f"no prop {name}")
            else:
                position = self.poses[name]
            return {"pose": {"position": list(position), "orientation_wxyz": [1, 0, 0, 0]}, "prop": name}
        if cmd == "set_prop_pose":
            if command["prop"] == "ball":
                self.ball_set = command["position"]
            else:
                self.poses[command["prop"]] = command["position"]
            return {}
        if cmd == "park_props":
            return {"poses": {}}
        raise AssertionError(f"unexpected {command}")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += max(seconds, 1e-3)


def run_show(world):
    clock = FakeClock()
    return asyncio.run(Show(world, sleep=clock.sleep, clock=clock).run())


def test_grabs_carries_and_returns_home():
    # first the ball is far away, then it passes the hand high up
    world = FakeWorld([(1.5, 0.8, 0.5)] * 5 + [(1.5, -0.3, 0.5)])
    start = {name: list(pos) for name, pos in world.poses.items()}
    result = run_show(world)

    assert result["grabbed"] is True
    assert result["brunson"] is True
    # the ball was last placed under the hand at the end of the carry
    torso_y = start[brunson.TORSO][1]
    assert world.ball_set[1] == pytest.approx(start[HAND_ARM][1] + CARRY_DY_M)
    assert world.ball_set[0] == pytest.approx(brunson.APPROACH_X_M)
    # and the figure is back where it started
    for name in PARTS:
        assert world.poses[name] == pytest.approx(start[name])
    assert torso_y == pytest.approx(world.poses[brunson.TORSO][1])


def test_gives_up_when_the_ball_never_comes_and_still_returns_home():
    world = FakeWorld([(1.5, 0.9, 0.5)])
    start = {name: list(pos) for name, pos in world.poses.items()}
    result = run_show(world)

    assert result["grabbed"] is False
    assert "never came" in result["summary"]
    assert world.ball_set is None  # never touched the ball
    for name in PARTS:
        assert world.poses[name] == pytest.approx(start[name])


def test_park_sends_every_part():
    world = FakeWorld([(1.5, 0, 0.5)])
    asyncio.run(brunson.park(world))
    assert world.calls[-1] == {"command": "park_props", "props": list(PARTS)}


# --- the layup (#28) -----------------------------------------------------------

from models.brunson import (  # noqa: E402
    BALL_RADIUS_M,
    Layup,
    ball_blocks_return,
    hoop_from_court,
    hoop_standoff,
    jump_steps,
    shot_steps,
    walk_path,
)

MARGIN_M = 0.10            # the figure and the ball in his hand keep this far from every obstacle, in plan
ARM_BASE_HALF_WIDTH_M = 0.15  # keep-out square around each arm's base (a UR5e base is 0.15 m across)
GRAB_PATH = [(1.5, 0.8, 0.5)] * 5 + [(1.5, -0.3, 0.5)]


def court_branch_config():
    """The config on origin/court (the scene live on the machine), or None if this checkout doesn't have it."""
    try:
        out = subprocess.run(
            ["git", "show", "origin/court:machine-configs/isaac.json"],
            cwd=CONFIG.parent, capture_output=True, text=True, timeout=20,
        )
        return json.loads(out.stdout) if out.returncode == 0 else None
    except Exception:
        return None


def scene(config):
    """(props by name, obstacle rectangles in plan as name -> (x0, x1, y0, y1)) from a machine config.

    Obstacles are whatever is there: every cube prop that isn't the figure,
    and the base of every arm.
    """
    world = next(c for c in config["components"] if c["name"] == "sim-world")
    props = {p["name"]: p for p in world["attributes"]["props"]}
    obstacles = {}
    for name, prop in props.items():
        if prop["type"] == "cube" and name not in PARTS:
            (x, y, _), (sx, sy, _) = prop["position"], prop["scale"]
            obstacles[name] = (x - sx / 2, x + sx / 2, y - sy / 2, y + sy / 2)
    for component in config["components"]:
        if component["api"] == "rdk:component:arm":
            t = component.get("frame", {}).get("translation", {})
            x, y = t.get("x", 0) / 1000, t.get("y", 0) / 1000
            h = ARM_BASE_HALF_WIDTH_M
            obstacles[component["name"]] = (x - h, x + h, y - h, y + h)
    return props, obstacles


def scenes():
    out = [pytest.param(json.loads(CONFIG.read_text()), id="this-branch")]
    court = court_branch_config()
    if court is not None:
        out.append(pytest.param(court, id="origin-court"))
    return out


def run_layup(world, **kwargs):
    clock = FakeClock()
    stages = []
    layup = Layup(world, sleep=clock.sleep, clock=clock, on_stage=stages.append, **kwargs)
    return asyncio.run(layup.run()), stages, layup


def test_hoop_from_court_on_main_and_on_the_court_branch():
    # main: court centre at x = -8.5344, the documented hoop is (4.19, 0, 3.05)
    assert hoop_from_court((-8.5344, 0, 0), near=(2.3, 0, 1.25)) == pytest.approx((4.191, 0, 3.048))
    # origin/court: court centre at x = 14.9256, so the near hoop is almost over his head
    assert hoop_from_court((14.9256, 0, 0), near=(2.3, 0, 1.25)) == pytest.approx((2.2002, 0, 3.048))
    # the other end when that is nearer
    assert hoop_from_court((0, 1, 0), near=(-3, 0, 0)) == pytest.approx((-12.7254, 1, 3.048))


def test_default_hoop_is_the_one_for_the_court_at_minus_8_5344():
    # Only the fallback: the run reads the court's position from the world.
    assert brunson.DEFAULT_HOOP_M == pytest.approx(hoop_from_court((-8.5344, 0, 0), near=(2.3, 0, 1.25)))


def test_standoff_is_on_the_side_he_starts_from():
    assert hoop_standoff((4.191, 0, 3.048), (2.3, 0, 1.25)) == pytest.approx((3.691, 0))
    assert hoop_standoff((2.2002, 0, 3.048), (2.3, 0, 1.25)) == pytest.approx((2.7002, 0))
    assert hoop_standoff((1, 1, 3), (1, 1, 1)) == pytest.approx((1.5, 1))  # right under it: toward +x


def test_walk_path_goes_along_x_then_y():
    assert walk_path((0, 0, 0), (2, 1, 0)) == [(0, 0, 0), (2, 0, 0), (2, 1, 0)]
    assert walk_path((0, 0, 0), (2, 0, 0)) == [(0, 0, 0), (2, 0, 0)]
    assert walk_path((1, 1, 0), (1, 1, 0)) == [(1, 1, 0)]


def test_jump_goes_up_to_the_height_and_returns_to_the_floor_exactly():
    steps = jump_steps(0.8, hz=15)
    assert len(steps) % 2 == 0
    assert steps[-1] == 0.0
    assert max(steps) == pytest.approx(0.8)
    assert steps[len(steps) // 2 - 1] == pytest.approx(0.8)  # the top is the middle step
    assert all(z >= 0 for z in steps)
    top = len(steps) // 2
    assert steps[:top] == sorted(steps[:top]) and steps[top - 1:] == sorted(steps[top - 1:], reverse=True)
    assert jump_steps()[-1] == 0.0


@pytest.mark.parametrize("hoop", [(4.191, 0.0, 3.048), (2.2002, 0.0, 3.048)])
def test_shot_goes_over_the_rim_down_through_its_centre_and_ends_below_it(hoop):
    hand = (hoop[0] - 0.5, -0.29, 1.7)
    steps = shot_steps(hand, hoop)
    assert any(step == pytest.approx(hoop, abs=0.02) for step in steps)
    through = next(i for i, step in enumerate(steps) if step == pytest.approx(hoop, abs=0.02))
    assert max(step[2] for step in steps[:through]) > hoop[2] + BALL_RADIUS_M  # it comes from above
    # from the top down it stays on the rim's axis, so it goes through the ring and not its edge
    apex = max(range(len(steps)), key=lambda i: steps[i][2])
    for step in steps[apex:]:
        assert step[:2] == pytest.approx(hoop[:2], abs=0.02)
    assert steps[-1][2] < hoop[2] - BALL_RADIUS_M  # released wholly below the rim
    assert steps[-1][2] == pytest.approx(hoop[2] - brunson.SHOT_RELEASE_BELOW_RIM_M)
    # no jump between updates bigger than the speed allows (with slack for the eased rise)
    for a, b in zip([hand] + steps, steps):
        assert sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5 < 2.2 * brunson.SHOT_SPEED_M_S / brunson.STEP_HZ


def test_part_half_widths_match_config():
    props = config_props()
    for name in PARTS:
        assert brunson.PART_HALF_WIDTHS_M[name] == pytest.approx([s / 2 for s in props[name]["scale"][:2]])


def test_ball_blocks_return_only_when_it_bounces_in_his_way():
    props = config_props()
    base = {name: props[name]["position"] for name in PARTS}
    for hoop_x, expected in ((4.191, False), (2.2002, True)):
        hoop = (hoop_x, 0.0, 3.048)
        stand = hoop_standoff(hoop, base[brunson.TORSO])
        back = list(reversed(walk_path((0, 0, 0), (stand[0] - base[brunson.TORSO][0], stand[1], 0))))
        assert ball_blocks_return(hoop, base, brunson.PART_HALF_WIDTHS_M, back) is expected


@pytest.mark.parametrize("config", scenes())
def test_layup_stays_clear_of_every_obstacle_in_the_config(config):
    """Every pose the layup sets, in plan, against walls, stands, towers and arm bases."""
    props, obstacles = scene(config)
    assert "wall_left" in obstacles and "wall_right" in obstacles and "pick-arm" in obstacles
    world = FakeWorld(GRAB_PATH, props)
    result, _, _ = run_layup(world)
    assert result["scored"] is True
    placed = [c for c in world.calls if c["command"] == "set_prop_pose"]
    assert len(placed) > 100
    for call in placed:
        name = call["prop"]
        x, y, _ = call["position"]
        hx, hy = (BALL_RADIUS_M, BALL_RADIUS_M) if name == "ball" else [s / 2 for s in props[name]["scale"][:2]]
        for obstacle, (x0, x1, y0, y1) in obstacles.items():
            apart = x + hx + MARGIN_M <= x0 or x - hx - MARGIN_M >= x1 or y + hy + MARGIN_M <= y0 or y - hy - MARGIN_M >= y1
            assert apart, f"{name} at ({x:.2f}, {y:.2f}) is within {MARGIN_M} m of {obstacle}"


@pytest.mark.parametrize("config", scenes())
def test_layup_scores_and_every_part_ends_where_it_started(config):
    props, _ = scene(config)
    world = FakeWorld(GRAB_PATH, props)
    start = {name: list(props[name]["position"]) for name in PARTS}
    result, stages, layup = run_layup(world)
    hoop = hoop_from_court(props["court"]["position"], start[brunson.TORSO])

    assert result["brunson"] is True and result["layup"] is True
    assert result["grabbed"] is True and result["scored"] is True
    assert result["hoop"] == pytest.approx(hoop) and result["hoop_from"] == "court"
    assert json.loads(json.dumps(result)) == result  # plain JSON types
    for name in PARTS:
        assert world.poses[name] == pytest.approx(start[name]), name

    ball = [c["position"] for c in world.calls if c["command"] == "set_prop_pose" and c["prop"] == "ball"]
    assert any(p == pytest.approx(hoop, abs=0.02) for p in ball)  # through the rim centre
    # every part reached the jump height together, and never went below the floor it started on
    for name in PARTS:
        zs = [c["position"][2] for c in world.calls if c["command"] == "set_prop_pose" and c["prop"] == name]
        assert max(zs) == pytest.approx(start[name][2] + brunson.JUMP_HEIGHT_M)
        assert min(zs) == pytest.approx(start[name][2])
    # the ball's highest point is the top of the shot, above the rim
    assert max(p[2] for p in ball) == pytest.approx(hoop[2] + brunson.SHOT_APEX_ABOVE_RIM_M)

    expected = ["walk", "wait", "carry", "jump", "shot", "release"] + (["rebound"] if result["rebound"] else []) + ["back", "done"]
    assert stages == expected
    assert layup.stage == "done"
    assert set(stages) <= set(brunson.STAGES)
    if result["rebound"]:
        # he carried it home: it ends under his hand at the start
        assert ball[-1] == pytest.approx(hand_position(start[HAND_ARM]))
    else:
        # the last thing done to the ball was the release below the rim
        assert ball[-1] == pytest.approx((hoop[0], hoop[1], hoop[2] - brunson.SHOT_RELEASE_BELOW_RIM_M))


def test_layup_gives_up_when_the_ball_never_comes_and_returns_home():
    world = FakeWorld([(1.5, 0.9, 0.5)])
    start = {name: list(pos) for name, pos in world.poses.items() if name in PARTS}
    result, stages, _ = run_layup(world)

    assert result["grabbed"] is False and result["scored"] is False and result["rebound"] is False
    assert "never came" in result["summary"]
    assert world.ball_set is None
    assert stages == ["walk", "wait", "back", "done"]
    assert json.loads(json.dumps(result)) == result
    for name in PARTS:
        assert world.poses[name] == pytest.approx(start[name])


def test_layup_uses_a_given_hoop_and_falls_back_to_the_default_without_a_court():
    result, _, _ = run_layup(FakeWorld(GRAB_PATH), hoop=(4.0, 0.2, 3.0))
    assert result["hoop"] == [4.0, 0.2, 3.0] and result["hoop_from"] == "argument" and result["scored"] is True

    result, _, _ = run_layup(FakeWorld(GRAB_PATH, court=False))
    assert result["hoop"] == pytest.approx(brunson.DEFAULT_HOOP_M) and result["hoop_from"] == "default"


def test_layup_timing_for_the_wiring():
    """The numbers posted for #29: how long each stage takes with the ball grabbed at once."""
    for config in [p.values[0] for p in scenes()]:
        props, _ = scene(config)
        clock = FakeClock()
        marks = []
        layup = Layup(FakeWorld([(1.5, -0.3, 0.5)], props), sleep=clock.sleep, clock=clock,
                      on_stage=lambda s: marks.append((s, round(clock.now, 2))))
        result = asyncio.run(layup.run())
        print(marks, result["time_s"], result["summary"])
        assert 5 < result["time_s"] < 30
