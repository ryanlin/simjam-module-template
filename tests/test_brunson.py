import asyncio
import json
import pathlib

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

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "machine-configs" / "isaac.json"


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

    def __init__(self, ball_path):
        props = config_props()
        self.poses = {name: list(props[name]["position"]) for name in PARTS}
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
