"""Checks on the Jalen Brunson figure in machine-configs/isaac.json (issue #13).

The figure is scenery. These tests keep it from changing the task: it has to
stay out of the ball's way, stay put, and not look like the ball.
"""

import json
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parent.parent / "machine-configs" / "isaac-bounce.json"  # the bouncing-ball scene, kept but no longer on the machine (#36)

# The ball's path (issue #3): x stays at 1.5 m. Radius 0.119 m, a regulation basketball (#24).
BALL_X_M = 1.5
BALL_RADIUS_M = 0.119
CLEARANCE_M = 0.25
HEIGHT_M = 1.88  # he is listed at 6 ft 2 in


def props():
    config = json.loads(CONFIG.read_text())
    world = next(c for c in config["components"] if c["name"] == "sim-world")
    return world["attributes"]["props"]


def figure():
    return [p for p in props() if p["name"].startswith("brunson_")]


def extent(prop, axis):
    """(low, high) of a cube prop along an axis, in metres."""
    half = prop["size"] * prop["scale"][axis] / 2
    return prop["position"][axis] - half, prop["position"][axis] + half


def test_the_figure_is_there():
    assert len(figure()) == 6


@pytest.mark.parametrize("prop", figure(), ids=lambda p: p["name"])
def test_each_part_is_a_fixed_cube(prop):
    assert prop["type"] == "cube"
    assert prop["fixed"] is True


@pytest.mark.parametrize("prop", figure(), ids=lambda p: p["name"])
def test_each_part_is_clear_of_the_ball(prop):
    nearest_x, _ = extent(prop, 0)
    assert nearest_x - (BALL_X_M + BALL_RADIUS_M) >= CLEARANCE_M


@pytest.mark.parametrize("prop", figure(), ids=lambda p: p["name"])
def test_no_part_is_ball_orange(prop):
    # The ball is saturated orange. A part counts as orange if red is strong
    # and well above both green and blue.
    r, g, b = prop["color"]
    assert not (r > 0.55 and r - b > 0.35 and r - g > 0.12)


def test_it_stands_on_the_floor_at_his_height():
    lows, highs = zip(*(extent(p, 2) for p in figure()))
    assert min(lows) == pytest.approx(0.0, abs=1e-9)
    assert max(highs) == pytest.approx(HEIGHT_M, abs=1e-9)


def test_it_does_not_touch_the_walls():
    walls = [p for p in props() if p["name"].startswith("wall_")]
    for part in figure():
        for wall in walls:
            apart = any(
                extent(part, axis)[1] < extent(wall, axis)[0]
                or extent(wall, axis)[1] < extent(part, axis)[0]
                for axis in range(3)
            )
            assert apart, f"{part['name']} overlaps {wall['name']}"
