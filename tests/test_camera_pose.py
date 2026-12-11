import math

import pytest

from models.camera_pose import camera_axes, world_to_camera
from models.scoring import project_to_pixel


def test_camera_facing_plus_x_has_right_toward_minus_y_and_down_toward_minus_z():
    right, down, forward = camera_axes((1, 0, 0))
    assert right == pytest.approx((0, -1, 0))
    assert down == pytest.approx((0, 0, -1))
    assert forward == pytest.approx((1, 0, 0))


def test_axes_are_unit_length_and_perpendicular_when_tilted():
    right, down, forward = camera_axes((0.94, 0.1, -0.342))
    for a in (right, down, forward):
        assert math.sqrt(sum(c * c for c in a)) == pytest.approx(1)
    assert sum(r * d for r, d in zip(right, down)) == pytest.approx(0)
    assert sum(r * f for r, f in zip(right, forward)) == pytest.approx(0)
    assert right[2] == pytest.approx(0)  # no roll: right stays level


def test_point_straight_ahead_is_on_the_optical_axis():
    assert world_to_camera((2, 0, 1), (0, 0, 1), (1, 0, 0), offset_m=(0, 0, 0)) == pytest.approx((0, 0, 2))


def test_world_plus_y_is_image_left_and_world_up_is_image_up():
    x, y, z = world_to_camera((2, 0.5, 1.3), (0, 0, 1), (1, 0, 0), offset_m=(0, 0, 0))
    assert x == pytest.approx(-0.5)   # left of centre
    assert y == pytest.approx(-0.3)   # above centre
    assert z == pytest.approx(2)


def test_camera_offset_is_applied_along_the_camera_axes():
    # 0.15 m along "down" puts the camera 0.15 m below the end effector when level
    point = world_to_camera((1, 0, 0.85), (0, 0, 1), (1, 0, 0), offset_m=(0, 0.15, 0.03))
    assert point == pytest.approx((0, 0, 0.97))


def test_matches_a_measurement_from_the_machine():
    # Arm at pan 180, tilt -160: end effector at (0.520, 0.133, 0.647) m pointing
    # (0.94, 0, -0.342). The ball at (1.5, 0.3, 0.6) was seen left of centre, near the top.
    point = world_to_camera((1.5, 0.3, 0.6), (0.520, 0.133, 0.647), (0.94, 0.0, -0.342))
    u, v = project_to_pixel(point, 457, 457, 320, 240)
    assert 200 < u < 320
    assert 0 < v < 120
