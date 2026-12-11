"""Where a world point is relative to the wrist camera.

Scoring needs the ball's true position in the camera's optical frame (X right,
Y down, Z out of the lens, metres). The simulator gives the ball in the world
frame, and the arm gives its end-effector pose, so this does the conversion.

The wrist camera is mounted with the same axes as the end effector, offset
along them (see `wrist-cam`'s frame in the machine config). The arm is only
ever panned and tilted, so the camera never rolls: its right axis stays level.
"""

import math
from typing import Sequence, Tuple

Vec = Tuple[float, float, float]

# wrist-cam's frame translation relative to the end effector, in metres
CAMERA_OFFSET_M: Vec = (0.0, 0.150, 0.030)


def _cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(a: Sequence[float]) -> Vec:
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n)


def camera_axes(forward: Sequence[float]) -> Tuple[Vec, Vec, Vec]:
    """The camera's right, down and forward axes in the world frame.

    `forward` is the direction the end effector points: the o_x, o_y, o_z of
    the arm's end pose. It must not be vertical.
    """
    z = _unit(forward)
    x = _unit(_cross(z, (0.0, 0.0, 1.0)))
    y = _cross(z, x)
    return x, y, z


def world_to_camera(
    point_world_m: Sequence[float],
    end_position_m: Sequence[float],
    forward: Sequence[float],
    offset_m: Sequence[float] = CAMERA_OFFSET_M,
) -> Vec:
    """A world point expressed in the wrist camera's optical frame, in metres.

    point_world_m   the point, e.g. the ball's position from get_prop_pose
    end_position_m  the arm's end-effector position, in metres (the arm reports millimetres)
    forward         the end effector's pointing direction (o_x, o_y, o_z)
    """
    x, y, z = camera_axes(forward)
    camera = tuple(
        end_position_m[i] + offset_m[0] * x[i] + offset_m[1] * y[i] + offset_m[2] * z[i] for i in range(3)
    )
    d = tuple(point_world_m[i] - camera[i] for i in range(3))
    return (_dot(d, x), _dot(d, y), _dot(d, z))
