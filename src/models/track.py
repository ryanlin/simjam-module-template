"""Keep the ball centred in the wrist camera image by turning the arm.

The UR5e is used as a pan-tilt head: joint 0 (shoulder pan) turns the camera
left and right, joint 3 (wrist 1) tilts it up and down, and the other joints
stay at the home pose.

`Tracker` is pure arithmetic: give it where the ball is in the image and the
arm's current joints, and it returns the joint targets to send. `send_targets`
and `go_home` are the only functions that talk to the arm.
"""

import math
from typing import List, Optional, Sequence, Tuple

# Home pose in degrees: camera faces +x, tilted 7 degrees down.
HOME_JOINTS_DEG: Tuple[float, ...] = (180.0, -90.0, 90.0, -173.0, -90.0, 0.0)

PAN_JOINT = 0    # increasing it turns the camera toward image-left
TILT_JOINT = 3   # increasing it tilts the camera down

# How far each joint may move from home, in degrees. Direct joint commands
# ignore obstacles, so these keep the arm clear of the floor and itself.
PAN_RANGE_DEG = 60.0
TILT_RANGE_DEG = 60.0

TILT_GAIN = 0.8         # the fast break (#36) sends the ball up to the rim, so the tilt has to keep up
LEAD_S = 0.25           # how far ahead of the ball's sideways motion to aim
IMAGE_AGE_S = 0.1       # how old a camera image is by the time we have it
ANGLE_TRUST = 0.6       # share of each sighting's surprise applied to the ball's estimated angle
RATE_TRUST = 0.35       # ... and to its estimated turning rate
JUMP_DEG = 20.0         # a sighting this far from the prediction means the ball changed course
SLEW_DEG_S = 60.0       # fastest the pan target may move; the ball itself needs about 35
MAX_RATE_DEG_S = 90.0   # the ball's rate estimate is kept within this
COAST_S = 0.6           # after losing the ball, keep following the prediction this long
RETURN_STEP_DEG = 12.0  # then step back toward home this much per call, to find it again


def pixel_to_angles(u: float, v: float, fx: float, fy: float, cx: float, cy: float) -> Tuple[float, float]:
    """Angles from the image centre to pixel (u, v), in degrees.

    Returns (left, down): positive when the pixel is left of centre and below
    centre, which are the directions that increase the pan and tilt joints.
    """
    return (math.degrees(math.atan2(cx - u, fx)), math.degrees(math.atan2(v - cy, fy)))


class Tracker:
    """Turns ball sightings into joint targets.

    It keeps an estimate of the pan angle that would centre the ball and how
    fast that angle is changing, corrects both a little with each sighting,
    and aims the arm where the ball will be `lead_s` from now. Reacting to each
    sighting directly makes the arm oscillate, because images arrive late.
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        home_deg: Sequence[float] = HOME_JOINTS_DEG,
        lead_s: float = LEAD_S,
        *,
        pan_range_deg: Optional[float] = None,
        tilt_range_deg: Optional[float] = None,
        pan_sign: float = 1.0,
        tilt_sign: float = 1.0,
    ) -> None:
        """pan_range_deg, tilt_range_deg: how far each joint may move from home (None: the
        module's PAN_RANGE_DEG and TILT_RANGE_DEG). pan_sign, tilt_sign: -1 for an arm
        mounted so that increasing the joint turns the camera toward image-right, or up.
        """
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.home = list(home_deg)
        self.lead_s = lead_s
        self.pan_range_deg = PAN_RANGE_DEG if pan_range_deg is None else float(pan_range_deg)
        self.tilt_range_deg = TILT_RANGE_DEG if tilt_range_deg is None else float(tilt_range_deg)
        self.pan_sign = 1.0 if pan_sign >= 0 else -1.0
        self.tilt_sign = 1.0 if tilt_sign >= 0 else -1.0
        self.reset()

    def reset(self) -> None:
        """Forget the ball. Call at the start of every run."""
        self._angle: Optional[float] = None   # pan angle that would centre the ball
        self._rate = 0.0                      # how fast that angle is changing, deg/s
        self._time: Optional[float] = None    # when the estimate was last advanced
        self._last_seen: Optional[float] = None
        self._last_pan: Optional[Tuple[float, float]] = None  # (time, pan joint) at the previous call
        self._command: Optional[Tuple[float, float]] = None   # (time, pan target) last returned

    @property
    def rate_deg_s(self) -> float:
        return self._rate

    def step(self, pixel: Optional[Tuple[float, float]], joints_deg: Sequence[float], now_s: float) -> List[float]:
        """Joint targets, in degrees, for this moment.

        pixel       (u, v) of the ball in the wrist image, or None if not seen
        joints_deg  the arm's joint positions, read at about the same time as the image
        now_s       a clock in seconds; only differences matter
        """
        pan, tilt = joints_deg[PAN_JOINT], joints_deg[TILT_JOINT]
        target = list(self.home)
        target[TILT_JOINT] = tilt

        # The image is a little old. Estimate where the arm pointed when it was taken.
        pan_rate = 0.0
        if self._last_pan is not None and now_s > self._last_pan[0]:
            pan_rate = (pan - self._last_pan[1]) / (now_s - self._last_pan[0])
        self._last_pan = (now_s, pan)
        pan_at_image = pan - pan_rate * IMAGE_AGE_S

        # Advance the estimate to now.
        if self._angle is not None and self._time is not None:
            self._angle += self._rate * (now_s - self._time)

        if pixel is not None:
            left, down = pixel_to_angles(pixel[0], pixel[1], self.fx, self.fy, self.cx, self.cy)
            seen_angle = pan_at_image + self.pan_sign * left
            if self._angle is None or self._time is None:
                self._angle, self._rate = seen_angle, 0.0
            else:
                dt = now_s - self._time
                surprise = seen_angle - self._angle
                if abs(surprise) > JUMP_DEG:
                    # The ball changed course (it came off a wall): start again from here.
                    self._angle, self._rate = seen_angle, 0.0
                elif dt > 0:
                    self._angle += ANGLE_TRUST * surprise
                    self._rate += RATE_TRUST * surprise / dt
                    self._rate = max(-MAX_RATE_DEG_S, min(MAX_RATE_DEG_S, self._rate))
            self._last_seen = now_s
            target[TILT_JOINT] = tilt + self.tilt_sign * TILT_GAIN * down

        self._time = now_s
        lost_for = None if self._last_seen is None else now_s - self._last_seen
        if self._angle is not None and lost_for is not None and lost_for <= COAST_S:
            target[PAN_JOINT] = self._angle + self._rate * self.lead_s
        else:
            # Lost for a while, or never seen: go back toward home, where the ball passes.
            self._angle, self._rate, self._time = None, 0.0, None
            target[PAN_JOINT] = _approach(pan, self.home[PAN_JOINT], RETURN_STEP_DEG)
            target[TILT_JOINT] = _approach(tilt, self.home[TILT_JOINT], RETURN_STEP_DEG)

        # Move the pan target smoothly. A target that jumps makes the arm swing fast, and a
        # fast-swinging arm blurs where each (slightly old) image was taken from, which
        # makes the next estimate jump too.
        if self._command is not None and now_s > self._command[0]:
            target[PAN_JOINT] = _approach(self._command[1], target[PAN_JOINT], SLEW_DEG_S * (now_s - self._command[0]))
        elif self._command is None:
            target[PAN_JOINT] = _approach(pan, target[PAN_JOINT], SLEW_DEG_S * 0.15)
        target[PAN_JOINT] = _clamp(target[PAN_JOINT], self.home[PAN_JOINT], self.pan_range_deg)
        self._command = (now_s, target[PAN_JOINT])
        target[TILT_JOINT] = _clamp(target[TILT_JOINT], self.home[TILT_JOINT], self.tilt_range_deg)
        return target


def _clamp(value: float, centre: float, half_range: float) -> float:
    return max(centre - half_range, min(centre + half_range, value))


def _approach(value: float, goal: float, max_step: float) -> float:
    return value + max(-max_step, min(max_step, goal - value))


async def send_targets(arm, joints_deg: Sequence[float]) -> None:
    """Point the arm at these joint targets without waiting for it to arrive."""
    await arm.do_command({"command": "set_joint_targets_radians", "values": [math.radians(j) for j in joints_deg]})


async def go_home(arm, home_deg: Sequence[float] = HOME_JOINTS_DEG) -> None:
    """Move to the home pose and wait until the arm is there."""
    from viam.proto.component.arm import JointPositions

    await arm.move_to_joint_positions(JointPositions(values=list(home_deg)))
