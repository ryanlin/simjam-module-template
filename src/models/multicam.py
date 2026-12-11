"""Several camera arms follow the ball at once.

A `Rig` is one camera, the arm it is mounted on (if any) and that arm's
`track.Tracker`. `step_all` runs one loop iteration for every rig at the same
time: read the colour image, find the ball, read the joints, work out the
targets and send them without waiting for the arm's reply. A rig that fails is
reported as None for that step and the others carry on.

Nothing here knows the arms' names, positions or home poses: the caller passes
each rig's home pose (or the arm's joints when the rig is made are used) and,
for an arm mounted the other way round, its pan and tilt signs.

    rigs = [await make_rig("wrist-cam", camera, arm, home_deg=[...]), ...]
    try:
        while running:
            seen = await step_all(rigs, sim_time)   # {"wrist-cam": (u, v, radius) or None, ...}
    finally:
        await stop_all(rigs)
        await home_all(rigs)
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from viam.logging import getLogger

from models import track as _track
from models.detect import find_ball, read_rgb_image

LOGGER = getLogger(__name__)

Sighting = Optional[Tuple[float, float, float]]  # (u, v, radius_px) or None

RIG_TIMEOUT_S = 2.0    # longest one rig's step may take before it is given up on for this loop
HOME_TIMEOUT_S = 15.0  # longest one arm may take to get home before the others stop waiting


@dataclass
class Rig:
    name: str                               # the camera's name; the key used in results
    camera: Any                             # Viam Camera (anything with get_images / get_properties)
    arm: Any = None                         # Viam Arm, or None for a camera that cannot move
    tracker: Optional[_track.Tracker] = None  # None when arm is None
    last_error: Optional[BaseException] = None  # why the last step or send failed; None when fine
    _sending: Optional["asyncio.Future"] = field(default=None, repr=False)  # the send in flight
    _step_failing: bool = field(default=False, repr=False)  # already logged: don't log every loop
    _send_failing: bool = field(default=False, repr=False)


async def make_rig(
    name: str,
    camera: Any,
    arm: Any = None,
    *,
    home_deg: Optional[Sequence[float]] = None,
    pan_sign: float = 1.0,
    tilt_sign: float = 1.0,
    pan_range_deg: Optional[float] = None,
    tilt_range_deg: Optional[float] = None,
) -> Rig:
    """Build a rig, reading the camera's intrinsics for its tracker.

    home_deg is the pose the arm tracks around and returns to. If it is None the
    arm's joint positions right now are used, so call this with the arm at home.
    A rig with no arm has no tracker and only detects.
    """
    if arm is None:
        return Rig(name=name, camera=camera)
    if home_deg is None:
        properties, joints = await asyncio.gather(camera.get_properties(), arm.get_joint_positions())
        home_deg = list(joints.values)
    else:
        properties = await camera.get_properties()
    k = properties.intrinsic_parameters
    tracker = _track.Tracker(
        k.focal_x_px,
        k.focal_y_px,
        k.center_x_px,
        k.center_y_px,
        home_deg=home_deg,
        pan_sign=pan_sign,
        tilt_sign=tilt_sign,
        pan_range_deg=pan_range_deg,
        tilt_range_deg=tilt_range_deg,
    )
    return Rig(name=name, camera=camera, arm=arm, tracker=tracker)


async def step_all(
    rigs: Sequence[Rig],
    now_s: float,
    *,
    track: bool = True,
    detect: Callable[..., Sighting] = find_ball,
) -> Dict[str, Sighting]:
    """One loop iteration for every rig, concurrently. Returns each camera's sighting by name.

    now_s is the clock the trackers use (simulator seconds); only differences matter.
    With track=False, or for a rig with no arm, the ball is only looked for.
    A rig whose camera or arm raises, or takes longer than RIG_TIMEOUT_S, gets None.
    """
    sightings = await asyncio.gather(*(_step_guarded(rig, now_s, track, detect) for rig in rigs))
    return {rig.name: seen for rig, seen in zip(rigs, sightings)}


async def home_all(rigs: Sequence[Rig]) -> None:
    """Cancel in-flight sends and move every arm to its home pose, concurrently.

    Waits until the arms are there. An arm that fails is logged and does not stop the others.
    """
    await stop_all(rigs)
    armed = [rig for rig in rigs if rig.arm is not None and rig.tracker is not None]
    for rig in armed:
        rig.tracker.reset()
    results = await asyncio.gather(
        *(asyncio.wait_for(_track.go_home(rig.arm, rig.tracker.home), HOME_TIMEOUT_S) for rig in armed),
        return_exceptions=True,
    )
    for rig, result in zip(armed, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            rig.last_error = result
            LOGGER.error(f"{rig.name}: could not return the arm to home: {result!r}")


async def stop_all(rigs: Sequence[Rig]) -> None:
    """Cancel any in-flight sends. The arms stay where their last target put them."""
    pending = []
    for rig in rigs:
        if rig._sending is not None and not rig._sending.done():
            rig._sending.cancel()
            pending.append(rig._sending)
        rig._sending = None
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _step_guarded(rig: Rig, now_s: float, do_track: bool, detect: Callable[..., Sighting]) -> Sighting:
    try:
        seen = await asyncio.wait_for(_step_rig(rig, now_s, do_track, detect), RIG_TIMEOUT_S)
    except Exception as error:  # not CancelledError: cancelling the loop must still stop it
        rig.last_error = error
        if not rig._step_failing:
            rig._step_failing = True
            LOGGER.warning(f"{rig.name}: step failed, reporting no sighting until it recovers: {error!r}")
        return None
    if rig._step_failing:
        rig._step_failing = False
        rig.last_error = None
        LOGGER.info(f"{rig.name}: working again")
    return seen


async def _step_rig(rig: Rig, now_s: float, do_track: bool, detect: Callable[..., Sighting]) -> Sighting:
    moving = do_track and rig.arm is not None and rig.tracker is not None
    if moving:
        rgb, joints = await asyncio.gather(
            read_rgb_image(rig.camera, timeout=RIG_TIMEOUT_S), rig.arm.get_joint_positions()
        )
    else:
        rgb, joints = await read_rgb_image(rig.camera, timeout=RIG_TIMEOUT_S), None
    seen = detect(rgb)
    if moving:
        target = rig.tracker.step(seen[:2] if seen else None, list(joints.values), now_s)
        # Don't wait for the reply, and don't queue a second send behind a slow one.
        if rig._sending is None or rig._sending.done():
            rig._sending = asyncio.ensure_future(_track.send_targets(rig.arm, target))
            rig._sending.add_done_callback(lambda sent, rig=rig: _note_send(rig, sent))
    return seen


def _note_send(rig: Rig, sent: "asyncio.Future") -> None:
    """Collect a finished send's result so a failure is logged once, not lost or repeated."""
    if sent.cancelled():
        return
    error = sent.exception()
    if error is None:
        rig._send_failing = False
        return
    rig.last_error = error
    if not rig._send_failing:
        rig._send_failing = True
        LOGGER.warning(f"{rig.name}: could not send joint targets: {error!r}")
