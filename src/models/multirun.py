"""The multi-camera run: every camera follows the ball, one of them is "active".

Used by the simjam-test service when its `cameras` attribute is set (#29).
Without that attribute the service runs the single-arm task as before.

Each loop:

    1. every camera looks for the ball and its arm turns to follow it (multicam.py)
    2. the director picks the active camera, and moves to another one when the
       active camera has not seen the ball for `lose_after_s` (director.py)
    3. the simulator's true ball position is projected into the active
       camera's image, and the check records whether it is in the central region

Scoring starts once the active camera has had the ball in the region a few
checks in a row. If `layup` is on, the Brunson figure's layup (brunson.py)
starts at that moment and the run is scored until it finishes.

With `play` set to "fast_break" (#36) the order is the other way round: the
fast break is launched first, because the ball starts at half court where no
camera can find it, and the cameras lock on as he brings it into range. The
run is then scored until the play finishes, and passes only if he scored.

Nothing here imports the Viam SDK: the world, arms and cameras are passed in,
so the whole run is tested with fakes.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from models import brunson, live_view, multicam, scoring
from models.camera_pose import world_to_camera
from models.director import Director

LOCK_SAMPLES = 3    # checks in a row with the ball in the region before scoring starts
MAX_WALL_S = 120.0  # give up if the simulator clock stops advancing

# Defaults for the multi-camera run. They are looser than the single-arm task's,
# because the active camera may be without the ball for `lose_after_s` before a switch.
MIN_FRACTION = 0.75
MAX_GAP_S = 3.0
LOSE_AFTER_S = 2.0
WINDOW_S = 12.0     # shortest scored stretch: one 2 s wait before a switch must still leave 75% in frame
MAX_WINDOW_S = 40.0
ACQUIRE_S = 3.0
MIN_LOOP_HZ = 3.0


@dataclass
class View:
    """One camera that takes part, and the arm that turns it (None if it can't move)."""

    name: str
    camera: Any
    arm: Any = None
    last_resort: bool = False
    home_deg: Optional[Sequence[float]] = None
    pan_sign: float = 1.0
    tilt_sign: float = 1.0
    # Where the arm's base stands in the world, in metres. An arm reports its end pose
    # from its own base, so scoring a camera on an arm that isn't at the world origin needs this.
    base_m: Sequence[float] = (0.0, 0.0, 0.0)


@dataclass
class Params:
    ball: str = "ball"
    track: bool = True
    switch: bool = True
    layup: bool = False
    play: str = "layup"   # "layup" (with `layup` on), or "fast_break"
    hoop: Optional[Sequence[float]] = None
    lose_after_s: float = LOSE_AFTER_S
    region_fraction: float = scoring.REGION_FRACTION
    min_fraction: float = MIN_FRACTION
    max_gap_s: float = MAX_GAP_S
    window_s: float = WINDOW_S
    max_window_s: float = MAX_WINDOW_S
    acquire_s: float = ACQUIRE_S
    min_loop_hz: float = MIN_LOOP_HZ


@dataclass
class _Lens:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


async def _lens(camera) -> _Lens:
    p = (await camera.get_properties()).intrinsic_parameters
    return _Lens(p.focal_x_px, p.focal_y_px, p.center_x_px, p.center_y_px, p.width_px, p.height_px)


def _check(
    view: View,
    lens: _Lens,
    ball_m: Sequence[float],
    end,
    sighting,
    region_fraction: float,
) -> Tuple[bool, Optional[float]]:
    """Is the ball in the central region of this camera's image, and how far from the centre?

    A camera on an arm is checked against the simulator's true ball position,
    using the arm's end pose. A camera with no arm has no pose we can read, so
    it is checked against what it detected.
    """
    if view.arm is not None and end is not None:
        end_m = (
            end.x / 1000 + view.base_m[0],
            end.y / 1000 + view.base_m[1],
            end.z / 1000 + view.base_m[2],
        )
        point = world_to_camera(ball_m, end_m, (end.o_x, end.o_y, end.o_z))
        pixel = scoring.project_to_pixel(point, lens.fx, lens.fy, lens.cx, lens.cy)
    else:
        pixel = (sighting[0], sighting[1]) if sighting else None
    if pixel is None:
        return False, None
    inside = scoring.in_region(pixel[0], pixel[1], lens.width, lens.height, region_fraction)
    return inside, scoring.pixel_error(pixel[0], pixel[1], lens.width, lens.height)


async def _safe_end(arm):
    try:
        return await arm.get_end_position()
    except Exception:
        return None


async def run_multi(
    world,
    views: Sequence[View],
    params: Params,
    *,
    trace: Optional[list] = None,
    clock: Callable[[], float] = time.monotonic,
    make_layup: Optional[Callable[[], Any]] = None,
    make_play: Optional[Callable[[], Any]] = None,
) -> dict:
    """Run the multi-camera task once. Returns {"passed", "summary", "metrics"}."""
    if not views:
        return scoring.failure("no cameras configured")

    detection_options = {"track": params.track}
    if params.play == "three_on_three":
        from models.detect import find_three_on_three_ball
        detection_options["detect"] = find_three_on_three_ball
    fast_break = params.play in {"fast_break", "three_on_three"}
    play = None
    if fast_break:
        # Launch before anything else: it is a world reset, which sends the arms home
        # and may restart the simulator clock that the loop below measures from.
        if make_play is not None:
            play = make_play()
        elif params.play == "three_on_three":
            from models.three_on_three import ThreeOnThree
            play = ThreeOnThree(world, params.ball, hoop=params.hoop)
        else:
            play = brunson.FastBreak(world, params.ball, hoop=params.hoop)
        await play.launch()

    lenses = {v.name: lens for v, lens in zip(views, await asyncio.gather(*(_lens(v.camera) for v in views)))}
    rigs = list(await asyncio.gather(*(
        multicam.make_rig(v.name, v.camera, v.arm, home_deg=v.home_deg, pan_sign=v.pan_sign, tilt_sign=v.tilt_sign)
        for v in views
    )))
    by_name = {v.name: v for v in views}
    armed = [v for v in views if v.arm is not None]
    director = Director(
        [v.name for v in views if not v.last_resort],
        last_resort=[v.name for v in views if v.last_resort],
        lose_after_s=params.lose_after_s,
        switching=params.switch,
    )
    if make_layup is None:
        make_layup = lambda: brunson.Layup(world, params.ball, hoop=params.hoop)  # noqa: E731

    samples: List[scoring.Sample] = []
    layup_task: Optional[asyncio.Future] = None
    layup_result: Optional[dict] = None
    in_a_row = 0
    acquired_at: Optional[float] = None
    seen_once = False
    loops = 0
    elapsed = 0.0

    start = float((await world.do_command({"command": "status"}))["sim_time"])
    wall_start = clock()
    now, now_wall = 0.0, wall_start
    if play is not None:
        layup_task = asyncio.ensure_future(play.run())

    try:
        while True:
            # The trackers only need time differences, so estimate "now" before the reads.
            estimate = now + (clock() - now_wall)
            got = await asyncio.gather(
                multicam.step_all(rigs, estimate, **detection_options),
                world.do_command({"command": "get_prop_pose", "prop": params.ball}),
                world.do_command({"command": "status"}),
                *(_safe_end(v.arm) for v in armed),
            )
            sightings, ball, status = got[0], got[1], got[2]
            ends = {v.name: end for v, end in zip(armed, got[3:])}
            now, now_wall = float(status["sim_time"]) - start, clock()
            loops += 1
            if now_wall - wall_start > MAX_WALL_S:
                return scoring.failure(f"timed out: the simulator clock only reached {now:.1f} s in {MAX_WALL_S:.0f} s")

            seen_once = seen_once or any(s is not None for s in sightings.values())
            active = director.update(now, sightings)
            live_view.set_active(active)  # what the director camera shows (models/director_cam.py)
            inside, error = False, None
            if active is not None:
                inside, error = _check(
                    by_name[active], lenses[active], ball["pose"]["position"], ends.get(active),
                    sightings.get(active), params.region_fraction,
                )

            if trace is not None:
                seen = ",".join(name for name, s in sightings.items() if s is not None) or "none"
                trace.append(
                    f"t={now:5.2f}  active {active or 'none':20s} {'in ' if inside else 'OUT'}  sees: {seen}"
                    f"  {'locking' if acquired_at is None else 'scoring'}"
                )

            if acquired_at is None:
                # Lock on first: scoring starts once the active camera has held the ball a few checks.
                locked = inside and active is not None and sightings.get(active) is not None
                in_a_row = in_a_row + 1 if locked else 0
                if in_a_row >= LOCK_SAMPLES:
                    acquired_at = now
                    if params.layup and not fast_break:
                        layup_task = asyncio.ensure_future(make_layup().run())
                elif now > params.acquire_s:
                    if not seen_once:
                        return scoring.failure(f"no camera found the ball within {params.acquire_s:.1f} s")
                    return scoring.failure(f"saw the ball but could not lock on within {params.acquire_s:.1f} s")
                continue

            elapsed = now - acquired_at
            layup_done = layup_task is None or layup_task.done()
            if (elapsed > params.window_s and layup_done) or elapsed > params.max_window_s:
                break
            samples.append((elapsed, inside, error))
    finally:
        await multicam.stop_all(rigs)
        if layup_task is not None:
            if layup_task.done() and not layup_task.cancelled() and layup_task.exception() is None:
                layup_result = layup_task.result()
            elif not layup_task.done():
                layup_task.cancel()
                await asyncio.gather(layup_task, return_exceptions=True)
        if params.track:
            await multicam.home_all(rigs)

    scored_s = max(elapsed, params.window_s)
    result = scoring.score(
        samples,
        min_fraction=params.min_fraction,
        max_gap_s=params.max_gap_s,
        window_s=scored_s,
        min_samples=max(1, int(params.min_loop_hz * scored_s)),
    )
    metrics: Dict[str, Any] = result["metrics"]
    metrics["acquire_s"] = round(acquired_at or 0.0, 2)
    metrics["loop_hz"] = round(loops / max(clock() - wall_start, 1e-6), 1)
    metrics["cameras"] = [v.name for v in views]
    metrics.update(director.summary())
    if fast_break:
        scored = bool(layup_result and layup_result.get("scored"))
        metrics["three_on_three_scored" if params.play == "three_on_three" else "fast_break_scored"] = scored
        metrics["three_on_three_time_s" if params.play == "three_on_three" else "fast_break_time_s"] = float(layup_result["time_s"]) if layup_result else None
        if result["passed"] and not scored:
            result["passed"] = False
            label = "3-on-3 possession" if params.play == "three_on_three" else "fast break"
            result["summary"] = f"the cameras kept the ball in frame, but the {label} did not finish: " + (
                layup_result["summary"] if layup_result else "it was still running when scoring stopped"
            )
    elif params.layup:
        metrics["layup_grabbed"] = bool(layup_result and layup_result.get("grabbed"))
        metrics["layup_scored"] = bool(layup_result and layup_result.get("scored"))
    if result["passed"]:
        result["summary"] += f", {metrics.get('switches', 0)} camera switch(es), ended on {metrics.get('active_camera')}"
    return result
