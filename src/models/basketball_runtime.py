"""Play the basketball choreography through an injected world's DoCommands.

This module places scripted props; it does not simulate basketball physics,
steer a camera arm, or score footage.  The caller owns those responsibilities
and may observe each applied frame through ``on_frame``.  Nothing connects to
Viam on import, and these functions never start or pause a simulator.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import math
from typing import Any, Protocol

from .basketball_play import DURATION_S, PlayFrame, frame_at


class World(Protocol):
    """The small world interface needed by scene playback."""

    async def do_command(self, command: dict[str, Any]) -> Mapping[str, Any]:
        ...


FrameCallback = Callable[[float, PlayFrame], Awaitable[None]]
Sleep = Callable[[float], Awaitable[None]]


def _positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _sim_time(status: Mapping[str, Any]) -> float:
    if status.get("playing") is False:
        raise RuntimeError("Basketball playback requires a playing world; the simulator is paused")
    raw = status.get("sim_time_s")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RuntimeError("World status must provide a numeric sim_time_s")
    value = float(raw)
    if not math.isfinite(value):
        raise RuntimeError("World status returned a non-finite sim_time_s")
    return value


async def _apply_frame(world: World, frame: PlayFrame) -> None:
    # Pose commands reset prop velocity.  These are deliberate kinematic moves,
    # not forces or a physical ball trajectory.
    for name, pose in frame.poses.items():
        await world.do_command({
            "command": "set_prop_pose",
            "prop": name,
            "position": list(pose.position),
            "orientation_wxyz": list(pose.orientation_wxyz),
        })


async def reset_scene(world: World, *, wall_timeout_s: float = 20.0) -> None:
    """Reset the world, then explicitly restore all seven scripted props.

    Applies the same ``frame_at(0)`` on every reset, even when an imported
    asset's configured spawn differs.  Bounds the entire operation, including
    world RPCs.  Cancellation propagates and leaves no playback task running.
    """
    wall_timeout_s = _positive_finite(wall_timeout_s, "wall_timeout_s")

    async def reset() -> None:
        await world.do_command({"command": "reset"})
        await _apply_frame(world, frame_at(0))

    try:
        await asyncio.wait_for(reset(), timeout=wall_timeout_s)
    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            f"Basketball scene reset exceeded {wall_timeout_s:g} seconds of wall time"
        ) from exc


async def play_scene(
    world: World,
    *,
    sleep: Sleep = asyncio.sleep,
    rate_hz: float = 20.0,
    duration_s: float = DURATION_S,
    on_frame: FrameCallback | None = None,
    wall_timeout_s: float = 20.0,
) -> None:
    """Apply a scripted play using elapsed simulator time, never wall time.

    ``rate_hz`` is the maximum wall-clock polling rate.  ``on_frame`` is awaited
    after every applied frame, including the initial and exact final frames.
    A simulator time jump clamps to ``duration_s`` so the final pose is never
    skipped.  ``duration_s`` may be shortened but not exceed the choreography.

    Explicitly paused, backwards, missing, or non-finite clocks fail.  A frozen
    or too-slow clock, hung world call, callback, or injected sleep is bounded
    by the total ``wall_timeout_s``.  Callback errors and cancellation propagate.
    There are no detached tasks and no play/pause commands; start the simulator
    separately before calling this function.
    """
    rate_hz = _positive_finite(rate_hz, "rate_hz")
    wall_timeout_s = _positive_finite(wall_timeout_s, "wall_timeout_s")
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or not 0 <= duration_s <= DURATION_S:
        raise ValueError(f"duration_s must be finite and between 0 and {DURATION_S:g}")

    async def play() -> None:
        initial = _sim_time(await world.do_command({"command": "status"}))
        previous = initial
        applied_elapsed = -1.0
        while True:
            elapsed = min(duration_s, previous - initial)
            if elapsed != applied_elapsed:
                frame = frame_at(elapsed)
                await _apply_frame(world, frame)
                if on_frame is not None:
                    await on_frame(elapsed, frame)
                applied_elapsed = elapsed
            if elapsed >= duration_s:
                return
            await sleep(1.0 / rate_hz)
            current = _sim_time(await world.do_command({"command": "status"}))
            if current < previous:
                raise RuntimeError("Simulator time moved backwards during basketball playback")
            previous = current

    try:
        await asyncio.wait_for(play(), timeout=wall_timeout_s)
    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            f"Basketball playback exceeded {wall_timeout_s:g} seconds of wall time; "
            "the simulator clock may be stalled or too slow, or a world call/callback did not finish"
        ) from exc
