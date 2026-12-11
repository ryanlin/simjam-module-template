"""Jalen Brunson grabs the ball and moves with it (#21).

A scripted show, separate from the judged task. The figure from #13 is six
fixed cube props (`brunson_*`). The Isaac module has no animation, so every
move here is a `set_prop_pose` on the world, a few times a second:

    1. walk   the figure steps forward toward the ball's line, staying clear of it
    2. wait   until the ball comes past his right hand near the top of a bounce
    3. grab   the ball jumps into his hand
    4. carry  the figure and the ball move sideways together
    5. drop   he lets go: the ball falls and bounces in place
    6. back   the figure walks back to where it started

The figure's starting poses are read from the world at the start, so moving
the figure in the machine config doesn't need a code change. `reset` on the
service puts the figure and the ball back.

The pure helpers (paths, offsets, hand position, grab check) have no Viam
imports, so they are unit tested without a simulator.
"""

import asyncio
import time
from typing import Awaitable, Callable, Dict, List, Mapping, Sequence, Tuple

Vec = Tuple[float, float, float]

PARTS = (
    "brunson_leg_l",
    "brunson_leg_r",
    "brunson_torso",
    "brunson_arm_l",
    "brunson_arm_r",
    "brunson_head",
)
TORSO = "brunson_torso"
HAND_ARM = "brunson_arm_r"  # the ball is held under this arm

ARM_HALF_LENGTH_M = 0.30  # brunson_arm_r is 0.6 m long (#13)
BALL_RADIUS_M = 0.119     # a regulation basketball (#24)

APPROACH_X_M = 1.80     # torso x to walk to; the ball's line is x = 1.5, so his front stays 0.07 m clear
CARRY_DY_M = 0.50       # how far he carries the ball sideways (+y); walls are at y = +-1.1
WALK_SPEED_M_S = 0.5
CARRY_SPEED_M_S = 0.35
GRAB_WINDOW_Y_M = 0.15  # the ball must pass within this of the hand, sideways
GRAB_MIN_Z_M = 0.30     # ... and be at least this high, so the jump into the hand is short
WAIT_S = 10.0           # give up waiting for the ball after this long
HOLD_AFTER_DROP_S = 1.0
STEP_HZ = 15.0          # pose updates per second while moving


# --- pure helpers -------------------------------------------------------------

def add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def line_steps(start: Sequence[float], end: Sequence[float], speed_m_s: float, hz: float = STEP_HZ) -> List[Vec]:
    """Offsets from `start` to `end` at `speed_m_s`, one per update, ending exactly at `end`.

    The first point is one step along, not `start` itself. Returns [] when
    start and end are the same.
    """
    delta = [e - s for s, e in zip(start, end)]
    distance = sum(d * d for d in delta) ** 0.5
    if distance == 0:
        return []
    count = max(1, round(distance / speed_m_s * hz))
    return [tuple(s + d * i / count for s, d in zip(start, delta)) for i in range(1, count + 1)]  # type: ignore[misc]


def shifted(base: Mapping[str, Sequence[float]], offset: Sequence[float]) -> Dict[str, Vec]:
    """Every part's position moved by the same offset."""
    return {name: add(position, offset) for name, position in base.items()}


def hand_position(arm_position: Sequence[float]) -> Vec:
    """Where the ball sits when held: just under the bottom of the arm."""
    return (arm_position[0], arm_position[1], arm_position[2] - ARM_HALF_LENGTH_M - BALL_RADIUS_M)


def can_grab(ball: Sequence[float], hand: Sequence[float]) -> bool:
    """True when the ball is passing the hand sideways and high enough to reach."""
    return abs(ball[1] - hand[1]) <= GRAB_WINDOW_Y_M and ball[2] >= GRAB_MIN_Z_M


# --- the sequence on the machine ----------------------------------------------

class Show:
    """Runs the sequence against the world component (anything with `do_command`)."""

    def __init__(
        self,
        world,
        ball: str = "ball",
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.world = world
        self.ball = ball
        self.sleep = sleep
        self.clock = clock
        self.updates = 0

    async def _pose(self, prop: str) -> Tuple[Vec, List[float]]:
        reply = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        pose = reply.get("pose", reply)
        return tuple(pose["position"]), list(pose.get("orientation_wxyz", [1, 0, 0, 0]))  # type: ignore[return-value]

    async def _place(self, positions: Mapping[str, Sequence[float]], orientations: Mapping[str, Sequence[float]]) -> None:
        await asyncio.gather(*(
            self.world.do_command({
                "command": "set_prop_pose",
                "prop": name,
                "position": list(position),
                "orientation_wxyz": list(orientations.get(name, [1, 0, 0, 0])),
            })
            for name, position in positions.items()
        ))
        self.updates += 1

    async def _move(self, base, orientations, start: Vec, end: Vec, speed: float, carry: bool) -> None:
        """Move the figure from offset `start` to `end`, with the ball in hand if `carry`."""
        for offset in line_steps(start, end, speed):
            tick = self.clock()
            positions = shifted(base, offset)
            if carry:
                positions[self.ball] = hand_position(positions[HAND_ARM])
            await self._place(positions, orientations)
            await self.sleep(max(0.0, 1.0 / STEP_HZ - (self.clock() - tick)))

    async def run(self) -> dict:
        start = self.clock()
        names = list(PARTS)
        poses = await asyncio.gather(*(self._pose(name) for name in names))
        base = {name: position for name, (position, _) in zip(names, poses)}
        orientations = {name: orientation for name, (_, orientation) in zip(names, poses)}
        _, ball_orientation = await self._pose(self.ball)
        orientations[self.ball] = ball_orientation

        home: Vec = (0.0, 0.0, 0.0)
        forward: Vec = (APPROACH_X_M - base[TORSO][0], 0.0, 0.0)
        carried: Vec = add(forward, (0.0, CARRY_DY_M, 0.0))

        # 1. walk forward
        await self._move(base, orientations, home, forward, WALK_SPEED_M_S, carry=False)

        # 2. wait for the ball to come past the hand
        hand = hand_position(shifted(base, forward)[HAND_ARM])
        grabbed = False
        waited_from = self.clock()
        while self.clock() - waited_from < WAIT_S:
            ball, _ = await self._pose(self.ball)
            if can_grab(ball, hand):
                grabbed = True
                break
            await self.sleep(1.0 / STEP_HZ)

        if grabbed:
            # 3. grab, 4. carry
            await self._place({self.ball: hand}, orientations)
            await self._move(base, orientations, forward, carried, CARRY_SPEED_M_S, carry=True)
            # 5. drop: stop holding it, and let it fall and bounce
            await self.sleep(HOLD_AFTER_DROP_S)
            back_from = carried
        else:
            back_from = forward

        # 6. walk back to where he started
        await self._move(base, orientations, back_from, home, WALK_SPEED_M_S, carry=False)

        took = round(self.clock() - start, 1)
        summary = (
            f"grabbed the ball, carried it {CARRY_DY_M:.1f} m and let go ({took} s)"
            if grabbed
            else f"the ball never came past his hand within {WAIT_S:.0f} s ({took} s)"
        )
        return {"brunson": True, "grabbed": grabbed, "summary": summary, "updates": self.updates, "time_s": took}


async def park(world) -> None:
    """Put the figure back where the machine config spawns it."""
    await world.do_command({"command": "park_props", "props": list(PARTS)})
