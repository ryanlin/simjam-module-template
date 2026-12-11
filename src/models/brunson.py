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

The layup (#28, `Layup`) starts the same way, then goes to the hoop:

    1. walk     as above
    2. wait     as above
    3. carry    grab, then walk with the ball to a spot just in front of the hoop
    4. jump     all six parts rise together, ball in hand
    5. shot     at the top the ball leaves the hand, arcs up over the rim and
                comes down through its centre while the figure lands
    6. release  he stops placing the ball just below the rim: it falls and bounces
    7. rebound  only if the ball would bounce where he has to walk: he takes it
                back in hand and carries it home
    8. back     the figure walks back to where it started

The court has no colliders, so the ball passes through the rim and net.

The pure helpers (paths, offsets, hand position, grab check) have no Viam
imports, so they are unit tested without a simulator.
"""

import asyncio
import math
import time
from typing import Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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

# --- the layup (#28) ---
# The court asset (scripts/make_court.py): hoops on its long axis (x), either side of its centre.
HOOP_FROM_CENTRE_M = 12.7254    # 47 ft to the baseline, less 5 ft 3 in to the hoop centre
RIM_HEIGHT_M = 3.048            # 10 ft
COURT_PROP = "court"            # read at run time to find the hoop
DEFAULT_HOOP_M = (4.191, 0.0, RIM_HEIGHT_M)  # used when the court prop can't be read (court at x = -8.5344)
HOOP_STANDOFF_M = 0.50          # torso stops this far short of the hoop centre, on the side he starts from
HOOP_CARRY_SPEED_M_S = 0.6      # walking to the hoop with the ball
JUMP_HEIGHT_M = 0.80
JUMP_S = 0.8                    # take-off to landing
SHOT_APEX_ABOVE_RIM_M = 0.35    # the ball's highest point, straight above the rim centre
SHOT_RELEASE_BELOW_RIM_M = 0.30 # he stops placing the ball here; it falls from rest
SHOT_SPEED_M_S = 2.5            # the ball along its scripted path
HOLD_AFTER_SHOT_S = 1.0         # watch it drop before walking off
RETURN_CLEARANCE_M = 0.10       # walking back must miss the bouncing ball by this much, or he takes the rebound
STAGES = ("walk", "wait", "carry", "jump", "shot", "release", "rebound", "back", "done")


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


def hoop_from_court(court_position: Sequence[float], near: Sequence[float] = (0.0, 0.0, 0.0)) -> Vec:
    """Centre of the rim (at rim height) of the hoop nearer to `near`.

    `court_position` is the `court` prop's position: centre court, with the
    court's long axis along world x (it is not rotated in our scene).
    """
    cx, cy, cz = court_position[0], court_position[1], court_position[2]
    x = min((cx - HOOP_FROM_CENTRE_M, cx + HOOP_FROM_CENTRE_M), key=lambda hx: abs(hx - near[0]))
    return (x, cy, cz + RIM_HEIGHT_M)


def hoop_standoff(hoop: Sequence[float], start: Sequence[float], standoff_m: float = HOOP_STANDOFF_M) -> Tuple[float, float]:
    """Where the torso stands (x, y) to shoot: `standoff_m` from the hoop centre, toward `start`.

    The figure starts on the court, so that is the side away from the backboard.
    If he starts exactly under the hoop, he stands toward +x.
    """
    dx, dy = start[0] - hoop[0], start[1] - hoop[1]
    distance = (dx * dx + dy * dy) ** 0.5
    if distance < 1e-6:
        dx, dy, distance = 1.0, 0.0, 1.0
    return (hoop[0] + standoff_m * dx / distance, hoop[1] + standoff_m * dy / distance)


def walk_path(start: Sequence[float], end: Sequence[float]) -> List[Vec]:
    """Waypoints from `start` to `end` in straight segments: along x first, then along y.

    He takes the ball between the walls at y = +-1.1, so he leaves that lane
    along x before turning. Segments of no length are left out.
    """
    points: List[Vec] = [tuple(start)]  # type: ignore[list-item]
    for point in ((end[0], start[1], start[2]), tuple(end)):
        if any(abs(a - b) > 1e-9 for a, b in zip(point, points[-1])):
            points.append(point)  # type: ignore[arg-type]
    return points


def jump_steps(height_m: float = JUMP_HEIGHT_M, hz: float = STEP_HZ, duration_s: float = JUMP_S) -> List[float]:
    """Height above the floor for each update of a jump: up to `height_m`, back to exactly 0.

    An even number of steps, so the middle one is exactly the top.
    """
    count = max(2, 2 * round(duration_s * hz / 2))
    return [height_m * (1.0 - (2.0 * i / count - 1.0) ** 2) for i in range(1, count + 1)]


def shot_steps(
    hand: Sequence[float],
    hoop: Sequence[float],
    speed_m_s: float = SHOT_SPEED_M_S,
    hz: float = STEP_HZ,
) -> List[Vec]:
    """Ball positions for the shot, one per update, after it leaves `hand`.

    Up and across to a point straight above the rim centre (slowing as it
    gets there), straight down to the rim centre (one step is exactly
    `hoop`), and on down to the release point below the rim.
    """
    apex: Vec = (hoop[0], hoop[1], hoop[2] + SHOT_APEX_ABOVE_RIM_M)
    release: Vec = (hoop[0], hoop[1], hoop[2] - SHOT_RELEASE_BELOW_RIM_M)
    rise: List[Vec] = []
    count = len(line_steps(hand, apex, speed_m_s, hz))
    for i in range(1, count + 1):
        t = i / count
        lift = 1.0 - (1.0 - t) ** 2
        rise.append((
            hand[0] + (apex[0] - hand[0]) * t,
            hand[1] + (apex[1] - hand[1]) * t,
            hand[2] + (apex[2] - hand[2]) * lift,
        ))
    if rise:
        rise[-1] = apex
    return rise + line_steps(apex, hoop, speed_m_s, hz) + line_steps(hoop, release, speed_m_s, hz)


def ball_blocks_return(hoop: Sequence[float], base: Mapping[str, Sequence[float]], half_widths: Mapping[str, Sequence[float]],
                       path: Sequence[Sequence[float]]) -> bool:
    """True if the ball, bouncing in place under the hoop, is in the way of the walk back.

    `path` is the figure's offsets on the way back (waypoints, straight
    between them); `half_widths` is each part's half size in x and y. Only
    the floor plan is checked.
    """
    reach = BALL_RADIUS_M + RETURN_CLEARANCE_M
    for a, b in zip(path, path[1:]):
        for name, position in base.items():
            hx, hy = half_widths.get(name, (0.0, 0.0))[:2]
            # the part sweeps a box from a to b; the path is axis-aligned, so its bounding box is exact
            x0, x1 = sorted((position[0] + a[0], position[0] + b[0]))
            y0, y1 = sorted((position[1] + a[1], position[1] + b[1]))
            if x0 - hx - reach < hoop[0] < x1 + hx + reach and y0 - hy - reach < hoop[1] < y1 + hy + reach:
                return True
    return False


# Half sizes in x and y of the figure's parts (#13), for `ball_blocks_return`. A test checks them against the config.
PART_HALF_WIDTHS_M = {
    "brunson_leg_l": (0.08, 0.08),
    "brunson_leg_r": (0.08, 0.08),
    "brunson_torso": (0.11, 0.23),
    "brunson_arm_l": (0.06, 0.06),
    "brunson_arm_r": (0.06, 0.06),
    "brunson_head": (0.11, 0.11),
}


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


class Layup(Show):
    """Grab the ball, take it to the hoop, jump and score.

    `hoop` is the rim centre in world metres. Left as None, it is worked out
    at run time from the `court` prop's position (`hoop_from_court`), or
    `DEFAULT_HOOP_M` if the world can't say where the court is. `stage` is
    one of `STAGES` and says where the sequence is; `on_stage` is called with
    each new stage.
    """

    def __init__(
        self,
        world,
        ball: str = "ball",
        hoop: Optional[Sequence[float]] = None,
        *,
        on_stage: Optional[Callable[[str], None]] = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(world, ball, sleep=sleep, clock=clock)
        self.hoop = hoop
        self.on_stage = on_stage
        self.stage = "idle"

    def _stage(self, name: str) -> None:
        self.stage = name
        if self.on_stage is not None:
            self.on_stage(name)

    async def _find_hoop(self, near: Sequence[float]) -> Tuple[Vec, str]:
        if self.hoop is not None:
            return (float(self.hoop[0]), float(self.hoop[1]), float(self.hoop[2])), "argument"
        try:
            court, _ = await self._pose(COURT_PROP)
            return hoop_from_court(court, near), "court"
        except Exception:
            return DEFAULT_HOOP_M, "default"

    async def _walk(self, base, orientations, path: Sequence[Vec], speed: float, carry: bool) -> None:
        for a, b in zip(path, path[1:]):
            await self._move(base, orientations, a, b, speed, carry=carry)

    async def run(self) -> dict:
        start = self.clock()
        names = list(PARTS)
        poses = await asyncio.gather(*(self._pose(name) for name in names))
        base = {name: position for name, (position, _) in zip(names, poses)}
        orientations = {name: orientation for name, (_, orientation) in zip(names, poses)}
        _, ball_orientation = await self._pose(self.ball)
        orientations[self.ball] = ball_orientation
        hoop, hoop_from = await self._find_hoop(base[TORSO])

        home: Vec = (0.0, 0.0, 0.0)
        forward: Vec = (APPROACH_X_M - base[TORSO][0], 0.0, 0.0)
        stand_x, stand_y = hoop_standoff(hoop, base[TORSO])
        at_hoop: Vec = (stand_x - base[TORSO][0], stand_y - base[TORSO][1], 0.0)

        # 1. walk forward
        self._stage("walk")
        await self._move(base, orientations, home, forward, WALK_SPEED_M_S, carry=False)

        # 2. wait for the ball to come past the hand
        self._stage("wait")
        hand = hand_position(shifted(base, forward)[HAND_ARM])
        grabbed = False
        waited_from = self.clock()
        while self.clock() - waited_from < WAIT_S:
            ball, _ = await self._pose(self.ball)
            if can_grab(ball, hand):
                grabbed = True
                break
            await self.sleep(1.0 / STEP_HZ)

        scored = False
        rebound = False
        if grabbed:
            # 3. grab, and carry to the hoop
            self._stage("carry")
            await self._place({self.ball: hand}, orientations)
            await self._walk(base, orientations, walk_path(forward, at_hoop), HOOP_CARRY_SPEED_M_S, carry=True)

            # 4. jump with the ball; 5. at the top it leaves the hand and he comes down as it flies
            self._stage("jump")
            heights = jump_steps()
            top = len(heights) // 2
            shot: List[Vec] = []
            for i in range(len(heights)):
                tick = self.clock()
                positions = shifted(base, add(at_hoop, (0.0, 0.0, heights[i])))
                if i < top:
                    positions[self.ball] = hand_position(positions[HAND_ARM])
                    if i == top - 1:  # the top of the jump
                        shot = shot_steps(positions[self.ball], hoop)
                else:
                    if i == top:
                        self._stage("shot")
                    if i - top < len(shot):
                        positions[self.ball] = shot[i - top]
                await self._place(positions, orientations)
                await self.sleep(max(0.0, 1.0 / STEP_HZ - (self.clock() - tick)))
            for position in shot[len(heights) - top:]:
                tick = self.clock()
                await self._place({self.ball: position}, orientations)
                await self.sleep(max(0.0, 1.0 / STEP_HZ - (self.clock() - tick)))
            scored = True

            # 6. release: stop placing the ball, so it falls from just below the rim
            self._stage("release")
            await self.sleep(HOLD_AFTER_SHOT_S)

        back = list(reversed(walk_path(home, at_hoop if grabbed else forward)))
        if grabbed and ball_blocks_return(hoop, base, PART_HALF_WIDTHS_M, back):
            # 7. the ball is bouncing where he has to walk: he takes it and carries it home
            self._stage("rebound")
            rebound = True
            await self._place({self.ball: hand_position(shifted(base, at_hoop)[HAND_ARM])}, orientations)

        # 8. walk back to where he started
        self._stage("back")
        await self._walk(base, orientations, back, WALK_SPEED_M_S, carry=rebound)
        self._stage("done")

        took = round(self.clock() - start, 1)
        if grabbed:
            summary = f"took the ball to the hoop at ({hoop[0]:.2f}, {hoop[1]:.2f}), jumped {JUMP_HEIGHT_M:.1f} m and scored"
            summary += f", then took the rebound home ({took} s)" if rebound else f" ({took} s)"
        else:
            summary = f"the ball never came past his hand within {WAIT_S:.0f} s ({took} s)"
        return {
            "brunson": True,
            "layup": True,
            "grabbed": grabbed,
            "scored": scored,
            "rebound": rebound,
            "summary": summary,
            "updates": self.updates,
            "time_s": took,
            "hoop": [float(v) for v in hoop],
            "hoop_from": hoop_from,
        }



# --- the fast break (#36) ------------------------------------------------------
#
# A full update of the six-part figure takes about half a second on the machine
# (one set_prop_pose per simulator loop), far too slow to animate a run. So the
# fast break uses a one-piece figure (assets/brunson.usda) and lets physics do
# the running: the figure and the ball (assets/fastbreak_ball.usda) are both
# authored with the same launch velocity and no gravity, and a world reset
# restores that velocity. Running takes over both props on a shared timeline,
# followed by the stop, gather, jump and shot.

FB_FIGURE = "brunson"               # the one-piece figure prop; its origin is the floor point between his feet
FB_HAND_OFFSET_M = (-0.22, -0.29, 1.05)  # ball centre from the figure's origin: in front of his right hand, clear of the leg
FB_TAKEOFF_FROM_HOOP_M = 1.3        # he stops and jumps this far short of the hoop centre, on the side he comes from
FB_JUMP_HEIGHT_M = 0.9
FB_JUMP_UPDATES = 6                 # figure updates for the whole jump (even); each also moves the ball until it is shot
FB_SHOT_SPEED_M_S = 2.0             # the ball along its scripted arc
FB_STEP_HZ = 6.0                    # updates per second the scripted part aims for; the machine manages about this for one or two props
FB_POLL_S = 0.15                    # how often to check where he is during the run
FB_RUN_TIMEOUT_S = 40.0             # wall-clock; the run takes about 4 s of simulator time
FB_DROP_UPDATES = 6                 # the ball has no gravity, so its fall from the rim to the floor is scripted too
FB_DRIBBLE_PERIOD_S = 1.2           # simulator seconds per bounce; visible at the VM's low update rate
FB_RUN_SPEED_M_S = 3.0             # same forward speed as the launch assets
FB_GATHER_UPDATES = 3              # raise the final bounce into the hand before jumping
FB_STAGES = ("launch", "run", "gather", "jump", "shot", "drop", "done")


def fastbreak_dribble_position(feet: Sequence[float], elapsed_s: float) -> Vec:
    """Ball beside the running figure, bouncing from hand height to the floor.

    Scripted positions only: placing the no-gravity ball clears its forward
    velocity, so both props are placed from one shared running timeline.
    """
    hand = add(feet, FB_HAND_OFFSET_M)
    phase = (elapsed_s / FB_DRIBBLE_PERIOD_S) % 1.0
    fall = 2.0 * min(phase, 1.0 - phase)
    floor = feet[2] + BALL_RADIUS_M
    return (hand[0], hand[1], hand[2] - (hand[2] - floor) * fall ** 2)


def takeoff_point(hoop: Sequence[float], start: Sequence[float], distance_m: float = FB_TAKEOFF_FROM_HOOP_M) -> Vec:
    """Where the figure's origin is when he jumps: on the floor, `distance_m` from the hoop centre toward `start`."""
    x, y = hoop_standoff(hoop, start, distance_m)
    return (x, y, 0.0)


def reached(position: Sequence[float], start: Sequence[float], takeoff: Sequence[float]) -> bool:
    """True once he has run at least as far as the take-off point, measured along the line from `start`."""
    dx, dy = takeoff[0] - start[0], takeoff[1] - start[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-9:
        return True
    along = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / length
    return along >= length


def jump_heights(height_m: float = FB_JUMP_HEIGHT_M, updates: int = FB_JUMP_UPDATES) -> List[float]:
    """Height of each jump update: up to exactly `height_m` at the middle one, back to exactly 0."""
    count = max(2, 2 * (updates // 2))
    return [height_m * (1.0 - (2.0 * i / count - 1.0) ** 2) for i in range(1, count + 1)]


def drop_steps(start: Sequence[float], floor_z: float = BALL_RADIUS_M, updates: int = FB_DROP_UPDATES) -> List[Vec]:
    """Ball positions from `start` straight down to rest on the floor, speeding up as a fall does."""
    count = max(1, updates)
    return [(start[0], start[1], start[2] - (start[2] - floor_z) * (i / count) ** 2) for i in range(1, count + 1)]


class FastBreak:
    """Brunson runs from half court with the ball, jumps and puts it through the rim.

    `launch()` starts the run: it is a world reset, which restores the launch
    velocity authored in the two USD files (and sends every arm home). `run()`
    then scripts the figure and ball together to the take-off point, gathers, and
    scripts the jump, the shot and the ball's fall. `hold()` pins both at
    their spawn poses, for the time between `reset` and `run`.

    `world` is anything with `do_command`. `hoop` is the rim centre in world
    metres; left as None it is worked out from the `court` prop.
    """

    def __init__(
        self,
        world,
        ball: str = "ball",
        hoop: Optional[Sequence[float]] = None,
        *,
        figure: str = FB_FIGURE,
        on_stage: Optional[Callable[[str], None]] = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.world = world
        self.ball = ball
        self.figure = figure
        self.hoop = hoop
        self.on_stage = on_stage
        self.sleep = sleep
        self.clock = clock
        self.stage = "idle"
        self.updates = 0
        self.launched_at: Optional[float] = None

    def _stage(self, name: str) -> None:
        self.stage = name
        if self.on_stage is not None:
            self.on_stage(name)

    async def _pose(self, prop: str) -> Tuple[Vec, List[float]]:
        reply = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        pose = reply.get("pose", reply)
        return tuple(pose["position"]), list(pose.get("orientation_wxyz", [1, 0, 0, 0]))  # type: ignore[return-value]

    async def _place(self, positions: Mapping[str, Sequence[float]]) -> None:
        await asyncio.gather(*(
            self.world.do_command({
                "command": "set_prop_pose",
                "prop": name,
                "position": [float(v) for v in position],
                "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            })
            for name, position in positions.items()
        ))
        self.updates += 1

    async def _pace(self, tick: float) -> None:
        await self.sleep(max(0.0, 1.0 / FB_STEP_HZ - (self.clock() - tick)))

    async def _find_hoop(self, toward: Sequence[float]) -> Tuple[Vec, str]:
        if self.hoop is not None:
            return (float(self.hoop[0]), float(self.hoop[1]), float(self.hoop[2])), "argument"
        try:
            court, _ = await self._pose(COURT_PROP)
            return hoop_from_court(court, toward), "court"
        except Exception:
            return DEFAULT_HOOP_M, "default"

    async def hold(self) -> None:
        """Pin the figure and the ball at their spawn poses. They have no gravity, so they stay."""
        await self.world.do_command({"command": "park_props", "props": [self.figure, self.ball]})

    async def launch(self) -> None:
        """Start the run. This is a world reset: launch velocities come back, and every arm goes home."""
        self._stage("launch")
        await self.world.do_command({"command": "reset"})
        self.launched_at = self.clock()

    async def _sim_time(self) -> float:
        status = await self.world.do_command({"command": "status"})
        if status.get("playing") is False:
            raise RuntimeError("Fast-break dribbling requires a playing simulator")
        value = status.get("sim_time", status.get("sim_time_s"))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError("World status must provide finite simulator time")
        return float(value)

    async def run(self) -> dict:
        """Everything after `launch()`. Calls `launch()` first if nobody has."""
        if self.launched_at is None:
            await self.launch()
        begun = self.launched_at or self.clock()

        # Where he started and which way he is going, from his first two positions.
        self._stage("run")
        first, _ = await self._pose(self.figure)
        await self.sleep(FB_POLL_S)
        position, _ = await self._pose(self.figure)
        heading = (position[0] - first[0], position[1] - first[1], 0.0)
        moving = (heading[0] ** 2 + heading[1] ** 2) ** 0.5 > 1e-3
        ahead = add(first, tuple(100.0 * h for h in heading)) if moving else first
        hoop, hoop_from = await self._find_hoop(ahead)
        takeoff = takeoff_point(hoop, first)

        arrived = False
        last_ball = add(position, FB_HAND_OFFSET_M)
        if moving:
            # Freeze both props before taking over their motion. Otherwise ball
            # placements trail a figure that keeps gliding during network calls.
            await self._place({self.figure: position, self.ball: last_ball})
            run_start = position
            distance = math.sqrt(sum((takeoff[i] - run_start[i]) ** 2 for i in range(3)))
            duration = distance / FB_RUN_SPEED_M_S
            dribble_start = previous_sim_time = await self._sim_time()
            while self.clock() - begun < FB_RUN_TIMEOUT_S:
                now = await self._sim_time()
                if now < previous_sim_time:
                    raise RuntimeError("Simulator time moved backwards during fast-break dribbling")
                previous_sim_time = now
                elapsed = now - dribble_start
                fraction = min(1.0, elapsed / duration) if duration > 0 else 1.0
                feet = tuple(run_start[i] + (takeoff[i] - run_start[i]) * fraction for i in range(3))
                last_ball = fastbreak_dribble_position(feet, elapsed)
                await self._place({self.figure: feet, self.ball: last_ball})
                if fraction >= 1.0:
                    arrived = True
                    break
                await self.sleep(FB_POLL_S)

        scored = False
        if arrived:
            # Stop him exactly at the take-off point; a set_prop_pose also zeroes the launch velocity.
            self._stage("gather")
            hand = add(takeoff, FB_HAND_OFFSET_M)
            gather_start = (hand[0], hand[1], last_ball[2])
            await self._place({self.figure: takeoff, self.ball: gather_start})
            for i in range(1, FB_GATHER_UPDATES + 1):
                tick = self.clock()
                fraction = i / FB_GATHER_UPDATES
                eased = fraction * fraction * (3.0 - 2.0 * fraction)
                await self._place({self.ball: (hand[0], hand[1],
                                             gather_start[2] + (hand[2] - gather_start[2]) * eased)})
                await self._pace(tick)
            self._stage("jump")
            heights = jump_heights()
            top = len(heights) // 2
            shot: List[Vec] = []
            fall: List[Vec] = []
            await self._place({self.figure: takeoff, self.ball: add(takeoff, FB_HAND_OFFSET_M)})
            for i, height in enumerate(heights):
                tick = self.clock()
                feet = add(takeoff, (0.0, 0.0, height))
                positions: Dict[str, Sequence[float]] = {self.figure: feet}
                if i < top:
                    positions[self.ball] = add(feet, FB_HAND_OFFSET_M)
                    if i == top - 1:  # the top of the jump: the ball leaves his hand from here
                        shot = shot_steps(positions[self.ball], hoop, FB_SHOT_SPEED_M_S, FB_STEP_HZ)
                        fall = drop_steps(shot[-1])
                else:
                    if i == top:
                        self._stage("shot")
                    if i - top < len(shot):
                        positions[self.ball] = shot[i - top]
                await self._place(positions)
                await self._pace(tick)
            for point in shot[len(heights) - top:]:
                tick = self.clock()
                await self._place({self.ball: point})
                await self._pace(tick)
            scored = True

            # The ball has no gravity, so its fall to the floor is scripted as well.
            self._stage("drop")
            for point in fall:
                tick = self.clock()
                await self._place({self.ball: point})
                await self._pace(tick)

        self._stage("done")
        took = round(self.clock() - begun, 1)
        if scored:
            summary = (
                f"dribbled the fast break to the hoop at ({hoop[0]:.2f}, {hoop[1]:.2f}), "
                f"jumped {FB_JUMP_HEIGHT_M:.1f} m and scored ({took} s)"
            )
        elif not moving:
            summary = f"the figure did not move after the launch ({took} s)"
        else:
            summary = f"the figure never reached the take-off point within {FB_RUN_TIMEOUT_S:.0f} s ({took} s)"
        return {
            "brunson": True,
            "fast_break": True,
            "scored": scored,
            "summary": summary,
            "updates": self.updates,
            "time_s": took,
            "hoop": [float(v) for v in hoop],
            "hoop_from": hoop_from,
            "takeoff": [float(v) for v in takeoff],
        }


async def park(world) -> None:
    """Put the figure back where the machine config spawns it."""
    await world.do_command({"command": "park_props", "props": list(PARTS)})
