"""Opt-in production adapter for the scripted possession on the existing court.

Preserves the live Brunson/ball assets and camera rigs. Teammates and red
opponents must be configured before selecting play=three_on_three. All motion
is kinematic, not basketball contact physics. No network calls on import.
"""
import asyncio
import math
import time

from models.basketball_play import (
    DURATION_S, GATHER_S, SHOT_START_S, SHOT_END_S, LAND_S,
    PASS_START_S, PASS_END_S, frame_at,
)

NAMES = {"player-a": "blue-1", "player-b": "brunson", "player-c": "blue-3",
         "defender-a": "red-1", "defender-b": "red-2", "defender-c": "red-3",
         "basketball": "ball"}
# Stretch the choreography for the simulator's relatively slow pose RPCs.
TIME_SCALE = 3.0
COURT_SPACING = 2.2
BOUNDARIES = (PASS_START_S, PASS_END_S, GATHER_S, SHOT_START_S, SHOT_END_S, LAND_S, DURATION_S)


def positions_at(t, hoop=(2.2, 0.0, 3.05), ball="ball"):
    """Place the prototype's near basket at the live court's regulation rim."""
    frame = frame_at(t)
    result = {}
    # The live Brunson visual faces -X. Its held-ball anchor differs from the
    # simplified prototype, so blend that offset out only during the layup.
    flight = max(0.0, min(1.0, (t - SHOT_START_S) / (SHOT_END_S - SHOT_START_S)))
    hand_weight = 1 - flight
    for name, pose in frame.poses.items():
        x, y, z = pose.position
        target = ball if name == "basketball" else NAMES[name]
        position = [hoop[0] + (3.94 - x) * COURT_SPACING, hoop[1] - y * COURT_SPACING, z]
        if name == "basketball":
            position[0] -= 0.22 * hand_weight
            position[1] -= (0.2 * COURT_SPACING + 0.29) * hand_weight
            if t < SHOT_END_S:
                position[2] += (hoop[2] - 2.22) * flight
            else:
                # Preserve the floor endpoint when the higher live rim drops.
                fraction = min(1.0, (t - SHOT_END_S) / (LAND_S - SHOT_END_S))
                position[2] += (hoop[2] - 2.22) * (1 - fraction ** 2)
        orientation = [1.0, 0.0, 0.0, 0.0] if name == "player-b" or name.startswith("defender") or name == "basketball" else [0.0, 0.0, 0.0, 1.0]
        result[target] = (position, orientation)
    return result


class ThreeOnThree:
    def __init__(self, world, ball="ball", hoop=None, *, sleep=asyncio.sleep, clock=time.monotonic):
        self.world, self.ball = world, ball
        self.hoop = tuple(hoop) if hoop is not None else (2.2, 0.0, 3.05)
        if len(self.hoop) != 3 or not all(math.isfinite(v) for v in self.hoop):
            raise ValueError("hoop must contain three finite coordinates")
        self.sleep, self.clock = sleep, clock
        self.launched = False
        self.updates = 0
        self.previous = {}

    async def _apply(self, t):
        positions = positions_at(t, self.hoop, self.ball)
        # Skip settled props, but await the entire frame before the next one.
        tasks = [asyncio.create_task(self.world.do_command({
            "command": "set_prop_pose", "prop": name,
            "position": pose[0], "orientation_wxyz": pose[1],
        })) for name, pose in positions.items() if self.previous.get(name) != pose]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        self.previous = positions
        self.updates += 1

    async def hold(self):
        self.previous = {}
        await asyncio.wait_for(self._apply(0), 30)

    async def launch(self):
        async def reset_and_hold():
            await self.world.do_command({"command": "reset"})
            await self.hold()
            self.launched = True
        await asyncio.wait_for(reset_and_hold(), 40)

    async def _sim_time(self):
        status = await self.world.do_command({"command": "status"})
        if status.get("playing") is False:
            raise RuntimeError("3-on-3 possession requires a playing simulator")
        value = status.get("sim_time", status.get("sim_time_s"))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError("World status must provide finite simulator time")
        return float(value)

    async def run(self):
        async def play():
            if not self.launched:
                await self.launch()
            start = previous = await self._sim_time()
            applied = 0.0
            while applied < DURATION_S:
                now = await self._sim_time()
                if now < previous:
                    raise RuntimeError("Simulator time moved backwards during 3-on-3")
                previous = now
                target = min(DURATION_S, (now - start) / TIME_SCALE)
                # Never skip the catch, gather, release, rim or landing poses.
                boundary = next((v for v in BOUNDARIES if v > applied), DURATION_S)
                target = min(target, boundary)
                if target > applied:
                    await self._apply(target)
                    applied = target
                await self.sleep(0.05)
            return {"three_on_three": True, "scored": True, "updates": self.updates,
                    "time_s": self.clock() - begun, "hoop": list(self.hoop),
                    "summary": "Brunson received the pass, beat the red defender and finished the scripted layup"}
        begun = self.clock()
        return await asyncio.wait_for(play(), 120)
