#!/usr/bin/env python3
"""Run the multi-camera task (models/multirun.py) against the live machine from your laptop.

    export VIAM_ADDRESS=... VIAM_API_KEY_ID=... VIAM_API_KEY=...
    venv/bin/python scripts/multi_live.py [--play fast_break] [--no-track] [--no-switch] [--quiet]
        [--cameras wrist-cam:pick-arm,baseline-cam-left:baseline-arm-left,...]

Slower than inside the module, because every call crosses the internet.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient

from models import brunson, multirun

# Where each arm's base stands in the world, in metres (the frame translations in machine-configs/isaac.json).
BASES_M = {
    "pick-arm": (0.0, 0.0, 0.0),
    "baseline-arm-left": (-0.3, 2.0, 1.0),
    "baseline-arm-right": (-0.3, -2.0, 1.0),
    "sky-arm": (-1.2, 0.9, 4.0),
    "broadcast-arm": (6.0, -8.3, 4.5),
}

DEFAULT_CAMERAS = (
    "wrist-cam:pick-arm,baseline-cam-left:baseline-arm-left,"
    "baseline-cam-right:baseline-arm-right,sky-cam:sky-arm,broadcast-cam:broadcast-arm"
)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", default="fast_break")
    parser.add_argument("--cameras", default=DEFAULT_CAMERAS)
    parser.add_argument("--no-track", action="store_true")
    parser.add_argument("--no-switch", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--acquire", type=float, default=8.0)
    parser.add_argument("--window", type=float, default=6.0)
    parser.add_argument("--lose-after", type=float, default=multirun.LOSE_AFTER_S)
    args = parser.parse_args()

    options = RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]
    )
    robot = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], options)
    try:
        world = Generic.from_robot(robot, "sim-world")
        views = []
        for pair in args.cameras.split(","):
            camera, _, arm = pair.partition(":")
            views.append(multirun.View(
                name=camera, camera=Camera.from_robot(robot, camera), arm=Arm.from_robot(robot, arm) if arm else None,
                base_m=BASES_M.get(arm, (0.0, 0.0, 0.0)),
            ))
        params = multirun.Params(
            play=args.play, track=not args.no_track, switch=not args.no_switch,
            acquire_s=args.acquire, window_s=args.window, lose_after_s=args.lose_after,
        )
        await world.do_command({"command": "reset"})
        if args.play == "fast_break":
            await brunson.FastBreak(world).hold()
        trace = None if args.quiet else []
        result = await multirun.run_multi(world, views, params, trace=trace)
        for line in trace or []:
            print(line)
        print(result)
        return 0
    finally:
        await robot.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
