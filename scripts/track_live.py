#!/usr/bin/env python3
"""Run the simjam-test service's code against the live machine from your laptop.

    export VIAM_ADDRESS=<machine address>   # CONNECT tab in the Viam app
    export VIAM_API_KEY_ID=<key id>
    export VIAM_API_KEY=<key>
    venv/bin/python scripts/track_live.py [--no-track] [--no-reset] [--quiet] [--runs N]

This builds the same SimJamTest class the module serves, hands it the machine's
world, arm and camera over the network, and calls reset and run. Use it to try
changes to tracking or scoring without publishing a module version.

`--no-track` leaves the arm still, which should fail.

The loop is slower from a laptop than inside the module, because every call
crosses the internet, so tracking is worse here than on the machine.
Credentials come from the environment only.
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

from models import scoring
from models.simjam_test import SimJamTest


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-track", action="store_true", help="leave the arm still")
    parser.add_argument("--no-reset", action="store_true", help="run without resetting the scene first")
    parser.add_argument("--quiet", action="store_true", help="print only the results")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    options = RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]
    )
    robot = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], options)
    try:
        service = SimJamTest("simjam-test")
        service.world = Generic.from_robot(robot, "sim-world")
        service.arm = Arm.from_robot(robot, "pick-arm")
        service.camera = Camera.from_robot(robot, "wrist-cam")
        service.ball = "ball"
        service.track_enabled = not args.no_track
        service.region_fraction = scoring.REGION_FRACTION
        service.min_fraction = scoring.MIN_FRACTION
        service.max_gap_s = scoring.MAX_GAP_S
        service.window_s = scoring.WINDOW_S
        service.acquire_s = 3.0

        for _ in range(args.runs):
            service.trace = None if args.quiet else []
            if not args.no_reset:
                print(await service.do_command({"command": "reset"}))
            result = await service.do_command({"command": "run"})
            for line in service.trace or []:
                print(line)
            print(result)
        return 0
    finally:
        await robot.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
