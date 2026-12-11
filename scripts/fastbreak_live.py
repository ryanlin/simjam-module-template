#!/usr/bin/env python3
"""Run the fast break on the live machine from your laptop, without the cameras or scoring.

    export VIAM_ADDRESS=... VIAM_API_KEY_ID=... VIAM_API_KEY=...
    venv/bin/python scripts/fastbreak_live.py [--frames DIR] [--camera broadcast-cam]

It pins the figure and ball at half court, checks they stay put, then launches
the play and prints the result. `--frames DIR` saves images from one camera
while it runs, to look at afterwards.
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.robot.client import RobotClient

from models import brunson


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--camera", default="broadcast-cam")
    args = parser.parse_args()

    options = RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]
    )
    robot = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], options)
    try:
        world = Generic.from_robot(robot, "sim-world")

        async def where(prop):
            return [round(v, 3) for v in (await world.do_command({"command": "get_prop_pose", "prop": prop}))["pose"]["position"]]

        async def sim_time():
            return float((await world.do_command({"command": "status"}))["sim_time"])

        play = brunson.FastBreak(world, on_stage=lambda s: print(f"  stage: {s}"))
        await world.do_command({"command": "reset"})
        await play.hold()
        before = (await where(brunson.FB_FIGURE), await where("ball"))
        await asyncio.sleep(2.0)
        after = (await where(brunson.FB_FIGURE), await where("ball"))
        print("held at", before, "-> 2 s later", after)

        stop = asyncio.Event()

        async def film():
            camera = Camera.from_robot(robot, args.camera)
            args.frames.mkdir(parents=True, exist_ok=True)
            n = 0
            while not stop.is_set():
                images = await camera.get_images()
                frames = images[0] if isinstance(images, tuple) else images
                (args.frames / f"{n:03d}.jpg").write_bytes(frames[0].data)
                n += 1

        filming = asyncio.ensure_future(film()) if args.frames else None
        t0, s0 = time.monotonic(), await sim_time()
        result = await play.run()
        s1 = await sim_time()
        await asyncio.sleep(1.0)
        stop.set()
        if filming:
            await filming
        print(result)
        print(f"wall {time.monotonic() - t0:.1f} s, simulator {s1 - s0:.1f} s; figure at {await where(brunson.FB_FIGURE)}, ball at {await where('ball')}")
        return 0
    finally:
        await robot.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
