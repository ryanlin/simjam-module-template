#!/usr/bin/env python3
"""Read wrist-camera frames and print ball detections without moving the arm.

Install dependencies: venv/bin/python -m pip install -r requirements.txt
Set VIAM_MACHINE_ADDRESS, VIAM_API_KEY_ID and VIAM_API_KEY in your environment.
Run: venv/bin/python scripts/check_ball_detection.py --frames 5
Optional overlay: --overlay local/detection/ball.png
"""

import argparse
import asyncio
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def interval(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite, nonnegative number")
    return number


def tolerance(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 180:
        raise argparse.ArgumentTypeError("must be between 0 and 180 degrees")
    return number


def rgb_color(value: str) -> tuple[int, int, int]:
    try:
        channels = tuple(int(channel) for channel in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("use three integers: R,G,B") from None
    if len(channels) != 3 or any(channel < 0 or channel > 255 for channel in channels):
        raise argparse.ArgumentTypeError("use three integers from 0 to 255: R,G,B")
    return channels


def save_overlay(rgb, ball, destination: Path) -> None:
    from PIL import Image, ImageDraw

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    cx, cy = image.width / 2, image.height / 2
    draw.line((cx - 8, cy, cx + 8, cy), fill="white", width=2)
    draw.line((cx, cy - 8, cx, cy + 8), fill="white", width=2)
    if ball is not None:
        u, v, radius = ball
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), outline="lime", width=2)
        draw.line((u - 4, v, u + 4, v), fill="lime", width=2)
        draw.line((u, v - 4, u, v + 4), fill="lime", width=2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


async def run(args, credentials: dict[str, str]) -> None:
    from viam.components.camera import Camera
    from viam.robot.client import RobotClient
    from models.detect import find_ball, read_rgb_image

    options = RobotClient.Options.with_api_key(
        api_key=credentials["VIAM_API_KEY"], api_key_id=credentials["VIAM_API_KEY_ID"]
    )
    try:
        robot = await asyncio.wait_for(
            RobotClient.at_address(credentials["VIAM_MACHINE_ADDRESS"], options), timeout=20
        )
    except Exception:
        raise RuntimeError("Could not connect; check the machine address, credentials and connectivity") from None
    try:
        camera = Camera.from_robot(robot, args.camera)
        for index in range(args.frames):
            rgb = await asyncio.wait_for(read_rgb_image(camera, timeout=5.0), timeout=6)
            ball = find_ball(rgb, color=args.color, tolerance=args.tolerance, min_pixels=args.min_pixels)
            height, width = rgb.shape[:2]
            u, v, radius = ball if ball is not None else (None, None, None)
            result = {
                "frame": index + 1, "found": ball is not None,
                "u": u, "v": v, "radius_px": radius,
                "offset_x_px": None if u is None else u - width / 2,
                "offset_y_px": None if v is None else v - height / 2,
                "image_width": width, "image_height": height,
            }
            if args.overlay is not None:
                destination = args.overlay
                if args.frames > 1:
                    destination = destination.with_name(f"{destination.stem}-{index + 1:04d}{destination.suffix}")
                save_overlay(rgb, ball, destination)
                result["overlay"] = str(destination.resolve())
            print(json.dumps(result), flush=True)
            if index + 1 < args.frames:
                await asyncio.sleep(args.interval)
    finally:
        with suppress(Exception):
            await asyncio.wait_for(robot.close(), timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="wrist-cam", help="camera resource name (default: wrist-cam)")
    parser.add_argument("--frames", type=positive_int, default=1, help="number of frames to read (default: 1)")
    parser.add_argument("--interval", type=interval, default=0.1, help="seconds between reads (default: 0.1)")
    parser.add_argument("--color", type=rgb_color, default=(255, 165, 0), help="target RGB, R,G,B (default: 255,165,0)")
    parser.add_argument("--tolerance", type=tolerance, default=25.0, help="hue tolerance in degrees (default: 25)")
    parser.add_argument("--min-pixels", type=positive_int, default=25, help="minimum matching pixels (default: 25)")
    parser.add_argument("--overlay", type=Path, help="save an annotated frame; multiple frames receive numbered filenames")
    args = parser.parse_args()
    names = ("VIAM_MACHINE_ADDRESS", "VIAM_API_KEY_ID", "VIAM_API_KEY")
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        parser.error("set the following environment variables: " + ", ".join(missing))
    try:
        asyncio.run(run(args, {name: os.environ[name] for name in names}))
    except ImportError:
        print("Install dependencies with: venv/bin/python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        # SDK exceptions can include connection details; do not print their contents.
        print(f"Camera diagnostic failed ({type(error).__name__}); check connectivity, camera name and overlay path.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
