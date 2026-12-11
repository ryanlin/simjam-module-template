"""The simjam-test service: reset the scene, run the task once, report the result.

Judges and the Sim Jam check script send this service three DoCommands:

    {"command": "reset"}   -> {"reset": true}
    {"command": "run"}     -> {"passed": true, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}  -> the last run's result

The read-only {"command": "detect"} command reports the ball in the current
wrist-camera image without resetting the world or moving the arm.

The {"command": "brunson"} command is a show, not part of the judged task: the
Jalen Brunson figure grabs the ball, carries it and lets go (models/brunson.py).
Send reset afterwards, before run.

The task: the arm turns its wrist camera to follow a bouncing ball. `run_task`
first waits until the arm has locked on to the ball, then scores a fixed
stretch of simulator time: at each check it asks the simulator where the ball
really is and works out whether that lands in the central region of the wrist
camera image. The arm itself only ever sees the camera image.

Attributes (all optional):

    world            name of the Isaac world component      (default "sim-world")
    arm              name of the arm                        (default "pick-arm")
    camera           name of the wrist camera               (default "wrist-cam")
    ball             name of the ball prop in the world     (default "ball")
    track            false leaves the arm still, to see a failing run (default true)
    region_fraction  central share of the image that counts (default 0.8)
    min_fraction     share of checks that must be in it     (default 0.9)
    max_gap_s        longest allowed stretch outside it     (default 0.5)
    window_s         scored simulator seconds               (default 5.0)
    acquire_s        simulator seconds allowed to lock on   (default 3.0)

The multi-camera run (models/multirun.py) replaces the task above when the
`cameras` attribute is set. Every listed camera follows the ball, one of them
is the active camera, and the active camera changes when it has not seen the
ball for `lose_after_s`. The check is made against the active camera.

    cameras       list of {"camera": name, "arm": name, "last_resort": bool,
                  "pan_sign": 1, "tilt_sign": 1, "base_m": [x, y, z]}. "base_m"
                  is where the arm's base stands in the world, in metres (its
                  frame translation in the machine config); it is needed to
                  score any camera whose arm is not at the world origin. "arm" is left out for a camera
                  that cannot move. Only "camera" is required.
    switch        false keeps the first active camera for the whole run (default true)
    lose_after_s  seconds without the ball before the active camera changes (default 2.0)
    play          "fast_break" launches the fast break (#36) at the start of the run
                  in place of the layup; the run then passes only if he scores
                  (default "layup")
    layup         true starts the Brunson layup once the cameras lock on, and
                  scores until it ends (default false)
    hoop          [x, y, z] of the rim centre in metres, for the layup (default: models/brunson.py)
    max_window_s  longest scored stretch, whatever the layup does (default 40.0)
    min_loop_hz   fewer checks per second than this fails the run (default 3.0)

With `cameras` set, `min_fraction` defaults to 0.75, `max_gap_s` to 3.0 and
`window_s` to 12.0.
"""

import asyncio
import io
import time
from typing import ClassVar, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from typing_extensions import Self
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

from models import brunson, live_view, multirun, scoring, track
from models.camera_pose import world_to_camera
from models.detect import find_ball, read_rgb_image

LOGGER = getLogger(__name__)


def _fmt(pixel) -> str:
    return f"({pixel[0]:6.0f},{pixel[1]:5.0f})" if pixel else "     none    "

LOCK_SAMPLES = 3      # checks in a row with the ball in the region before scoring starts
MAX_WALL_S = 60.0     # give up if the simulator clock stops advancing
SHOW_END_S = 1.5      # after a fast break, leave the ball under the rim this long before putting the scene back


class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "sim-lab-green"), "simjam-test")

    world: GenericComponent
    arm: Arm
    camera: Camera
    last_result: Optional[dict] = None
    trace: Optional[list] = None  # set to a list to collect one line per loop (scripts/track_live.py)

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        """Check the attributes and return the names of the resources this service depends on."""
        attrs = struct_to_dict(config.attributes)
        for key, low, high in (("region_fraction", 0.0, 1.0), ("min_fraction", 0.0, 1.0)):
            if key in attrs and not low < float(attrs[key]) <= high:
                raise ValueError(f"{key} must be above {low} and at most {high}")
        for key in ("max_gap_s", "window_s", "acquire_s", "lose_after_s", "max_window_s", "min_loop_hz"):
            if key in attrs and float(attrs[key]) <= 0:
                raise ValueError(f"{key} must be positive")
        if "hoop" in attrs and len(list(attrs["hoop"])) != 3:
            raise ValueError("hoop must be [x, y, z] in metres")
        required = [
            str(attrs.get("world", "sim-world")),
            str(attrs.get("arm", "pick-arm")),
            str(attrs.get("camera", "wrist-cam")),
        ]
        for entry in cls._camera_entries(attrs):
            for name in (entry["camera"], entry.get("arm")):
                if name and name not in required:
                    required.append(name)
        return required, []

    @staticmethod
    def _camera_entries(attrs: Mapping) -> List[dict]:
        """The `cameras` attribute as a list of dicts, checked. Empty when it is not set."""
        entries = []
        for item in attrs.get("cameras") or []:
            entry = dict(item) if isinstance(item, Mapping) else {"camera": item}
            if not entry.get("camera"):
                raise ValueError('each entry in cameras needs a "camera" name')
            entry["camera"] = str(entry["camera"])
            entry["arm"] = str(entry["arm"]) if entry.get("arm") else None
            entries.append(entry)
        names = [e["camera"] for e in entries]
        if len(set(names)) != len(names):
            raise ValueError("cameras lists the same camera twice")
        return entries

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        self.world = dependencies[GenericComponent.get_resource_name(str(attrs.get("world", "sim-world")))]
        self.arm = dependencies[Arm.get_resource_name(str(attrs.get("arm", "pick-arm")))]
        self.camera = dependencies[Camera.get_resource_name(str(attrs.get("camera", "wrist-cam")))]
        self.ball = str(attrs.get("ball", "ball"))
        self.track_enabled = bool(attrs.get("track", True))
        self.region_fraction = float(attrs.get("region_fraction", scoring.REGION_FRACTION))
        self.min_fraction = float(attrs.get("min_fraction", scoring.MIN_FRACTION))
        self.max_gap_s = float(attrs.get("max_gap_s", scoring.MAX_GAP_S))
        self.window_s = float(attrs.get("window_s", scoring.WINDOW_S))
        self.acquire_s = float(attrs.get("acquire_s", 3.0))

        # The multi-camera run, used when `cameras` is set.
        self.views = [
            multirun.View(
                name=entry["camera"],
                camera=dependencies[Camera.get_resource_name(entry["camera"])],
                arm=dependencies[Arm.get_resource_name(entry["arm"])] if entry["arm"] else None,
                last_resort=bool(entry.get("last_resort", False)),
                pan_sign=float(entry.get("pan_sign", 1.0)),
                tilt_sign=float(entry.get("tilt_sign", 1.0)),
                base_m=[float(x) for x in entry.get("base_m", (0.0, 0.0, 0.0))],
            )
            for entry in self._camera_entries(attrs)
        ]
        self.multi = multirun.Params(
            ball=self.ball,
            track=self.track_enabled,
            switch=bool(attrs.get("switch", True)),
            layup=bool(attrs.get("layup", False)),
            play=str(attrs.get("play", "layup")),
            hoop=[float(x) for x in attrs["hoop"]] if "hoop" in attrs else None,
            lose_after_s=float(attrs.get("lose_after_s", multirun.LOSE_AFTER_S)),
            region_fraction=self.region_fraction,
            min_fraction=float(attrs.get("min_fraction", multirun.MIN_FRACTION)),
            max_gap_s=float(attrs.get("max_gap_s", multirun.MAX_GAP_S)),
            window_s=float(attrs.get("window_s", multirun.WINDOW_S)),
            max_window_s=float(attrs.get("max_window_s", multirun.MAX_WINDOW_S)),
            acquire_s=self.acquire_s,
            min_loop_hz=float(attrs.get("min_loop_hz", multirun.MIN_LOOP_HZ)),
        )
        if self.multi.play in {"fast_break", "three_on_three"}:
            # After a module or simulator restart the figure and ball are gliding on their
            # launch velocity. Put them where the play starts, so the scene always waits there.
            try:
                asyncio.get_running_loop().create_task(self._to_start())
            except RuntimeError:
                pass  # no event loop (a unit test building the service by hand)

    def _scripted_play(self):
        if self.multi.play == "three_on_three":
            from models.three_on_three import ThreeOnThree
            return ThreeOnThree(self.world, self.ball, hoop=self.multi.hoop)
        return brunson.FastBreak(self.world, self.ball)

    async def _to_start(self, after_s: float = 0.0) -> None:
        """Put the fast break's figure and ball back where the play starts, and keep them there."""
        try:
            if after_s > 0:
                await asyncio.sleep(after_s)
            await self._scripted_play().hold()
        except Exception:
            LOGGER.warning("could not put the figure and ball back at the start", exc_info=True)

    async def detect_ball(self, *, timeout: Optional[float] = None) -> dict:
        """Detect once using the camera; this command does not move anything."""
        rgb = await read_rgb_image(self.camera, timeout=5.0 if timeout is None else timeout)
        ball = find_ball(rgb)
        height, width = rgb.shape[:2]
        u, v, radius = ball if ball is not None else (None, None, None)
        return {
            "found": ball is not None,
            "u": u,
            "v": v,
            "radius_px": radius,
            "offset_x_px": None if u is None else u - width / 2,
            "offset_y_px": None if v is None else v - height / 2,
            "image_width": width,
            "image_height": height,
        }

    async def reset(self) -> dict:
        """Put the scene back to its starting state."""
        # The world's reset sends the arm to its configured start pose and the ball back
        # to its spawn pose with its launch velocity, so the bounce replays the same way.
        await self.world.do_command({"command": "reset"})
        live_view.set_active(None)  # the director camera goes back to its default view
        # Fixed props may not move back on a world reset; the Brunson show (#21) moves the figure.
        if self.multi.play in {"fast_break", "three_on_three"}:
            # The fast break's figure and ball are launched by the world reset. Pin them at
            # half court until `run` launches them again; they have no gravity, so they stay.
            await self._scripted_play().hold()
        else:
            try:
                await brunson.park(self.world)
            except Exception:
                LOGGER.warning("could not park the Brunson figure (not in this scene?)", exc_info=True)
        await track.go_home(self.arm)
        self.last_result = None
        return {"reset": True}

    async def _sim_time(self) -> float:
        return float((await self.world.do_command({"command": "status"}))["sim_time"])

    async def run_task(self) -> dict:
        """Follow the ball with the wrist camera, then decide whether it stayed in frame.

        Returns {"passed": bool, "summary": "<one line>", "metrics": {...}}.
        `run` adds the run time to metrics.
        """
        if self.views:
            return await multirun.run_multi(self.world, self.views, self.multi, trace=self.trace)

        intrinsics = (await self.camera.get_properties()).intrinsic_parameters
        fx, fy = intrinsics.focal_x_px, intrinsics.focal_y_px
        cx, cy = intrinsics.center_x_px, intrinsics.center_y_px
        width, height = intrinsics.width_px, intrinsics.height_px
        tracker = track.Tracker(fx, fy, cx, cy)

        samples: List[scoring.Sample] = []
        sending: Optional[asyncio.Future] = None
        in_a_row = 0
        acquired_at: Optional[float] = None
        seen_once = False
        loops = 0
        start = await self._sim_time()
        wall_start = time.monotonic()

        try:
            while True:
                images, joints, end, ball, status = await asyncio.gather(
                    self.camera.get_images(filter_source_names=["color"]),
                    self.arm.get_joint_positions(),
                    self.arm.get_end_position(),
                    self.world.do_command({"command": "get_prop_pose", "prop": self.ball}),
                    self.world.do_command({"command": "status"}),
                )
                now = float(status["sim_time"]) - start
                loops += 1
                if time.monotonic() - wall_start > MAX_WALL_S:
                    return scoring.failure(f"timed out: the simulator clock only reached {now:.1f} s in {MAX_WALL_S:.0f} s")

                # What the arm sees, and where it should point next.
                frames = images[0] if isinstance(images, tuple) else images
                rgb = np.asarray(Image.open(io.BytesIO(frames[0].data)).convert("RGB"))
                seen = find_ball(rgb)
                seen_once = seen_once or seen is not None
                if self.track_enabled:
                    target = tracker.step(seen[:2] if seen else None, list(joints.values), now)
                    # Don't wait for the reply: the next camera read can start now.
                    if sending is None or sending.done():
                        sending = asyncio.ensure_future(track.send_targets(self.arm, target))

                # Where the ball really is in the image, from the simulator's ground truth.
                point = world_to_camera(
                    ball["pose"]["position"],
                    (end.x / 1000, end.y / 1000, end.z / 1000),
                    (end.o_x, end.o_y, end.o_z),
                )
                pixel = scoring.project_to_pixel(point, fx, fy, cx, cy)
                inside = pixel is not None and scoring.in_region(pixel[0], pixel[1], width, height, self.region_fraction)
                error = scoring.pixel_error(pixel[0], pixel[1], width, height) if pixel else None

                if self.trace is not None:
                    self.trace.append(
                        f"t={now:5.2f}  true {_fmt(pixel)}  seen {_fmt(seen)}  {'in ' if inside else 'OUT'}"
                        f"  pan {joints.values[track.PAN_JOINT]:7.1f}  tilt {joints.values[track.TILT_JOINT]:7.1f}"
                        f"  {'locking' if acquired_at is None else 'scoring'}"
                    )

                if acquired_at is None:
                    # Lock on first: scoring starts once the ball has stayed in the region a few checks.
                    in_a_row = in_a_row + 1 if (inside and seen is not None) else 0
                    if in_a_row >= LOCK_SAMPLES:
                        acquired_at = now
                    elif now > self.acquire_s:
                        if not seen_once:
                            return scoring.failure(f"never found the ball within {self.acquire_s:.1f} s")
                        return scoring.failure(f"saw the ball but could not lock on within {self.acquire_s:.1f} s")
                    continue

                elapsed = now - acquired_at
                if elapsed > self.window_s:
                    break
                samples.append((elapsed, inside, error))
        finally:
            if sending is not None and not sending.done():
                sending.cancel()
            if self.track_enabled:
                try:
                    await track.go_home(self.arm)
                except Exception:
                    LOGGER.exception("could not return the arm to home after the run")

        result = scoring.score(
            samples, min_fraction=self.min_fraction, max_gap_s=self.max_gap_s, window_s=self.window_s
        )
        result["metrics"]["acquire_s"] = round(acquired_at, 2)
        result["metrics"]["loop_hz"] = round(loops / max(time.monotonic() - wall_start, 1e-6), 1)
        return result

    async def run(self) -> dict:
        """Run the task once, time it, and keep the result for `status`."""
        start = time.monotonic()
        try:
            result = await self.run_task()
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        if self.multi.play in {"fast_break", "three_on_three"}:
            # Leave the scene as the next run will find it: figure and ball back at half court.
            await self._to_start(SHOW_END_S)
        return result

    async def status(self) -> dict:
        """The result of the last run."""
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            return await self.reset()
        if cmd == "run":
            return await self.run()
        if cmd == "status":
            return await self.status()
        if cmd == "detect":
            return await self.detect_ball(timeout=timeout)
        if cmd == "brunson":
            return await brunson.Show(self.world, self.ball).run()
        if cmd == "layup":
            return await brunson.Layup(self.world, self.ball).run()
        if cmd == "three_on_three":
            from models.three_on_three import ThreeOnThree
            return await ThreeOnThree(self.world, self.ball, hoop=self.multi.hoop).run()
        if cmd == "fast_break":
            shown = await brunson.FastBreak(self.world, self.ball).run()
            await self._to_start(SHOW_END_S)
            return shown
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, status, detect, brunson, layup, fast_break or three_on_three.")
