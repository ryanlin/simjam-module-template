import asyncio
import logging
import math
import time
from types import SimpleNamespace

import pytest

from models import multicam
from models.multicam import Rig, home_all, make_rig, step_all, stop_all
from models.track import PAN_JOINT, TILT_JOINT

FX = FY = 457.0
CX, CY = 320.0, 240.0
HOMES = {
    "wrist-cam": [180.0, -90.0, 90.0, -173.0, -90.0, 0.0],
    "left-cam": [110.0, -90.0, 90.0, -143.0, -90.0, 0.0],
    "right-cam": [230.0, -90.0, 90.0, -152.0, -90.0, 0.0],
}
LEFT_OF_CENTRE = (CX - 40.0, CY, 20.0)


class FakeCamera:
    """Stands in for a Viam camera. Its "image" is just itself: the fake detector reads `ball` off it."""

    def __init__(self, ball=LEFT_OF_CENTRE, delay_s=0.0, error=None):
        self.ball = ball
        self.delay_s = delay_s
        self.error = error
        self.reads = 0

    async def get_properties(self):
        return SimpleNamespace(
            intrinsic_parameters=SimpleNamespace(focal_x_px=FX, focal_y_px=FY, center_x_px=CX, center_y_px=CY)
        )


class FakeArm:
    def __init__(self, joints, delay_s=0.0, read_error=None, home_error=None):
        self.joints = list(joints)
        self.delay_s = delay_s
        self.read_error = read_error
        self.home_error = home_error
        self.sent = []       # joint targets received, in degrees
        self.homed = []      # poses move_to_joint_positions was called with
        self.hold_sends = None  # set to an asyncio.Event to keep sends in flight until it is set

    async def get_joint_positions(self):
        await asyncio.sleep(self.delay_s)
        if self.read_error:
            raise self.read_error
        return SimpleNamespace(values=list(self.joints))

    async def do_command(self, command):
        assert command["command"] == "set_joint_targets_radians"
        if self.hold_sends is not None:
            await self.hold_sends.wait()
        self.sent.append([math.degrees(v) for v in command["values"]])
        return {}

    async def move_to_joint_positions(self, positions):
        if self.home_error:
            raise self.home_error
        self.homed.append(list(positions.values))


async def fake_read(camera, *, timeout=5.0):
    camera.reads += 1
    await asyncio.sleep(camera.delay_s)
    if camera.error:
        raise camera.error
    return camera


def fake_detect(image):
    return image.ball


@pytest.fixture(autouse=True)
def no_real_images(monkeypatch):
    monkeypatch.setattr(multicam, "read_rgb_image", fake_read)


async def three_rigs(**camera_kwargs):
    return [
        await make_rig(name, FakeCamera(**camera_kwargs), FakeArm(home), home_deg=home)
        for name, home in HOMES.items()
    ]


async def settle():
    """Let sends that were started without waiting run to completion."""
    for _ in range(5):
        await asyncio.sleep(0)


def step(rigs, now_s=0.0, **kwargs):
    return step_all(rigs, now_s, detect=fake_detect, **kwargs)


# --- make_rig -----------------------------------------------------------------

def test_make_rig_reads_intrinsics_and_uses_the_given_home():
    async def go():
        home = HOMES["left-cam"]
        rig = await make_rig("left-cam", FakeCamera(), FakeArm([0.0] * 6), home_deg=home, pan_range_deg=15)
        assert (rig.name, rig.tracker.home) == ("left-cam", home)
        assert (rig.tracker.fx, rig.tracker.fy, rig.tracker.cx, rig.tracker.cy) == (FX, FY, CX, CY)
        assert rig.tracker.pan_range_deg == 15

    asyncio.run(go())


def test_make_rig_without_a_home_uses_the_arms_current_joints():
    async def go():
        joints = HOMES["right-cam"]
        rig = await make_rig("right-cam", FakeCamera(), FakeArm(joints))
        assert rig.tracker.home == joints

    asyncio.run(go())


def test_make_rig_without_an_arm_has_no_tracker():
    async def go():
        rig = await make_rig("sky-cam", FakeCamera())
        assert rig.arm is None and rig.tracker is None

    asyncio.run(go())


# --- step_all -----------------------------------------------------------------

def test_three_rigs_step_together_and_each_reports_its_sighting():
    async def go():
        rigs = await three_rigs()
        rigs[1].camera.ball = (100.0, 200.0, 19.0)
        seen = await step(rigs)
        await settle()
        assert seen == {"wrist-cam": LEFT_OF_CENTRE, "left-cam": (100.0, 200.0, 19.0), "right-cam": LEFT_OF_CENTRE}
        for rig in rigs:
            home = HOMES[rig.name]
            assert len(rig.arm.sent) == 1
            target = rig.arm.sent[0]
            assert target[PAN_JOINT] > home[PAN_JOINT]  # ball left of centre: pan increases, around its own home
            assert [target[i] for i in (1, 2, 4, 5)] == pytest.approx([home[i] for i in (1, 2, 4, 5)])

    asyncio.run(go())


def test_a_rig_that_loses_the_ball_reports_none_and_the_others_continue():
    async def go():
        rigs = await three_rigs()
        rigs[0].camera.ball = None
        seen = await step(rigs)
        await settle()
        assert seen["wrist-cam"] is None
        assert seen["left-cam"] == LEFT_OF_CENTRE and seen["right-cam"] == LEFT_OF_CENTRE
        assert rigs[0].arm.sent[0] == pytest.approx(HOMES["wrist-cam"])  # never seen: holds home
        assert all(len(rig.arm.sent) == 1 for rig in rigs)

    asyncio.run(go())


def test_a_camera_that_raises_reports_none_and_does_not_stop_the_others(caplog):
    async def go():
        rigs = await three_rigs()
        rigs[1].camera.error = RuntimeError("camera offline")
        for i in range(3):
            seen = await step(rigs, 0.1 * i)
            await settle()
            assert seen == {"wrist-cam": LEFT_OF_CENTRE, "left-cam": None, "right-cam": LEFT_OF_CENTRE}
        assert rigs[1].arm.sent == []
        assert len(rigs[0].arm.sent) == len(rigs[2].arm.sent) == 3
        assert isinstance(rigs[1].last_error, RuntimeError)
        # the camera comes back
        rigs[1].camera.error = None
        assert (await step(rigs, 0.3))["left-cam"] == LEFT_OF_CENTRE
        assert rigs[1].last_error is None
        await stop_all(rigs)

    with caplog.at_level(logging.WARNING):
        asyncio.run(go())
    failures = [r for r in caplog.records if "left-cam" in r.getMessage() and r.levelno == logging.WARNING]
    assert len(failures) <= 1  # logged once, not on every loop


def test_failure_is_logged_once_per_rig(monkeypatch):
    warnings = []
    monkeypatch.setattr(multicam.LOGGER, "warning", lambda message, *a, **k: warnings.append(message))

    async def go():
        rigs = await three_rigs()
        rigs[1].camera.error = RuntimeError("camera offline")
        for i in range(4):
            await step(rigs, 0.1 * i)
        await stop_all(rigs)

    asyncio.run(go())
    assert len(warnings) == 1 and "left-cam" in warnings[0]


def test_an_arm_that_raises_reports_none_and_does_not_stop_the_others():
    async def go():
        rigs = await three_rigs()
        rigs[2].arm.read_error = RuntimeError("arm offline")
        seen = await step(rigs)
        await settle()
        assert seen == {"wrist-cam": LEFT_OF_CENTRE, "left-cam": LEFT_OF_CENTRE, "right-cam": None}
        assert rigs[2].arm.sent == []
        assert len(rigs[0].arm.sent) == len(rigs[1].arm.sent) == 1

    asyncio.run(go())


def test_a_stuck_camera_times_out_instead_of_stalling_the_loop(monkeypatch):
    monkeypatch.setattr(multicam, "RIG_TIMEOUT_S", 0.05)

    async def go():
        rigs = await three_rigs()
        rigs[0].camera.delay_s = 5.0
        started = time.monotonic()
        seen = await step(rigs)
        assert time.monotonic() - started < 1.0
        assert seen == {"wrist-cam": None, "left-cam": LEFT_OF_CENTRE, "right-cam": LEFT_OF_CENTRE}
        await stop_all(rigs)

    asyncio.run(go())


def test_a_rig_with_no_arm_only_detects():
    async def go():
        rigs = await three_rigs()
        rigs.append(await make_rig("sky-cam", FakeCamera(ball=(600.0, 300.0, 9.0))))
        seen = await step(rigs)
        await settle()
        assert seen["sky-cam"] == (600.0, 300.0, 9.0)
        assert len(seen) == 4

    asyncio.run(go())


def test_track_false_reads_every_camera_but_sends_no_targets():
    async def go():
        rigs = await three_rigs()
        for rig in rigs:
            rig.arm.read_error = AssertionError("joints must not be read when not tracking")
        seen = await step(rigs, track=False)
        await settle()
        assert seen == {name: LEFT_OF_CENTRE for name in HOMES}
        assert all(rig.arm.sent == [] for rig in rigs)
        assert all(rig.camera.reads == 1 for rig in rigs)

    asyncio.run(go())


def test_targets_are_not_sent_while_the_previous_send_is_in_flight():
    async def go():
        rigs = await three_rigs()
        slow = rigs[0].arm
        slow.hold_sends = asyncio.Event()
        for i in range(3):
            await step(rigs, 0.1 * i)
            await settle()
        assert slow.sent == []                      # its first send has not returned
        assert len(rigs[1].arm.sent) == 3           # the others were not held up by it
        slow.hold_sends.set()
        await settle()
        assert len(slow.sent) == 1                  # only one send was ever queued
        await step(rigs, 0.3)
        await settle()
        assert len(slow.sent) == 2                  # and sending resumes once it is done

    asyncio.run(go())


def test_step_does_not_wait_for_the_send_to_finish():
    async def go():
        rigs = await three_rigs()
        for rig in rigs:
            rig.arm.hold_sends = asyncio.Event()    # never set: a send that never returns
        seen = await asyncio.wait_for(step(rigs), timeout=1.0)
        assert seen == {name: LEFT_OF_CENTRE for name in HOMES}
        await stop_all(rigs)

    asyncio.run(go())


def test_rigs_are_read_concurrently():
    async def go():
        rigs = await three_rigs(delay_s=0.05)
        for rig in rigs:
            rig.arm.delay_s = 0.05
        started = time.monotonic()
        seen = await step(rigs)
        elapsed = time.monotonic() - started
        await stop_all(rigs)
        assert all(seen.values())
        # one after another this would take 3 cameras + 3 arms = 0.30 s
        assert elapsed < 0.12, elapsed

    asyncio.run(go())


def test_pan_sign_flips_the_pan_direction_for_that_rig_only():
    async def go():
        home = HOMES["left-cam"]
        normal = await make_rig("a", FakeCamera(), FakeArm(home), home_deg=home)
        flipped = await make_rig("b", FakeCamera(), FakeArm(home), home_deg=home, pan_sign=-1, tilt_sign=-1)
        for rig in (normal, flipped):
            rig.camera.ball = (CX - 40.0, CY + 60.0, 20.0)  # left of and below centre
        await step([normal, flipped])
        await settle()
        assert normal.arm.sent[0][PAN_JOINT] > home[PAN_JOINT]
        assert flipped.arm.sent[0][PAN_JOINT] < home[PAN_JOINT]
        assert normal.arm.sent[0][TILT_JOINT] > home[TILT_JOINT]
        assert flipped.arm.sent[0][TILT_JOINT] < home[TILT_JOINT]

    asyncio.run(go())


def test_a_failed_send_is_recorded_and_does_not_stop_later_steps():
    async def go():
        rigs = await three_rigs()

        async def broken(command):
            raise RuntimeError("arm rejected the command")

        rigs[0].arm.do_command = broken
        for i in range(3):
            seen = await step(rigs, 0.1 * i)
            await settle()
            assert seen["wrist-cam"] == LEFT_OF_CENTRE
        assert isinstance(rigs[0].last_error, RuntimeError)
        assert len(rigs[1].arm.sent) == 3

    asyncio.run(go())


# --- home_all and stop_all ------------------------------------------------------

def test_home_all_homes_every_arm_even_if_one_raises():
    async def go():
        rigs = await three_rigs()
        rigs.append(Rig(name="sky-cam", camera=FakeCamera()))
        rigs[0].arm.home_error = RuntimeError("arm offline")
        await home_all(rigs)
        assert rigs[0].arm.homed == []
        assert rigs[1].arm.homed == [HOMES["left-cam"]]
        assert rigs[2].arm.homed == [HOMES["right-cam"]]
        assert isinstance(rigs[0].last_error, RuntimeError)

    asyncio.run(go())


def test_home_all_cancels_in_flight_sends_and_forgets_the_ball():
    async def go():
        rigs = await three_rigs()
        for rig in rigs:
            rig.arm.hold_sends = asyncio.Event()
        await step(rigs)
        await settle()
        await home_all(rigs)
        for rig in rigs:
            rig.arm.hold_sends.set()
        await settle()
        assert all(rig.arm.sent == [] for rig in rigs)          # the held sends never went out
        assert all(rig.arm.homed == [HOMES[rig.name]] for rig in rigs)
        assert all(rig.tracker.step(None, HOMES[rig.name], 9.0) == HOMES[rig.name] for rig in rigs)

    asyncio.run(go())


def test_stop_all_cancels_in_flight_sends_and_can_be_called_twice():
    async def go():
        rigs = await three_rigs()
        for rig in rigs:
            rig.arm.hold_sends = asyncio.Event()
        await step(rigs)
        await settle()
        await stop_all(rigs)
        await stop_all(rigs)
        for rig in rigs:
            rig.arm.hold_sends.set()
        await settle()
        assert all(rig.arm.sent == [] and rig.arm.homed == [] for rig in rigs)

    asyncio.run(go())


def test_no_rigs_is_fine():
    async def go():
        assert await step_all([], 0.0) == {}
        await home_all([])
        await stop_all([])

    asyncio.run(go())


def test_the_real_reader_and_detector_are_the_defaults():
    from models import detect

    assert step_all.__kwdefaults__["detect"] is detect.find_ball
