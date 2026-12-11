"""The multi-camera run (#29), against a fake world, fake arms and fake cameras."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from models import multirun
from models.multirun import Params, View, run_multi

BALL = (1.5, 0.0, 0.5)
STEP_S = 0.1  # simulator time between loops


class World:
    """Simulator time moves on by STEP_S each time `status` is asked for."""

    def __init__(self):
        self.t = 0.0
        self.commands = []

    async def do_command(self, command):
        self.commands.append(command["command"])
        if command["command"] == "status":
            self.t = round(self.t + STEP_S, 3)
            return {"sim_time": 100.0 + self.t}
        if command["command"] == "get_prop_pose":
            return {"pose": {"position": list(BALL)}, "prop": command["prop"]}
        return {}


class Cam:
    async def get_properties(self):
        return SimpleNamespace(intrinsic_parameters=SimpleNamespace(
            focal_x_px=457.0, focal_y_px=457.0, center_x_px=320.0, center_y_px=240.0, width_px=640, height_px=480,
        ))


class Arm:
    """An arm whose camera faces the ball while `facing(t)` is true, and away from it otherwise."""

    def __init__(self, world, facing=lambda t: True):
        self.world, self.facing = world, facing

    async def get_end_position(self):
        o_x = 1.0 if self.facing(self.world.t) else -1.0
        return SimpleNamespace(x=0.0, y=0.0, z=500.0, o_x=o_x, o_y=0.0, o_z=0.0)


class Layup:
    def __init__(self, loops=30, result=None):
        self.loops, self.started = loops, False
        self.result = result or {"brunson": True, "layup": True, "grabbed": True, "scored": True}

    async def run(self):
        self.started = True
        for _ in range(self.loops):
            await asyncio.sleep(0)
        return self.result


@pytest.fixture
def rigs(monkeypatch):
    """Replace multicam with a script: `sees[name]` is a function of simulator time."""
    calls = SimpleNamespace(sees={}, world=None, homed=0, stopped=0, track=[], made=[], fail_at=None)

    async def make_rig(name, camera, arm=None, **kwargs):
        calls.made.append((name, kwargs))
        return SimpleNamespace(name=name, camera=camera, arm=arm)

    async def step_all(rig_list, now_s, *, track=True):
        calls.track.append(track)
        t = calls.world.t
        if calls.fail_at is not None and t >= calls.fail_at:
            raise RuntimeError("camera fell over")
        return {r.name: ((320.0, 240.0, 20.0) if calls.sees.get(r.name, lambda t: True)(t) else None) for r in rig_list}

    async def home_all(rig_list):
        calls.homed += 1

    async def stop_all(rig_list):
        calls.stopped += 1

    monkeypatch.setattr(multirun.multicam, "make_rig", make_rig)
    monkeypatch.setattr(multirun.multicam, "step_all", step_all)
    monkeypatch.setattr(multirun.multicam, "home_all", home_all)
    monkeypatch.setattr(multirun.multicam, "stop_all", stop_all)
    return calls


def go(world, views, params, **kwargs):
    return asyncio.run(run_multi(world, views, params, clock=lambda: 0.0, **kwargs))


def two_cameras(world, rigs, lost_from=2.0):
    """`a` faces the ball until `lost_from`, then turns away and stops seeing it. `b` always has it."""
    rigs.world = world
    rigs.sees = {"a": lambda t: t < lost_from, "b": lambda t: True}
    return [
        View("a", Cam(), Arm(world, facing=lambda t: t < lost_from)),
        View("b", Cam(), Arm(world)),
    ]


def test_one_camera_on_the_ball_passes(rigs):
    world = World()
    rigs.world = world
    result = go(world, [View("a", Cam(), Arm(world))], Params(layup=False))
    assert result["passed"] is True
    assert result["metrics"]["in_frame_pct"] == 100.0
    assert result["metrics"]["switches"] == 0
    assert result["metrics"]["active_camera"] == "a"
    assert result["metrics"]["samples"] >= 115
    assert result["metrics"]["cameras"] == ["a"]
    assert (rigs.homed, rigs.stopped) == (1, 1)


def test_it_switches_when_the_active_camera_loses_the_ball_and_still_passes(rigs):
    world = World()
    result = go(world, two_cameras(world, rigs), Params(layup=False))
    metrics = result["metrics"]
    assert metrics["switches"] == 1
    assert metrics["active_camera"] == "b"
    assert 2.0 < metrics["longest_gap_s"] <= 3.0   # 2 s to decide, then the switch
    assert result["passed"] is True
    assert "1 camera switch" in result["summary"] and "ended on b" in result["summary"]


def test_with_switching_off_the_same_run_fails(rigs):
    world = World()
    result = go(world, two_cameras(world, rigs), Params(layup=False, switch=False))
    assert result["passed"] is False
    assert result["metrics"]["switches"] == 0
    assert result["metrics"]["active_camera"] == "a"
    assert "lost the ball" in result["summary"]


def test_no_camera_ever_sees_the_ball(rigs):
    world = World()
    rigs.world = world
    rigs.sees = {"a": lambda t: False}
    result = go(world, [View("a", Cam(), Arm(world))], Params(layup=False))
    assert result["passed"] is False
    assert result["summary"] == "no camera found the ball within 3.0 s"
    assert (rigs.homed, rigs.stopped) == (1, 1)


def test_seen_but_never_in_the_region_fails_to_lock_on(rigs):
    world = World()
    rigs.world = world
    result = go(world, [View("a", Cam(), Arm(world, facing=lambda t: False))], Params(layup=False))
    assert result["passed"] is False
    assert result["summary"] == "saw the ball but could not lock on within 3.0 s"


def test_the_layup_starts_at_lock_on_and_the_run_lasts_until_it_ends(rigs):
    world = World()
    rigs.world = world
    layup = Layup(loops=900)   # longer than the 12 s window
    result = go(world, [View("a", Cam(), Arm(world))], Params(layup=True), make_layup=lambda: layup)
    assert layup.started
    assert result["passed"] is True
    assert result["metrics"]["layup_grabbed"] is True and result["metrics"]["layup_scored"] is True
    assert result["metrics"]["longest_gap_s"] == 0.0
    assert result["metrics"]["samples"] > 150   # well past the 12 s window


def test_a_layup_that_never_ends_is_cut_off_at_max_window(rigs):
    world = World()
    rigs.world = world
    result = go(
        world, [View("a", Cam(), Arm(world))], Params(layup=True, window_s=5.0, max_window_s=8.0),
        make_layup=lambda: Layup(loops=10**9),
    )
    assert result["passed"] is True
    assert result["metrics"]["layup_scored"] is False
    assert 79 <= result["metrics"]["samples"] <= 81


def test_track_false_is_passed_on_and_the_arms_are_not_sent_home(rigs):
    world = World()
    rigs.world = world
    go(world, [View("a", Cam(), Arm(world))], Params(layup=False, track=False))
    assert set(rigs.track) == {False}
    assert (rigs.homed, rigs.stopped) == (0, 1)


def test_an_error_mid_run_still_stops_and_homes_the_arms(rigs):
    world = World()
    rigs.world = world
    rigs.fail_at = 1.0
    with pytest.raises(RuntimeError):
        go(world, [View("a", Cam(), Arm(world))], Params(layup=False))
    assert (rigs.homed, rigs.stopped) == (1, 1)


def test_a_camera_with_no_arm_is_checked_against_what_it_detected(rigs):
    world = World()
    rigs.world = world
    result = go(world, [View("sky", Cam(), None, last_resort=True)], Params(layup=False))
    assert result["passed"] is True
    assert result["metrics"]["active_camera"] == "sky"


def test_last_resort_cameras_are_handed_to_the_director_as_such(rigs):
    world = World()
    views = two_cameras(world, rigs)
    views[1].last_resort = True
    result = go(world, views, Params(layup=False))
    assert result["metrics"]["switches"] == 1 and result["metrics"]["active_camera"] == "b"


def test_too_slow_a_loop_fails_as_not_enough_samples(rigs):
    world = World()
    rigs.world = world
    result = go(world, [View("a", Cam(), Arm(world))], Params(layup=False, min_loop_hz=20.0))
    assert result["passed"] is False
    assert result["summary"].startswith("not enough samples")


def test_no_cameras_is_a_failure_not_a_crash():
    assert go(World(), [], Params())["passed"] is False


def test_rig_settings_reach_multicam(rigs):
    world = World()
    rigs.world = world
    go(world, [View("a", Cam(), Arm(world), home_deg=[1, 2, 3, 4, 5, 6], pan_sign=-1.0)], Params(layup=False))
    assert rigs.made == [("a", {"home_deg": [1, 2, 3, 4, 5, 6], "pan_sign": -1.0, "tilt_sign": 1.0})]


def test_the_result_is_plain_json(rigs):
    world = World()
    result = go(world, two_cameras(world, rigs), Params(layup=True), make_layup=lambda: Layup())
    assert json.loads(json.dumps(result)) == result
    assert set(result) == {"passed", "summary", "metrics"}


def test_the_run_tells_the_director_camera_which_camera_is_active(rigs):
    from models import live_view

    live_view.clear()
    world = World()
    rigs.world = world
    result = go(world, [View("a", Cam(), Arm(world))], Params(layup=False))
    assert live_view.get_active() == result["metrics"]["active_camera"] == "a"
    live_view.clear()
