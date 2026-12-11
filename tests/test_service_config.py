"""The simjam-test service's attributes for the multi-camera run (#29)."""

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from models.simjam_test import SimJamTest


def config(**attrs):
    return ComponentConfig(name="simjam-test", attributes=dict_to_struct(attrs))


def test_without_cameras_the_dependencies_are_the_single_arm_ones():
    required, optional = SimJamTest.validate_config(config())
    assert required == ["sim-world", "pick-arm", "wrist-cam"]
    assert optional == []


def test_cameras_and_their_arms_become_dependencies_once_each():
    required, _ = SimJamTest.validate_config(config(cameras=[
        {"camera": "wrist-cam", "arm": "pick-arm"},
        {"camera": "baseline-cam-left", "arm": "baseline-arm-left"},
        {"camera": "sky-cam", "last_resort": True},
    ]))
    assert required == ["sim-world", "pick-arm", "wrist-cam", "baseline-cam-left", "baseline-arm-left", "sky-cam"]


def test_a_camera_can_be_given_as_just_its_name():
    required, _ = SimJamTest.validate_config(config(cameras=["sky-cam"]))
    assert required[-1] == "sky-cam"


@pytest.mark.parametrize("attrs", [
    {"cameras": [{"arm": "pick-arm"}]},
    {"cameras": ["sky-cam", {"camera": "sky-cam"}]},
    {"lose_after_s": 0},
    {"max_window_s": -1},
    {"hoop": [1.0, 2.0]},
])
def test_bad_attributes_are_rejected(attrs):
    with pytest.raises(ValueError):
        SimJamTest.validate_config(config(**attrs))


# --- the fast break's figure and ball wait at the start (after a run, and after a restart) ---

class _World:
    def __init__(self):
        self.commands = []

    async def do_command(self, command):
        self.commands.append(dict(command))
        return {}


def _service(play="fast_break"):
    from types import SimpleNamespace

    service = SimJamTest.__new__(SimJamTest)
    service.world, service.ball = _World(), "ball"
    service.multi = SimpleNamespace(play=play)
    service.last_result = None
    return service


def test_after_a_fast_break_run_the_figure_and_ball_go_back_to_the_start(monkeypatch):
    import asyncio

    from models import simjam_test

    monkeypatch.setattr(simjam_test, "SHOW_END_S", 0.0)
    service = _service()

    async def run_task():
        return {"passed": True, "summary": "ok", "metrics": {}}

    service.run_task = run_task
    result = asyncio.run(service.run())
    assert result["passed"] is True
    assert service.world.commands == [{"command": "park_props", "props": ["brunson", "ball"]}]


def test_a_failed_or_crashed_run_still_puts_them_back(monkeypatch):
    import asyncio

    from models import simjam_test

    monkeypatch.setattr(simjam_test, "SHOW_END_S", 0.0)
    service = _service()

    async def run_task():
        raise RuntimeError("camera fell over")

    service.run_task = run_task
    result = asyncio.run(service.run())
    assert result["passed"] is False
    assert service.world.commands[-1]["command"] == "park_props"


def test_the_bouncing_ball_task_is_left_alone():
    import asyncio

    service = _service(play="layup")

    async def run_task():
        return {"passed": True, "summary": "ok", "metrics": {}}

    service.run_task = run_task
    asyncio.run(service.run())
    assert service.world.commands == []


def test_a_world_that_will_not_answer_does_not_break_the_run(monkeypatch):
    import asyncio

    from models import simjam_test

    monkeypatch.setattr(simjam_test, "SHOW_END_S", 0.0)
    service = _service()

    async def broken(command):
        raise RuntimeError("world is restarting")

    service.world.do_command = broken

    async def run_task():
        return {"passed": True, "summary": "ok", "metrics": {}}

    service.run_task = run_task
    assert asyncio.run(service.run())["passed"] is True
