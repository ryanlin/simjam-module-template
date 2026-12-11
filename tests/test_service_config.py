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
