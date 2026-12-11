"""The director camera: one camera that shows whichever camera has the ball."""

import asyncio
import io

import numpy as np
import pytest
from PIL import Image
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from models import live_view
from models.detect import read_rgb_image
from models.director_cam import DirectorCam, camera_names, choose, frame


@pytest.fixture(autouse=True)
def fresh_view():
    live_view.clear()
    yield
    live_view.clear()


def jpeg(colour, size=(640, 480)):
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, format="JPEG")
    return out.getvalue()


class Cam:
    """A colour camera: `name`, and one JPEG of a single colour per read."""

    def __init__(self, name, colour, size=(640, 480), source="color"):
        self.name, self.colour, self.size, self.source, self.reads = name, colour, size, source, 0

    async def get_images(self, *, filter_source_names=None, **kwargs):
        self.reads += 1
        if filter_source_names and self.source not in filter_source_names:
            return [], None
        return [NamedImage(self.source, jpeg(self.colour, self.size), CameraMimeType.JPEG)], None


def director(*cams, **attrs):
    cam = DirectorCam("director-cam")
    cam.cameras = {c.name: c for c in cams}
    cam.default = attrs.get("default", cams[0].name)
    cam.width, cam.height = attrs.get("width", 640), attrs.get("height", 480)
    return cam


def shown(cam):
    """The picture the director camera returns now, as an array."""
    images, metadata = asyncio.run(cam.get_images())
    assert len(images) == 1 and images[0].name == "color" and images[0].mime_type == CameraMimeType.JPEG
    assert metadata.captured_at.seconds > 0
    return np.asarray(Image.open(io.BytesIO(images[0].data)).convert("RGB"))


def mostly(picture, colour):
    middle = picture[picture.shape[0] // 2, picture.shape[1] // 2].astype(int)
    return all(abs(int(a) - b) < 30 for a, b in zip(middle, colour))


RED, GREEN, BLUE = (200, 30, 30), (30, 200, 30), (30, 30, 200)


# --- live_view ----------------------------------------------------------------

def test_no_active_camera_until_one_is_set():
    assert live_view.get_active() is None
    live_view.set_active("sky-cam")
    assert live_view.get_active() == "sky-cam"
    live_view.set_active(None)
    assert live_view.get_active() is None


def test_a_remembered_frame_is_given_back_until_it_is_stale():
    now = [100.0]
    live_view.remember("wrist-cam", "picture", clock=lambda: now[0])
    assert live_view.latest("wrist-cam", clock=lambda: now[0]) == "picture"
    now[0] += live_view.FRESH_S + 0.1
    assert live_view.latest("wrist-cam", clock=lambda: now[0]) is None
    assert live_view.latest("sky-cam") is None


def test_a_camera_without_a_name_is_not_remembered():
    live_view.remember(None, "picture")
    live_view.remember("", "picture")
    assert live_view._frames == {}


def test_reading_a_camera_for_detection_remembers_its_frame():
    cam = Cam("wrist-cam", RED)
    asyncio.run(read_rgb_image(cam))
    assert live_view.latest("wrist-cam").data == jpeg(RED)


# --- choosing and framing -----------------------------------------------------

def test_the_active_camera_is_shown_if_it_is_one_of_ours():
    names = ["wrist-cam", "sky-cam"]
    assert choose("sky-cam", names, "wrist-cam") == "sky-cam"
    assert choose(None, names, "wrist-cam") == "wrist-cam"
    assert choose("broadcast-cam", names, "wrist-cam") == "wrist-cam"


def test_every_frame_comes_out_one_size_whatever_the_source():
    for size in [(640, 480), (1280, 720), (320, 480)]:
        out = Image.open(io.BytesIO(frame(Image.new("RGB", size, GREEN), "sky-cam")))
        assert out.size == (640, 480)


def test_a_wider_picture_gets_black_bars_not_stretched():
    out = np.asarray(Image.open(io.BytesIO(frame(Image.new("RGB", (1280, 720), GREEN), ""))).convert("RGB"))
    assert out[2, 320].max() < 40          # top bar is black
    assert out[477, 320].max() < 40        # bottom bar is black
    assert mostly(out, GREEN)              # the picture is in the middle


def test_the_camera_name_is_written_in_the_corner():
    plain = np.asarray(Image.open(io.BytesIO(frame(Image.new("RGB", (640, 480), GREEN), ""))).convert("RGB")).astype(int)
    named = np.asarray(Image.open(io.BytesIO(frame(Image.new("RGB", (640, 480), GREEN), "sky-cam"))).convert("RGB")).astype(int)
    assert np.abs(plain[:30, :120] - named[:30, :120]).max() > 100   # the label changed the corner
    assert np.abs(plain[200:, 300:] - named[200:, 300:]).max() < 30  # and nothing else


# --- the camera ---------------------------------------------------------------

def test_between_runs_it_shows_the_default_camera_by_reading_it():
    wrist, sky = Cam("wrist-cam", RED), Cam("sky-cam", GREEN)
    cam = director(wrist, sky)
    assert cam.showing() == "wrist-cam"
    assert mostly(shown(cam), RED)
    assert (wrist.reads, sky.reads) == (1, 0)


def test_it_cuts_to_the_active_camera_and_back_when_the_run_resets():
    wrist, sky = Cam("wrist-cam", RED), Cam("sky-cam", GREEN, size=(1280, 720), source="sky-cam")
    cam = director(wrist, sky)
    live_view.set_active("sky-cam")
    picture = shown(cam)
    assert cam.showing() == "sky-cam" and picture.shape[:2] == (480, 640) and mostly(picture, GREEN)
    live_view.set_active("wrist-cam")
    assert mostly(shown(cam), RED)
    live_view.set_active(None)
    assert cam.showing() == "wrist-cam"


def test_during_a_run_it_shows_the_runs_own_frame_and_reads_nothing():
    wrist, sky = Cam("wrist-cam", RED), Cam("sky-cam", GREEN)
    cam = director(wrist, sky)
    asyncio.run(read_rgb_image(sky))        # what the run's loop does every iteration
    live_view.set_active("sky-cam")
    reads = sky.reads
    assert mostly(shown(cam), GREEN)
    assert mostly(shown(cam), GREEN)
    assert sky.reads == reads               # no extra camera reads for the view


def test_an_active_camera_it_was_not_given_falls_back_to_the_default():
    cam = director(Cam("wrist-cam", RED), Cam("sky-cam", GREEN))
    live_view.set_active("broadcast-cam")
    assert mostly(shown(cam), RED)


def test_properties_report_the_fixed_size_and_no_point_cloud():
    cam = director(Cam("wrist-cam", RED), width=800, height=600)
    properties = asyncio.run(cam.get_properties())
    assert (properties.intrinsic_parameters.width_px, properties.intrinsic_parameters.height_px) == (800, 600)
    assert properties.supports_pcd is False
    with pytest.raises(NotImplementedError):
        asyncio.run(cam.get_point_cloud())


def test_the_showing_command_says_which_camera_is_on():
    cam = director(Cam("wrist-cam", RED), Cam("sky-cam", GREEN))
    live_view.set_active("sky-cam")
    assert asyncio.run(cam.do_command({"command": "showing"})) == {
        "showing": "sky-cam", "active": "sky-cam", "cameras": ["wrist-cam", "sky-cam"],
    }
    with pytest.raises(ValueError):
        asyncio.run(cam.do_command({"command": "other"}))


# --- config -------------------------------------------------------------------

def config(**attrs):
    return ComponentConfig(name="director-cam", attributes=dict_to_struct(attrs))


def test_the_listed_cameras_are_its_dependencies():
    assert DirectorCam.validate_config(config(cameras=["wrist-cam", "sky-cam"])) == (["wrist-cam", "sky-cam"], [])


@pytest.mark.parametrize("attrs", [
    {},
    {"cameras": []},
    {"cameras": ["wrist-cam", "wrist-cam"]},
    {"cameras": ["wrist-cam"], "default": "sky-cam"},
    {"cameras": ["wrist-cam"], "width": 4},
])
def test_bad_attributes_are_rejected(attrs):
    with pytest.raises(ValueError):
        camera_names(attrs)


def test_the_machine_config_has_a_director_camera_over_the_runs_cameras():
    import json
    from pathlib import Path

    machine = json.loads((Path(__file__).resolve().parent.parent / "machine-configs" / "isaac.json").read_text())
    cam = next(c for c in machine["components"] if c["name"] == "director-cam")
    service = next(s for s in machine["services"] if s["name"] == "simjam-test")
    assert cam["model"] == "hackathons:sim-lab-green:director-cam" and cam["api"] == "rdk:component:camera"
    assert cam["attributes"]["cameras"] == [entry["camera"] for entry in service["attributes"]["cameras"]]
