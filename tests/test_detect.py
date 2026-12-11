import asyncio
import io
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from models.detect import DEFAULT_BALL_COLOR, DEFAULT_MIN_PIXELS, find_ball, read_rgb_image

FIXTURES = Path(__file__).resolve().parent / "fixtures"
WIDTH, HEIGHT = 640, 480
FLOOR_BLUE = (30, 70, 120)  # roughly the grid floor the wrist camera looks at


def scene(*discs, background=FLOOR_BLUE):
    """A 640x480 RGB array with a filled disc for each (u, v, radius, colour)."""
    image = Image.new("RGB", (WIDTH, HEIGHT), background)
    draw = ImageDraw.Draw(image)
    for u, v, radius, colour in discs:
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=colour)
    return np.asarray(image)


def fixture(name):
    return np.asarray(Image.open(FIXTURES / name).convert("RGB"))


# --- generated images -------------------------------------------------------

def test_ball_in_the_centre_is_found_at_the_centre():
    u, v, radius = find_ball(scene((320, 240, 27, DEFAULT_BALL_COLOR)))
    assert (u, v) == pytest.approx((320, 240), abs=0.5)
    assert radius == pytest.approx(27, abs=1)


def test_u_is_across_and_v_is_down():
    u, v, _ = find_ball(scene((500, 100, 27, DEFAULT_BALL_COLOR)))
    assert (u, v) == pytest.approx((500, 100), abs=0.5)


def test_ball_near_an_edge_is_found_where_it_is():
    u, v, radius = find_ball(scene((WIDTH - 30, 240, 27, DEFAULT_BALL_COLOR)))
    assert (u, v) == pytest.approx((WIDTH - 30, 240), abs=0.5)
    assert radius == pytest.approx(27, abs=1)


def test_ball_cut_off_by_the_edge_is_still_found_but_pulled_inward():
    # Centre on the left edge: only the right half is visible.
    u, v, radius = find_ball(scene((0, 240, 27, DEFAULT_BALL_COLOR)))
    assert 0 < u < 27
    assert v == pytest.approx(240, abs=0.5)
    assert radius < 27


def test_no_ball_returns_none():
    assert find_ball(scene()) is None


def test_speck_below_the_minimum_size_is_ignored():
    # radius 2 is about 13 pixels; the default minimum is 25
    assert find_ball(scene((320, 240, 2, DEFAULT_BALL_COLOR))) is None
    assert find_ball(scene((320, 240, 2, DEFAULT_BALL_COLOR)), min_pixels=5) is not None


def test_minimum_size_is_inclusive():
    image = scene()
    image = image.copy()
    image[100, 100:100 + DEFAULT_MIN_PIXELS] = DEFAULT_BALL_COLOR
    assert find_ball(image) is not None
    image[100, 100] = FLOOR_BLUE
    assert find_ball(image) is None


@pytest.mark.parametrize(
    "colour",
    [(128, 128, 128), (255, 255, 255), (0, 0, 0), (30, 20, 0), (0, 107, 181), (235, 235, 235), (217, 217, 230)],
    ids=["grey", "white", "black", "very dark orange", "jersey blue", "shorts white", "wall"],
)
def test_colours_that_are_not_the_ball_are_ignored(colour):
    assert find_ball(scene((320, 240, 40, colour))) is None


@pytest.mark.parametrize("colour", [(255, 140, 0), (255, 190, 20), (200, 130, 10), (250, 170, 60)])
def test_shaded_and_highlighted_orange_still_counts(colour):
    u, v, _ = find_ball(scene((200, 300, 27, colour)))
    assert (u, v) == pytest.approx((200, 300), abs=0.5)


def test_other_colour_objects_do_not_move_the_centroid():
    image = scene((320, 240, 27, DEFAULT_BALL_COLOR), (100, 100, 60, (235, 235, 235)), (500, 400, 60, (0, 107, 181)))
    u, v, _ = find_ball(image)
    assert (u, v) == pytest.approx((320, 240), abs=0.5)


def test_target_colour_and_tolerance_are_parameters():
    green_ball = scene((320, 240, 27, (0, 200, 0)))
    assert find_ball(green_ball) is None
    assert find_ball(green_ball, color=(0, 255, 0)) is not None
    yellow_ball = scene((320, 240, 27, (255, 255, 0)))  # 21 degrees from the default target
    assert find_ball(yellow_ball) is not None
    assert find_ball(yellow_ball, tolerance=10) is None


def test_red_target_matches_hues_on_both_sides_of_the_wraparound():
    # Hue 0 is red; just below it the hue wraps to magenta-red at the top of the scale.
    for colour in [(255, 0, 0), (255, 40, 0), (255, 0, 40)]:
        assert find_ball(scene((320, 240, 27, colour)), color=(255, 0, 0), tolerance=15) is not None
    assert find_ball(scene((320, 240, 27, (255, 0, 128))), color=(255, 0, 0), tolerance=15) is None


def test_wraparound_distance_is_the_same_in_both_directions():
    # Both colours are about 6 degrees from red, on opposite sides of hue 0.
    # Pillow rounds hue down to whole steps of 1.4 degrees, so leave that much slack.
    for colour in [(255, 26, 0), (255, 0, 26)]:
        image = scene((320, 240, 27, colour))
        assert find_ball(image, color=(255, 0, 0), tolerance=9) is not None
        assert find_ball(image, color=(255, 0, 0), tolerance=4) is None


def test_result_is_plain_floats():
    result = find_ball(scene((320, 240, 27, DEFAULT_BALL_COLOR)))
    assert [type(x) for x in result] == [float, float, float]


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((480, 640), np.uint8),
        np.zeros((480, 640, 4), np.uint8),
        np.zeros((0, 640, 3), np.uint8),
        np.zeros((480, 640, 3), np.float32),
        [[(0, 0, 0)]],
    ],
    ids=["no channels", "rgba", "empty", "float", "list"],
)
def test_bad_images_raise_instead_of_reporting_no_ball(image):
    with pytest.raises(ValueError):
        find_ball(image)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"color": (128, 128, 128)},
        {"color": (255, 165)},
        {"color": (300, 0, 0)},
        {"tolerance": -1},
        {"tolerance": 181},
        {"tolerance": math.nan},
        {"min_pixels": 0},
        {"min_pixels": 2.5},
        {"min_saturation": 1.5},
        {"min_value": -0.1},
    ],
    ids=lambda kwargs: f"{next(iter(kwargs))}={next(iter(kwargs.values()))}",
)
def test_bad_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        find_ball(scene(), **kwargs)


# --- real wrist-cam frames --------------------------------------------------
# Read from team-green with the arm at home and the Brunson figure in the scene.

def test_real_frame_with_the_ball_and_the_figure():
    u, v, radius = find_ball(fixture("wrist_ball_and_figure.jpg"))
    assert (u, v) == pytest.approx((511, 216), abs=2)
    assert radius == pytest.approx(28.5, abs=2)


def test_real_frame_with_only_the_figure_has_no_ball():
    assert find_ball(fixture("wrist_figure_only.jpg")) is None


def test_real_frame_has_nothing_ball_coloured_away_from_the_ball():
    # Blank out the ball: the figure, walls, floor and shadows must not match,
    # even with a speck-sized minimum.
    image = fixture("wrist_ball_and_figure.jpg").copy()
    image[216 - 45:216 + 45, 511 - 45:511 + 45] = 0
    assert find_ball(image, min_pixels=1) is None


# --- read_rgb_image ---------------------------------------------------------

class FakeCamera:
    def __init__(self, images, delay=0.0):
        self.images = images
        self.delay = delay
        self.asked_for = None

    async def get_images(self, *, filter_source_names=None, **kwargs):
        self.asked_for = filter_source_names
        await asyncio.sleep(self.delay)
        return self.images, None


def named_image(name, array, image_format="PNG"):
    from viam.media.video import CameraMimeType, NamedImage

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=image_format)
    mime = CameraMimeType.PNG if image_format == "PNG" else CameraMimeType.JPEG
    return NamedImage(name, buffer.getvalue(), mime)


def test_read_rgb_image_decodes_the_color_source():
    picture = scene((320, 240, 27, DEFAULT_BALL_COLOR))
    camera = FakeCamera([named_image("depth", np.zeros((HEIGHT, WIDTH, 3), np.uint8)), named_image("color", picture)])
    rgb = asyncio.run(read_rgb_image(camera))
    assert camera.asked_for == ["color"]
    assert rgb.dtype == np.uint8 and rgb.shape == (HEIGHT, WIDTH, 3)
    assert np.array_equal(rgb, picture)
    assert find_ball(rgb) is not None


def test_read_rgb_image_decodes_the_camera_jpeg():
    data = (FIXTURES / "wrist_ball_and_figure.jpg").read_bytes()
    from viam.media.video import CameraMimeType, NamedImage

    rgb = asyncio.run(read_rgb_image(FakeCamera([NamedImage("color", data, CameraMimeType.JPEG)])))
    assert rgb.shape == (HEIGHT, WIDTH, 3)
    assert find_ball(rgb) is not None


def test_read_rgb_image_without_a_color_source_raises():
    camera = FakeCamera([named_image("depth", np.zeros((4, 4, 3), np.uint8))])
    with pytest.raises(ValueError, match="color"):
        asyncio.run(read_rgb_image(camera))


def test_read_rgb_image_reads_a_colour_only_camera_named_after_itself():
    # the added court cameras have no depth, and their one image is named after the camera
    picture = scene((320, 240, 27, DEFAULT_BALL_COLOR))
    camera = FakeCamera([named_image("baseline-cam-left", picture)])
    rgb = asyncio.run(read_rgb_image(camera))
    assert np.array_equal(rgb, picture)
    again = asyncio.run(read_rgb_image(camera))
    assert np.array_equal(again, picture)


def test_read_rgb_image_with_undecodable_data_raises_value_error():
    from viam.media.video import CameraMimeType, NamedImage

    camera = FakeCamera([NamedImage("color", b"not an image", CameraMimeType.JPEG)])
    with pytest.raises(ValueError, match="decoded"):
        asyncio.run(read_rgb_image(camera))


def test_read_rgb_image_times_out():
    camera = FakeCamera([], delay=1.0)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(read_rgb_image(camera, timeout=0.01))


@pytest.mark.parametrize("timeout", [0, -1, math.inf])
def test_read_rgb_image_rejects_a_bad_timeout(timeout):
    with pytest.raises(ValueError):
        asyncio.run(read_rgb_image(FakeCamera([]), timeout=timeout))


class ColourOnlyCamera:
    """Like the cameras added in #38: one image, and nothing when asked for "color" by name."""

    def __init__(self, images):
        self.images, self.calls = images, []

    async def get_images(self, *, filter_source_names=None, **kwargs):
        self.calls.append(filter_source_names)
        if filter_source_names:
            return [image for image in self.images if image.name in filter_source_names], None
        return self.images, None


def test_read_rgb_image_reads_a_colour_only_camera_with_an_unnamed_source():
    picture = scene((320, 240, 27, DEFAULT_BALL_COLOR))
    camera = ColourOnlyCamera([named_image("", picture)])
    rgb = asyncio.run(read_rgb_image(camera))
    assert np.array_equal(rgb, picture)
    assert camera.calls == [["color"], None]


def test_read_rgb_image_asks_a_colour_only_camera_once_after_the_first_time():
    camera = ColourOnlyCamera([named_image("rgb", scene())])
    asyncio.run(read_rgb_image(camera))
    asyncio.run(read_rgb_image(camera))
    assert camera.calls == [["color"], None, None]


def test_read_rgb_image_never_takes_a_depth_map_for_the_picture():
    camera = ColourOnlyCamera([named_image("depth", np.zeros((HEIGHT, WIDTH, 3), np.uint8))])
    with pytest.raises(ValueError):
        asyncio.run(read_rgb_image(camera))


class FlakyDepthCamera:
    """Like wrist-cam: has "color" and "depth", but answers the first request with nothing,
    as a camera coming out of its idle pause can."""

    def __init__(self, images):
        self.images, self.calls = images, []

    async def get_images(self, *, filter_source_names=None, **kwargs):
        self.calls.append(filter_source_names)
        if len(self.calls) == 1:
            return [], None
        if filter_source_names:
            return [image for image in self.images if image.name in filter_source_names], None
        return self.images, None


def test_read_rgb_image_keeps_asking_a_depth_camera_for_color_after_one_empty_reply():
    picture = scene((320, 240, 27, DEFAULT_BALL_COLOR))
    camera = FlakyDepthCamera([named_image("color", picture), named_image("depth", np.zeros((HEIGHT, WIDTH, 3), np.uint8))])
    assert np.array_equal(asyncio.run(read_rgb_image(camera)), picture)
    assert np.array_equal(asyncio.run(read_rgb_image(camera)), picture)
    # empty reply, fall back to everything once, then by name again: never everything twice
    assert camera.calls == [["color"], None, ["color"]]


def test_a_new_camera_is_not_mistaken_for_a_dead_colour_only_one():
    # Python reuses the ids of dead objects. Remembering cameras by id made a
    # new camera inherit a dead one's "has no color source" mark.
    for _ in range(50):
        asyncio.run(read_rgb_image(ColourOnlyCamera([named_image("rgb", scene())])))
    for _ in range(50):
        camera = FakeCamera([named_image("color", scene())])
        asyncio.run(read_rgb_image(camera))
        assert camera.asked_for == ["color"]


@pytest.mark.parametrize("red", [(173, 9, 14), (223, 62, 78), (215, 53, 66)])
def test_three_on_three_red_jerseys_do_not_shift_ball(red):
    image = scene((180, 220, 24, DEFAULT_BALL_COLOR), (440, 300, 100, red))
    u, v, _ = find_ball(image)
    assert (u, v) == pytest.approx((180, 220), abs=0.5)
    assert find_ball(scene((440, 300, 100, red))) is None


@pytest.mark.parametrize("skin", [(170, 125, 90), (145, 110, 80), (215, 161, 121)])
def test_three_on_three_profile_ignores_six_figures_skin(skin):
    from models.detect import find_three_on_three_ball
    image = scene((180, 220, 24, (250, 75, 14)), (440, 300, 100, skin), (100, 400, 45, (173, 9, 14)))
    u, v, _ = find_three_on_three_ball(image)
    assert (u, v) == pytest.approx((180, 220), abs=0.5)
    assert find_three_on_three_ball(scene((440, 300, 100, skin))) is None
