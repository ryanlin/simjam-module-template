"""The ball's authored colour should display as basketball orange and still be found by `find_ball`.

USD colours are linear; a camera image is sRGB. These tests convert the
authored diffuse colour the way a renderer displays it, without lighting.
Rendered frames come out a few degrees yellower (lighting, glow and tone
mapping), so the hue band below leaves room for that.
"""

import colorsys
import pathlib
import re

import numpy as np
import pytest

from models.detect import find_ball

BALL = pathlib.Path(__file__).resolve().parents[1] / "assets" / "ball.usda"


def linear_to_srgb(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def authored(name: str):
    match = re.search(rf"color3f {re.escape(name)} = \(([^)]*)\)", BALL.read_text())
    assert match, f"{name} not found in ball.usda"
    return tuple(float(v) for v in match.group(1).split(","))


def displayed_rgb():
    return tuple(round(255 * linear_to_srgb(c)) for c in authored("inputs:diffuseColor"))


def test_displayed_colour_is_basketball_orange_not_yellow():
    r, g, b = displayed_rgb()
    hue = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0] * 360
    # basketball orange is about 15 to 25 degrees; the old ball displayed at about 35 and rendered at 45
    assert 12 <= hue <= 25, f"hue {hue:.0f} deg from RGB {(r, g, b)}"


def test_display_colour_matches_the_material():
    match = re.search(r"primvars:displayColor = \[\(([^)]*)\)\]", BALL.read_text())
    assert tuple(float(v) for v in match.group(1).split(",")) == authored("inputs:diffuseColor")


def test_glow_has_the_same_hue_as_the_surface():
    """A glow with more green than the surface pushes the rendered hue toward yellow."""
    dr, dg, _ = authored("inputs:diffuseColor")
    er, eg, eb = authored("inputs:emissiveColor")
    assert eb == 0
    assert eg / er <= dg / dr + 1e-9


@pytest.mark.parametrize("brightness", [0.6, 0.8, 1.0, 1.2])
def test_detector_finds_the_new_colour(brightness):
    rgb = np.clip(np.array(displayed_rgb()) * brightness, 0, 255).astype(np.uint8)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[:] = (40, 70, 160)  # the blue paint it bounces on
    yy, xx = np.mgrid[:480, :640]
    image[(xx - 320) ** 2 + (yy - 240) ** 2 <= 28 ** 2] = rgb
    found = find_ball(image)
    assert found is not None
    u, v, radius = found
    assert (u, v) == pytest.approx((320, 240), abs=1)
    assert radius == pytest.approx(28, abs=2)
