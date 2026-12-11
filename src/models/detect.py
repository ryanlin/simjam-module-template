"""Find the ball in RGB wrist-camera frames.

``find_ball`` works on an RGB uint8 array without a camera or simulator. Its
coordinates are pixels from the top-left: u increases right, v increases down.
``read_rgb_image`` reads the color source of a Viam RGB-D camera such as
``wrist-cam``. Neither function moves the arm or changes machine configuration.
"""

from __future__ import annotations

import asyncio
import math
import weakref
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

if TYPE_CHECKING:
    from viam.components.camera import Camera


# Start with orange and allow yellow-orange highlights from Isaac's lighting.
# Tune these against rendered images rather than the USD material color alone.
DEFAULT_BALL_COLOR = (250, 75, 14)
DEFAULT_TOLERANCE = 7.0  # Hue distance in degrees, including wraparound at red.
DEFAULT_MIN_PIXELS = 25
DEFAULT_MIN_SATURATION = 0.4  # Keep orange highlights while rejecting gray.
DEFAULT_MIN_VALUE = 0.15


def _ball_region(mask: NDArray[np.bool_], min_pixels: int) -> tuple[float, float, float] | None:
    """Select one compact connected region, rather than averaging all orange.

    Runs of adjacent pixels are joined between rows. This avoids a Python
    flood-fill over every pixel of a camera frame. Small morphology kernels
    bridge leather seams and remove isolated skin highlights.
    """
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    binary = binary.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    binary = binary.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    clean = np.asarray(binary) != 0
    edges = np.diff(np.pad(clean.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    starts_y, starts_x = np.nonzero(edges == 1)
    _, ends_x = np.nonzero(edges == -1)
    parents, runs = [], []

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    previous, current, last_y = [], [], -2
    for y, left, right in zip(starts_y, starts_x, ends_x):
        y, left, right = int(y), int(left), int(right)
        if y != last_y:
            previous = current if y == last_y + 1 else []
            current, last_y = [], y
        index = len(parents)
        parents.append(index)
        runs.append((y, left, right))
        for other in previous:
            _, other_left, other_right = runs[other]
            if other_right < left:
                continue
            if other_left > right:
                break
            parents[root(index)] = root(other)
        current.append(index)

    regions = {}
    for index, (y, left, right) in enumerate(runs):
        key = root(index)
        # Use only genuinely color-matching pixels for center and radius;
        # morphology decides membership but does not invent observations.
        columns = np.flatnonzero(mask[y, left:right]) + left
        count = len(columns)
        if not count:
            continue
        stats = regions.setdefault(key, [0, 0, 0, left, right, y, y])
        stats[0] += count
        stats[1] += int(columns.sum())
        stats[2] += y * count
        stats[3], stats[4] = min(stats[3], left), max(stats[4], right)
        stats[5], stats[6] = min(stats[5], y), max(stats[6], y)
    best, score = None, 0.0
    for count, sum_x, sum_y, left, right, top, bottom in regions.values():
        width, height = right - left, bottom - top + 1
        aspect = width / height
        fill = count / (width * height)
        if count < min_pixels or not 0.55 <= aspect <= 1.8 or fill < 0.45:
            continue
        candidate_score = count * min(aspect, 1 / aspect)
        if candidate_score > score:
            best = (sum_x / count, sum_y / count, math.sqrt(count / math.pi))
            score = candidate_score
    return best


def find_ball(
    image: NDArray[np.uint8],
    *,
    color: Sequence[int] = DEFAULT_BALL_COLOR,
    tolerance: float = DEFAULT_TOLERANCE,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    min_saturation: float = DEFAULT_MIN_SATURATION,
    min_value: float = DEFAULT_MIN_VALUE,
) -> tuple[float, float, float] | None:
    """Return (u, v, radius_px), or None when too few pixels match.

    ``image`` must be a nonempty uint8 RGB array of shape (height, width, 3).
    ``color`` is an RGB triplet in 0..255. ``tolerance`` is the maximum circular
    hue distance in degrees (0..180). Saturation and brightness thresholds keep
    gray surfaces, white highlights, and very dark pixels out of the mask.

    The centroid and area-equivalent radius describe the matching pixels in
    the strongest compact connected region. Isolated highlights and long skin
    regions are discarded. A clipped or shaded ball can still have a biased
    center or a smaller radius.

    Invalid image data or parameters raise ValueError rather than reporting
    an absent ball. Returned coordinates and radius are plain Python floats.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] == 0
        or image.shape[1] == 0
        or image.dtype != np.uint8
    ):
        raise ValueError("image must be a nonempty uint8 RGB array with shape (H, W, 3)")

    target = np.asarray(color)
    if (
        target.shape != (3,)
        or not np.issubdtype(target.dtype, np.integer)
        or np.any(target < 0)
        or np.any(target > 255)
    ):
        raise ValueError("color must contain three RGB integers from 0 to 255")
    target_hsv = Image.new("RGB", (1, 1), tuple(int(channel) for channel in target)).convert("HSV")
    target_hue, target_saturation, _ = target_hsv.getpixel((0, 0))
    if target_saturation == 0:
        raise ValueError("color must have a hue; use a saturated target color")
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 180:
        raise ValueError("tolerance must be finite and between 0 and 180 degrees")
    if (
        isinstance(min_pixels, bool)
        or not isinstance(min_pixels, (int, np.integer))
        or min_pixels < 1
    ):
        raise ValueError("min_pixels must be a positive integer")
    for name, threshold in (("min_saturation", min_saturation), ("min_value", min_value)):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"{name} must be finite and between 0 and 1")

    hsv = np.asarray(Image.fromarray(image).convert("HSV"))
    # Convert before subtraction so uint8 arithmetic cannot wrap around.
    hue_distance = np.abs(hsv[:, :, 0].astype(np.int16) - target_hue)
    hue_distance = np.minimum(hue_distance, 255 - hue_distance)
    mask = (
        (hue_distance <= tolerance * (255.0 / 360.0))
        & (hsv[:, :, 1] >= min_saturation * 255.0)
        & (hsv[:, :, 2] >= min_value * 255.0)
    )

    if np.count_nonzero(mask) < min_pixels:
        return None
    return _ball_region(mask, min_pixels)


# Cameras found to have no source named "color". Held weakly: a camera that is
# rebuilt on reconfigure is a new object and is asked by name again, and a dead
# camera's entry can't be mistaken for a new one that reuses its id.
_UNNAMED_SOURCE: "weakref.WeakSet" = weakref.WeakSet()


def _is_unnamed(camera) -> bool:
    try:
        return camera in _UNNAMED_SOURCE
    except TypeError:  # not hashable or not weak-referenceable: just ask by name every time
        return False


def _remember_unnamed(camera) -> None:
    try:
        _UNNAMED_SOURCE.add(camera)
    except TypeError:
        pass


def _pick_color(images):
    """The colour picture among a camera's images: the one named "color", else
    the only image, else the first that is not a depth map. None if there is none."""
    named = next((image for image in images if image.name == "color"), None)
    if named is not None:
        return named
    pictures = [image for image in images if "depth" not in (image.name or "").lower()]
    return pictures[0] if pictures else None


async def read_rgb_image(camera: Camera, *, timeout: float = 5.0) -> NDArray[np.uint8]:
    """Read and decode the named color image from a Viam RGB-D camera.

    Selecting the source explicitly avoids accidentally decoding the depth
    image. Viam's Pillow helper handles JPEG, PNG, and its native RGBA format.
    A colour-only camera whose single image has another name is read too.
    Missing or undecodable color images raise ValueError; an expired camera
    read raises asyncio.TimeoutError. Camera metadata is not used as a clock.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and greater than zero")

    # Keep SDK imports out of the pure array detector's import path.
    from viam.media.utils.pil import viam_to_pil_image

    color_image = None
    if not _is_unnamed(camera):
        images, _ = await asyncio.wait_for(
            camera.get_images(filter_source_names=["color"]), timeout=timeout
        )
        color_image = next((image for image in images if image.name == "color"), None)
    if color_image is None:
        # A colour-only camera has one image and may not call it "color": asking
        # for that name returns nothing. Ask for everything and take the picture.
        images, _ = await asyncio.wait_for(camera.get_images(), timeout=timeout)
        color_image = _pick_color(images)
        if color_image is None:
            raise ValueError("camera returned no color image")
        if color_image.name != "color":
            # Skip the wasted first call next time. A camera that does have a
            # "color" source and only missed once keeps being asked for it by
            # name, so its depth map is not fetched on every read from then on.
            _remember_unnamed(camera)

    try:
        with viam_to_pil_image(color_image) as decoded:
            return np.array(decoded.convert("RGB"), dtype=np.uint8)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("camera color image could not be decoded as RGB") from exc
