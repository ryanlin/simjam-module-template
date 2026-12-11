"""Find the ball in RGB wrist-camera frames.

``find_ball`` works on an RGB uint8 array without a camera or simulator. Its
coordinates are pixels from the top-left: u increases right, v increases down.
``read_rgb_image`` reads the color source of a Viam RGB-D camera such as
``wrist-cam``. Neither function moves the arm or changes machine configuration.
"""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image

if TYPE_CHECKING:
    from viam.components.camera import Camera


# Start with orange and allow yellow-orange highlights from Isaac's lighting.
# Tune these against rendered images rather than the USD material color alone.
DEFAULT_BALL_COLOR = (255, 165, 0)
DEFAULT_TOLERANCE = 25.0  # Hue distance in degrees, including wraparound at red.
DEFAULT_MIN_PIXELS = 25
DEFAULT_MIN_SATURATION = 0.4  # HSV saturation/value both range from 0 to 1.
DEFAULT_MIN_VALUE = 0.15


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

    The centroid and area-equivalent radius describe the matching pixels that
    are visible. A clipped or shaded ball can therefore have a biased center
    or a smaller radius. All matching pixels are treated as one target; choose
    a ball color that is distinct from the rest of the scene.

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

    rows, columns = np.nonzero(mask)
    count = len(columns)
    if count < min_pixels:
        return None
    return float(columns.mean()), float(rows.mean()), math.sqrt(count / math.pi)


_COLOUR_ONLY: set = set()  # ids of cameras found to have no source named "color"


async def read_rgb_image(camera: Camera, *, timeout: float = 5.0) -> NDArray[np.uint8]:
    """Read and decode the colour image from a Viam camera, RGB-D or colour only.

    Selecting the source explicitly avoids accidentally decoding the depth
    image. Viam's Pillow helper handles JPEG, PNG, and its native RGBA format.
    Missing or undecodable color images raise ValueError; an expired camera
    read raises asyncio.TimeoutError. Camera metadata is not used as a clock.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and greater than zero")

    # Keep SDK imports out of the pure array detector's import path.
    from viam.media.utils.pil import viam_to_pil_image

    color_image = None
    key = id(camera)
    if key not in _COLOUR_ONLY:
        images, _ = await asyncio.wait_for(
            camera.get_images(filter_source_names=["color"]), timeout=timeout
        )
        color_image = next((image for image in images if image.name == "color"), None)
    if color_image is None:
        # A colour-only camera (no depth) names its one image after itself, not "color".
        # Remember that, so later reads of it take a single call.
        images, _ = await asyncio.wait_for(camera.get_images(), timeout=timeout)
        color_image = next(
            (image for image in images if image.name != "depth" and "dep" not in str(image.mime_type).lower()), None
        )
        if color_image is None:
            raise ValueError("camera returned no color image")
        _COLOUR_ONLY.add(key)

    try:
        with viam_to_pil_image(color_image) as decoded:
            return np.array(decoded.convert("RGB"), dtype=np.uint8)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("camera color image could not be decoded as RGB") from exc
