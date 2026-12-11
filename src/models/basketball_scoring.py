"""Camera-framing evaluation, independent of Viam and the simulator.

Sample times are seconds relative to the start of the scoring window. The
caller supplies measurements at both 0 and ``window_s``; floating-point error
up to 1e-6 s is tolerated at those boundaries. In-frame percentage is the
fraction of samples, matching the task spec. For longest gaps, a sample's
visibility holds until the next sample (left-endpoint / zero-order hold).
Consequently a final out-of-frame sample has no duration unless there was an
earlier out-of-frame sample. This is a measurement convention, not a claim
about visibility between camera captures.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Sample = tuple[float, bool, float | None]
_TIME_EPSILON = 1e-6


def _finite(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def project_to_pixel(
    point_in_camera_m: Sequence[float], fx: float, fy: float, cx: float, cy: float
) -> tuple[float, float] | None:
    """Project optical-frame coordinates: X right, Y down, Z forward.

    Points at or behind the camera return None. Invalid/nonfinite coordinates
    or nonpositive focal lengths raise ValueError.
    """
    if len(point_in_camera_m) != 3:
        raise ValueError("point_in_camera_m must contain three coordinates")
    x, y, z = (_finite(v, "point coordinate") for v in point_in_camera_m)
    fx, fy = _finite(fx, "fx"), _finite(fy, "fy")
    cx, cy = _finite(cx, "cx"), _finite(cy, "cy")
    if fx <= 0 or fy <= 0:
        raise ValueError("fx and fy must be positive")
    if z <= 0:
        return None
    u, v = fx * x / z + cx, fy * y / z + cy
    if not math.isfinite(u) or not math.isfinite(v):
        raise ValueError("projected pixel must be finite")
    return u, v


def in_region(
    u: float, v: float, width: int, height: int, region_fraction: float = 0.8
) -> bool:
    """Whether a pixel is inside the centred region, including its edges.

    Image coordinates use continuous bounds [0, width] and [0, height]. A
    fraction of 0.8 in a 640x480 image therefore includes (64, 48)–(576, 432).
    """
    u, v = _finite(u, "u"), _finite(v, "v")
    width, height = _finite(width, "width"), _finite(height, "height")
    fraction = _finite(region_fraction, "region_fraction")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not 0 < fraction <= 1:
        raise ValueError("region_fraction must be greater than 0 and at most 1")
    left, top = width * (1 - fraction) / 2, height * (1 - fraction) / 2
    # Derive the opposite edge from the same inset to avoid asymmetric rounding.
    return left <= u <= width - left and top <= v <= height - top


def failure(summary: str) -> dict:
    """A failed run without observations, suitable for a DoCommand response."""
    return {
        "passed": False,
        "summary": str(summary),
        "metrics": {
            "in_frame_pct": 0.0,
            "longest_gap_s": 0.0,
            "mean_pixel_error": None,
            "samples": 0,
            "observed_s": 0.0,
        },
    }


def score(
    samples: Iterable[Sample],
    *,
    min_fraction: float = 0.9,
    max_gap_s: float = 0.5,
    window_s: float = 5.0,
    min_samples: int = 10,
) -> dict:
    """Evaluate framing observations; all thresholds are configurable.

    The sample sequence must have strictly increasing finite times in the
    interval [0, window_s], real booleans, and nonnegative finite pixel errors
    or None. Malformed input raises ValueError; missing samples or insufficient
    coverage returns a failed result. ``observed_s`` reports last minus first
    sample time. Boundary samples are required even if ``min_samples`` is met.
    """
    min_fraction = _finite(min_fraction, "min_fraction")
    max_gap_s = _finite(max_gap_s, "max_gap_s")
    window_s = _finite(window_s, "window_s")
    if not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be between 0 and 1")
    if max_gap_s < 0 or window_s <= 0:
        raise ValueError("max_gap_s must be nonnegative and window_s positive")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
        raise ValueError("min_samples must be an integer of at least 2")

    checked: list[Sample] = []
    for index, sample in enumerate(samples):
        try:
            t, visible, error = sample
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample {index} must contain time, visibility and error") from exc
        t = _finite(t, f"sample {index} time")
        if not -_TIME_EPSILON <= t <= window_s + _TIME_EPSILON:
            raise ValueError(f"sample {index} time is outside the scoring window")
        t = max(0.0, min(window_s, t))
        if checked and t <= checked[-1][0]:
            raise ValueError("sample times must be strictly increasing")
        if not isinstance(visible, bool):
            raise ValueError(f"sample {index} visibility must be a bool")
        if error is not None:
            error = _finite(error, f"sample {index} pixel error")
            if error < 0:
                raise ValueError("pixel errors must be nonnegative")
        checked.append((t, visible, error))

    if not checked:
        return failure("not enough samples: 0")

    count = len(checked)
    fraction = sum(visible for _, visible, _ in checked) / count
    errors = [error for _, _, error in checked if error is not None]
    observed_s = checked[-1][0] - checked[0][0]
    longest_gap = 0.0
    gap_start: float | None = None
    for t, visible, _ in checked:
        if not visible and gap_start is None:
            gap_start = t
        elif visible and gap_start is not None:
            longest_gap = max(longest_gap, t - gap_start)
            gap_start = None
    if gap_start is not None:
        longest_gap = max(longest_gap, checked[-1][0] - gap_start)

    metrics = {
        "in_frame_pct": float(fraction * 100),
        "longest_gap_s": float(longest_gap),
        "mean_pixel_error": float(sum(errors) / len(errors)) if errors else None,
        "samples": count,
        "observed_s": float(observed_s),
    }
    if count < min_samples:
        summary = f"not enough samples: {count} (need {min_samples})"
    elif checked[0][0] > _TIME_EPSILON or checked[-1][0] < window_s - _TIME_EPSILON:
        summary = f"incomplete scoring window: {observed_s:.3f} s observed (need {window_s:.3f} s)"
    elif fraction < min_fraction:
        summary = f"lost the ball: {fraction:.1%} in frame (need {min_fraction:.1%})"
    elif longest_gap > max_gap_s + _TIME_EPSILON:
        summary = f"lost the ball for {longest_gap:.3f} s in a row (limit {max_gap_s:.3f} s)"
    else:
        return {
            "passed": True,
            "summary": f"tracked ball for {window_s:.1f} s: {fraction:.1%} in frame, longest gap {longest_gap:.3f} s",
            "metrics": metrics,
        }
    return {"passed": False, "summary": summary, "metrics": metrics}
