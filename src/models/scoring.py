"""Decide whether a tracking run passed.

Pure functions: no Viam imports and no I/O, so they can be tested without a
simulator. `run_task` collects one sample per check and hands them to `score`.

A sample is `(sim_time_s, in_region, pixel_error)`:
    sim_time_s   simulator time of the check, in seconds
    in_region    True when the ball's true position projects inside the
                 central region of the wrist camera image
    pixel_error  distance from the image centre in pixels, or None when the
                 ball doesn't project into the image plane at all
"""

import math
from typing import Optional, Sequence, Tuple

Sample = Tuple[float, bool, Optional[float]]

REGION_FRACTION = 0.8  # central share of each image dimension that counts as "in frame"
MIN_FRACTION = 0.9     # share of samples that must be in the region
MAX_GAP_S = 0.5        # longest allowed stretch outside the region
WINDOW_S = 5.0         # scored duration, in simulator time
MIN_SAMPLES = 25       # 5 Hz over the window; fewer means the loop was too slow to judge


def project_to_pixel(
    point_in_camera_m: Sequence[float], fx: float, fy: float, cx: float, cy: float
) -> Optional[Tuple[float, float]]:
    """Pinhole projection of a point in the camera's optical frame.

    The frame is Viam's camera convention: X right, Y down, Z out of the lens,
    in metres. Returns (u, v) in pixels, or None when the point is at or
    behind the camera.
    """
    x, y, z = point_in_camera_m
    if z <= 0:
        return None
    return (fx * x / z + cx, fy * y / z + cy)


def in_region(u: float, v: float, width: int, height: int, region_fraction: float = REGION_FRACTION) -> bool:
    """True when pixel (u, v) is inside the centred rectangle covering
    `region_fraction` of each image dimension. The edge counts as inside."""
    margin_u = width * (1 - region_fraction) / 2
    margin_v = height * (1 - region_fraction) / 2
    return margin_u <= u <= width - margin_u and margin_v <= v <= height - margin_v


def pixel_error(u: float, v: float, width: int, height: int) -> float:
    """Distance of pixel (u, v) from the image centre, in pixels."""
    return math.hypot(u - width / 2, v - height / 2)


def longest_gap_s(samples: Sequence[Sample]) -> float:
    """Longest stretch of simulator time spent outside the region.

    A gap runs from the first out-of-region sample to the next in-region one.
    A gap still open at the end runs to the last sample.
    """
    longest = 0.0
    gap_start = None
    for t, inside, _ in samples:
        if not inside and gap_start is None:
            gap_start = t
        elif inside and gap_start is not None:
            longest = max(longest, t - gap_start)
            gap_start = None
    if gap_start is not None and samples:
        longest = max(longest, samples[-1][0] - gap_start)
    return longest


def failure(summary: str) -> dict:
    """A failed result with no measurements, for runs that never got to scoring."""
    return {
        "passed": False,
        "summary": summary,
        "metrics": {"in_frame_pct": 0.0, "longest_gap_s": 0.0, "mean_pixel_error": None, "samples": 0},
    }


def score(
    samples: Sequence[Sample],
    *,
    min_fraction: float = MIN_FRACTION,
    max_gap_s: float = MAX_GAP_S,
    window_s: float = WINDOW_S,
    min_samples: int = MIN_SAMPLES,
) -> dict:
    """Turn a run's samples into {"passed", "summary", "metrics"}.

    Passes when at least `min_fraction` of samples are in the region and the
    ball is never outside it for more than `max_gap_s` in a row.
    """
    samples = sorted(samples, key=lambda s: s[0])
    count = len(samples)
    if count == 0:
        return failure(f"not enough samples: 0 in {window_s:.1f} s")

    inside = sum(1 for _, ok, _ in samples if ok)
    fraction = inside / count
    gap = longest_gap_s(samples)
    errors = [e for _, _, e in samples if e is not None]
    metrics = {
        "in_frame_pct": round(100 * fraction, 1),
        "longest_gap_s": round(gap, 2),
        "mean_pixel_error": round(sum(errors) / len(errors), 1) if errors else None,
        "samples": count,
    }
    pct = f"{100 * fraction:.0f}%"

    if count < min_samples:
        passed = False
        summary = f"not enough samples: {count} in {window_s:.1f} s (need {min_samples})"
    elif inside < min_fraction * count - 1e-9:
        passed = False
        summary = f"lost the ball: {pct} in frame (need {100 * min_fraction:.0f}%)"
    elif gap > max_gap_s + 1e-9:
        passed = False
        summary = f"lost the ball for {gap:.1f} s in a row (limit {max_gap_s:.1f} s)"
    else:
        passed = True
        summary = f"tracked ball for {window_s:.1f} s: {pct} in frame, longest gap {gap:.1f} s"

    return {"passed": passed, "summary": summary, "metrics": metrics}
