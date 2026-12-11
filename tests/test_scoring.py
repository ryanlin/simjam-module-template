import json

import pytest

from models import scoring
from models.scoring import failure, in_region, longest_gap_s, pixel_error, project_to_pixel, score


def run(flags, dt=0.1, error=10.0):
    """Samples at a steady rate from a list of in-region flags."""
    return [(round(i * dt, 3), bool(f), error) for i, f in enumerate(flags)]


# --- project_to_pixel -------------------------------------------------------

def test_point_on_the_optical_axis_lands_on_the_principal_point():
    assert project_to_pixel((0, 0, 2.0), 600, 600, 320, 240) == (320, 240)


def test_right_and_down_in_camera_are_right_and_down_in_the_image():
    u, v = project_to_pixel((0.5, 0.25, 1.0), 600, 600, 320, 240)
    assert (u, v) == (620, 390)


def test_farther_points_move_toward_the_centre():
    near = project_to_pixel((0.5, 0, 1.0), 600, 600, 320, 240)
    far = project_to_pixel((0.5, 0, 2.0), 600, 600, 320, 240)
    assert far[0] < near[0]


@pytest.mark.parametrize("z", [0.0, -1.0])
def test_point_at_or_behind_the_camera_has_no_pixel(z):
    assert project_to_pixel((0.1, 0.1, z), 600, 600, 320, 240) is None


# --- in_region and pixel_error ----------------------------------------------

def test_centre_is_in_region_and_corner_is_not():
    assert in_region(320, 240, 640, 480)
    assert not in_region(5, 5, 640, 480)


def test_region_edge_counts_as_inside():
    # 80% of 640x480 leaves margins of 64 and 48 pixels
    assert in_region(64, 48, 640, 480)
    assert in_region(576, 432, 640, 480)
    assert not in_region(63.9, 240, 640, 480)
    assert not in_region(320, 432.1, 640, 480)


def test_pixel_outside_the_image_is_not_in_region():
    assert not in_region(-10, 240, 640, 480)
    assert not in_region(320, 500, 640, 480)


def test_region_fraction_is_adjustable():
    assert not in_region(40, 240, 640, 480, region_fraction=0.8)
    assert in_region(40, 240, 640, 480, region_fraction=1.0)


def test_pixel_error_is_distance_from_the_centre():
    assert pixel_error(320, 240, 640, 480) == 0
    assert pixel_error(323, 244, 640, 480) == 5


# --- longest_gap_s ----------------------------------------------------------

def test_no_gap_when_always_inside():
    assert longest_gap_s(run([1] * 10)) == 0


def test_gap_is_measured_in_simulator_time_not_sample_count():
    # two out-of-region samples, but 0.9 s of simulator time apart
    samples = [(0.0, True, 1.0), (0.1, False, 1.0), (1.0, False, 1.0), (1.1, True, 1.0)]
    assert longest_gap_s(samples) == pytest.approx(1.0)


def test_gap_open_at_the_end_runs_to_the_last_sample():
    samples = [(0.0, True, 1.0), (0.1, False, 1.0), (0.4, False, 1.0)]
    assert longest_gap_s(samples) == pytest.approx(0.3)


def test_longest_of_several_gaps_wins():
    flags = [1, 0, 1, 1, 0, 0, 0, 1, 0, 1]
    assert longest_gap_s(run(flags)) == pytest.approx(0.3)


# --- score ------------------------------------------------------------------

def test_all_in_frame_passes():
    result = score(run([1] * 50))
    assert result["passed"] is True
    assert result["summary"] == "tracked ball for 5.0 s: 100% in frame, longest gap 0.0 s"
    assert result["metrics"] == {
        "in_frame_pct": 100.0, "longest_gap_s": 0.0, "mean_pixel_error": 10.0, "samples": 50,
    }


def test_exactly_ninety_percent_passes():
    # 5 misses out of 50, spread out so no gap is long
    flags = [0 if i % 10 == 5 else 1 for i in range(50)]
    result = score(run(flags))
    assert result["metrics"]["in_frame_pct"] == 90.0
    assert result["passed"] is True


def test_just_under_ninety_percent_fails_with_the_percentage():
    flags = [0 if i % 10 == 5 else 1 for i in range(50)]
    flags[0] = 0  # 6 misses: 88%
    result = score(run(flags))
    assert result["passed"] is False
    assert result["summary"] == "lost the ball: 88% in frame (need 90%)"


def test_one_long_gap_fails_even_with_a_high_percentage():
    # 100 samples at 20 Hz, 12 in a row outside: 88% would fail on percentage,
    # so use 200 samples to keep it at 94%
    flags = [1] * 200
    for i in range(50, 62):
        flags[i] = 0
    result = score(run(flags, dt=0.05))
    assert result["metrics"]["in_frame_pct"] == 94.0
    assert result["passed"] is False
    assert result["summary"] == "lost the ball for 0.6 s in a row (limit 0.5 s)"


def test_gap_exactly_at_the_limit_passes():
    flags = [1] * 100
    for i in range(20, 25):  # out at 2.0 .. 2.4, back in at 2.5: a 0.5 s gap
        flags[i] = 0
    result = score(run(flags))
    assert result["metrics"]["longest_gap_s"] == 0.5
    assert result["passed"] is True


def test_empty_samples_fail():
    result = score([])
    assert result["passed"] is False
    assert result["summary"] == "not enough samples: 0 in 5.0 s"
    assert result["metrics"]["samples"] == 0


def test_too_few_samples_fail_even_if_all_in_frame():
    result = score(run([1] * 12, dt=0.4))
    assert result["passed"] is False
    assert result["summary"] == "not enough samples: 12 in 5.0 s (need 25)"


def test_uneven_spacing_uses_time_for_the_gap():
    samples = run([1] * 30)
    # a slow stretch: one miss, then nothing for 0.8 s, then another miss
    samples += [(3.0, False, 200.0), (3.8, False, 200.0), (3.9, True, 5.0)]
    samples += [(4.0 + i * 0.1, True, 5.0) for i in range(10)]
    result = score(samples)
    assert result["metrics"]["in_frame_pct"] > 90
    assert result["passed"] is False
    assert "0.9 s in a row" in result["summary"]


def test_samples_are_sorted_by_time_before_scoring():
    samples = run([1] * 30)
    assert score(list(reversed(samples))) == score(samples)


def test_mean_pixel_error_ignores_missing_values():
    samples = [(i * 0.1, True, 20.0) for i in range(30)] + [(3.0 + i * 0.1, False, None) for i in range(2)]
    assert score(samples)["metrics"]["mean_pixel_error"] == 20.0


def test_mean_pixel_error_is_none_when_never_measured():
    samples = [(i * 0.1, False, None) for i in range(30)]
    assert score(samples)["metrics"]["mean_pixel_error"] is None


def test_thresholds_are_parameters():
    flags = [0 if i % 5 == 0 else 1 for i in range(50)]  # 80%
    assert score(run(flags))["passed"] is False
    assert score(run(flags), min_fraction=0.75)["passed"] is True
    assert score(run([1] * 10), min_samples=5, window_s=1.0)["passed"] is True


def test_defaults_match_the_spec():
    assert (scoring.REGION_FRACTION, scoring.MIN_FRACTION, scoring.MAX_GAP_S, scoring.WINDOW_S) == (0.8, 0.9, 0.5, 5.0)


# --- result shape -----------------------------------------------------------

def test_failure_has_the_same_shape_as_a_scored_result():
    failed = failure("never found the ball within 2.0 s")
    scored = score(run([1] * 50))
    assert failed["passed"] is False
    assert failed["summary"] == "never found the ball within 2.0 s"
    assert failed.keys() == scored.keys()
    assert failed["metrics"].keys() == scored["metrics"].keys()


@pytest.mark.parametrize("result", [score(run([1] * 50)), score([]), failure("x"), score(run([0] * 50, error=None))])
def test_results_are_plain_json_values(result):
    # DoCommand converts the result to a protobuf Struct: only bool, number, string, None
    assert json.loads(json.dumps(result)) == result
    for value in result["metrics"].values():
        assert value is None or type(value) in (int, float)
