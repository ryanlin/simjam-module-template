import math

import pytest

from models import track
from models.track import HOME_JOINTS_DEG, PAN_JOINT, TILT_JOINT, Tracker, pixel_to_angles

FX = FY = 457.0
CX, CY = 320.0, 240.0
HOME = list(HOME_JOINTS_DEG)


def tracker():
    return Tracker(FX, FY, CX, CY)


def pixel_for(angle_left_deg, v=CY):
    """The pixel a ball this many degrees left of the image centre lands on."""
    return (CX - FX * math.tan(math.radians(angle_left_deg)), v)


# --- pixel_to_angles --------------------------------------------------------

def test_centre_pixel_has_no_error():
    assert pixel_to_angles(CX, CY, FX, FY, CX, CY) == (0, 0)


def test_left_and_down_are_positive():
    left, down = pixel_to_angles(CX - FX, CY + FY, FX, FY, CX, CY)
    assert left == pytest.approx(45)
    assert down == pytest.approx(45)


# --- Tracker ----------------------------------------------------------------

def test_ball_left_of_centre_increases_pan_and_ball_right_decreases_it():
    assert tracker().step(pixel_for(10), HOME, 0.0)[PAN_JOINT] > HOME[PAN_JOINT]
    assert tracker().step(pixel_for(-10), HOME, 0.0)[PAN_JOINT] < HOME[PAN_JOINT]


def test_first_sighting_aims_straight_at_a_nearby_ball():
    target = tracker().step(pixel_for(5), HOME, 0.0)
    assert target[PAN_JOINT] == pytest.approx(HOME[PAN_JOINT] + 5)


def test_pan_target_moves_no_faster_than_the_slew_limit():
    t = tracker()
    first = t.step(pixel_for(30), HOME, 0.0)[PAN_JOINT]
    second = t.step(pixel_for(30), HOME, 0.1)[PAN_JOINT]
    assert first < HOME[PAN_JOINT] + 30          # didn't jump the whole way
    assert 0 < second - first <= track.SLEW_DEG_S * 0.1 + 1e-9


def test_ball_below_centre_tilts_down_gently():
    target = tracker().step((CX, CY + 100), HOME, 0.0)
    down = math.degrees(math.atan2(100, FY))
    assert target[TILT_JOINT] == pytest.approx(HOME[TILT_JOINT] + track.TILT_GAIN * down)


def test_only_pan_and_tilt_joints_ever_move():
    target = tracker().step((100, 400), HOME, 0.0)
    for i, (t, h) in enumerate(zip(target, HOME)):
        if i not in (PAN_JOINT, TILT_JOINT):
            assert t == h


def test_learns_the_balls_rate_and_aims_ahead_of_it():
    t = tracker()
    # arm held at home; ball drifts left at 20 deg/s, seen every 0.1 s
    for i in range(30):
        target = t.step(pixel_for(-20 + 20 * 0.1 * i), HOME, 0.1 * i)
    assert t.rate_deg_s == pytest.approx(20, abs=2)
    ball_angle = HOME[PAN_JOINT] - 20 + 20 * 2.9
    assert target[PAN_JOINT] == pytest.approx(ball_angle + 20 * track.LEAD_S, abs=1.5)


def test_follows_a_ball_that_reverses_direction():
    t = tracker()
    time, angle = 0.0, -15.0
    for _ in range(20):
        t.step(pixel_for(angle), HOME, time)
        time, angle = time + 0.1, angle + 2.0
    assert t.rate_deg_s > 10
    for _ in range(20):
        t.step(pixel_for(angle), HOME, time)
        time, angle = time + 0.1, angle - 2.0
    assert t.rate_deg_s < -10


def test_coasts_briefly_when_the_ball_is_lost():
    t = tracker()
    for i in range(20):
        t.step(pixel_for(2.0 * i * 0.1 * 10 - 20), HOME, 0.1 * i)
    last_seen = t.step(pixel_for(18), HOME, 2.0)[PAN_JOINT]
    coasting = t.step(None, HOME, 2.2)[PAN_JOINT]
    assert coasting > last_seen  # still heading the way the ball was going


def test_heads_home_after_losing_the_ball_for_a_while():
    t = tracker()
    t.step(pixel_for(10), HOME, 0.0)
    away = list(HOME)
    away[PAN_JOINT] += 40
    away[TILT_JOINT] += 10
    target = t.step(None, away, 5.0)
    assert HOME[PAN_JOINT] <= target[PAN_JOINT] < away[PAN_JOINT]
    assert HOME[TILT_JOINT] <= target[TILT_JOINT] < away[TILT_JOINT]


def test_never_seen_stays_at_home():
    assert tracker().step(None, HOME, 0.0) == HOME


def test_targets_stay_inside_the_safe_range():
    t = tracker()
    far = list(HOME)
    far[PAN_JOINT] += 58
    target = t.step(pixel_for(30, v=479), far, 0.0)
    assert target[PAN_JOINT] <= HOME[PAN_JOINT] + track.PAN_RANGE_DEG
    for _ in range(200):
        target = t.step((CX, 479), target, 0.0)
    assert target[TILT_JOINT] <= HOME[TILT_JOINT] + track.TILT_RANGE_DEG


def test_reset_forgets_the_ball():
    t = tracker()
    for i in range(10):
        t.step(pixel_for(i), HOME, 0.1 * i)
    t.reset()
    assert t.rate_deg_s == 0
    assert t.step(None, HOME, 2.0) == HOME


def test_one_bad_sighting_cannot_set_a_wild_rate():
    t = tracker()
    t.step(pixel_for(0), HOME, 0.0)
    t.step(pixel_for(11), HOME, 0.01)
    assert abs(t.rate_deg_s) <= track.MAX_RATE_DEG_S


# --- per-arm settings (issue #26) --------------------------------------------

def test_pan_sign_flips_which_way_the_pan_joint_turns():
    flipped = Tracker(FX, FY, CX, CY, pan_sign=-1)
    assert flipped.step(pixel_for(5), HOME, 0.0)[PAN_JOINT] == pytest.approx(HOME[PAN_JOINT] - 5)
    flipped = Tracker(FX, FY, CX, CY, pan_sign=-1)
    assert flipped.step(pixel_for(-5), HOME, 0.0)[PAN_JOINT] == pytest.approx(HOME[PAN_JOINT] + 5)


def test_tilt_sign_flips_which_way_the_tilt_joint_turns():
    target = Tracker(FX, FY, CX, CY, tilt_sign=-1).step((CX, CY + 100), HOME, 0.0)
    down = math.degrees(math.atan2(100, FY))
    assert target[TILT_JOINT] == pytest.approx(HOME[TILT_JOINT] - track.TILT_GAIN * down)


def test_ranges_can_be_set_per_tracker_around_its_own_home():
    home = [20.0, -90.0, 90.0, -143.0, -90.0, 0.0]
    t = Tracker(FX, FY, CX, CY, home_deg=home, pan_range_deg=10, tilt_range_deg=3)
    joints = list(home)
    for i in range(100):
        joints = t.step(pixel_for(30, v=479), joints, 0.1 * i)
        assert abs(joints[PAN_JOINT] - home[PAN_JOINT]) <= 10 + 1e-9
        assert abs(joints[TILT_JOINT] - home[TILT_JOINT]) <= 3 + 1e-9
    assert joints[PAN_JOINT] == pytest.approx(home[PAN_JOINT] + 10)
    assert joints[TILT_JOINT] == pytest.approx(home[TILT_JOINT] + 3)


def test_defaults_are_the_module_ranges_and_positive_signs():
    t = tracker()
    assert (t.pan_range_deg, t.tilt_range_deg) == (track.PAN_RANGE_DEG, track.TILT_RANGE_DEG)
    assert (t.pan_sign, t.tilt_sign) == (1.0, 1.0)
