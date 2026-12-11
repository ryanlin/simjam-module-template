import json

from models.director import LOSE_AFTER_S, Director


def ball(radius=19.0):
    return (320.0, 240.0, radius)


def test_lose_after_default_is_two_seconds():
    assert LOSE_AFTER_S == 2.0


def test_no_active_camera_until_one_sees_the_ball():
    d = Director(["a", "b"])
    assert d.active is None
    assert d.update(0.0, {"a": None, "b": None}) is None
    assert d.update(0.1, {}) is None
    assert d.active is None
    assert d.summary()["active_camera"] is None


def test_starts_on_first_camera_in_configured_order_not_largest_radius():
    d = Director(["a", "b", "c"])
    assert d.update(0.0, {"a": None, "b": ball(5), "c": ball(50)}) == "b"
    assert d.active == "b"
    assert d.summary()["switches"] == 0


def test_starts_on_preferred_before_last_resort():
    d = Director(["a", "b"], last_resort=["sky"])
    assert d.update(0.0, {"sky": ball(50), "b": ball(5)}) == "b"


def test_starts_on_last_resort_when_only_it_sees():
    d = Director(["a", "b"], last_resort=["sky"])
    assert d.update(0.0, {"sky": ball()}) == "sky"


def test_no_switch_while_active_sees_the_ball():
    d = Director(["a", "b"])
    for i in range(100):
        assert d.update(i * 0.1, {"a": ball(5), "b": ball(50)}) == "a"
    assert d.summary()["switches"] == 0


def test_no_switch_at_1_9_s_lost():
    d = Director(["a", "b"])
    d.update(10.0, {"a": ball(), "b": ball()})
    assert d.update(11.9, {"a": None, "b": ball()}) == "a"


def test_no_switch_at_exactly_2_s_lost():
    d = Director(["a", "b"])
    d.update(10.0, {"a": ball(), "b": ball()})
    assert d.update(12.0, {"a": None, "b": ball()}) == "a"


def test_switch_just_after_2_s_lost():
    d = Director(["a", "b"])
    d.update(10.0, {"a": ball(), "b": ball()})
    assert d.update(12.0, {"a": None, "b": ball()}) == "a"
    assert d.update(12.01, {"a": None, "b": ball()}) == "b"
    assert d.active == "b"
    assert d.summary()["switches"] == 1


def test_seeing_the_ball_again_restarts_the_clock():
    d = Director(["a", "b"])
    d.update(0.0, {"a": ball(), "b": ball()})
    assert d.update(1.5, {"b": ball()}) == "a"
    assert d.update(1.6, {"a": ball(), "b": ball()}) == "a"
    assert d.update(3.5, {"b": ball()}) == "a"  # 1.9 s since 1.6
    assert d.update(3.7, {"b": ball()}) == "b"


def test_no_switch_when_no_other_camera_sees_it_then_switch_when_one_does():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {"a": ball()})
    for t in (1.0, 2.5, 5.0, 9.0):
        assert d.update(t, {"a": None, "b": None, "sky": None}) == "a"
    assert d.summary()["switches"] == 0
    assert d.update(9.1, {"b": ball()}) == "b"
    assert d.summary()["switch_times_s"] == [9.1]


def test_larger_radius_wins_between_two_candidates():
    d = Director(["a", "b", "c"])
    d.update(0.0, {"a": ball()})
    assert d.update(2.5, {"b": ball(10), "c": ball(25)}) == "c"


def test_radius_tie_goes_to_earlier_in_configured_order():
    d = Director(["a", "b", "c"])
    d.update(0.0, {"a": ball()})
    assert d.update(2.5, {"c": ball(20), "b": ball(20)}) == "b"


def test_last_resort_only_used_when_no_preferred_camera_sees_it():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {"a": ball()})
    # sky has the bigger ball, but a preferred camera sees it
    assert d.update(2.5, {"b": ball(5), "sky": ball(80)}) == "b"

    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {"a": ball()})
    assert d.update(2.5, {"sky": ball(8)}) == "sky"


def test_no_immediate_hop_back_from_last_resort():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {"a": ball()})
    assert d.update(2.5, {"sky": ball()}) == "sky"
    # a preferred camera sees it again, but sky still does: stay
    assert d.update(2.6, {"a": ball(), "sky": ball()}) == "sky"
    # sky loses it: stay for 2 s, then go to the preferred camera
    assert d.update(4.6, {"a": ball()}) == "sky"
    assert d.update(4.7, {"a": ball()}) == "a"
    assert d.summary()["switch_times_s"] == [2.5, 4.7]


def test_uneven_loop_timing():
    d = Director(["a", "b"])
    d.update(0.0, {"a": ball(), "b": ball()})
    for t in (0.03, 0.5, 0.51, 1.7, 1.99):
        assert d.update(t, {"b": ball()}) == "a"
    # one long step from under the limit to well past it
    assert d.update(4.2, {"b": ball()}) == "b"
    assert d.summary()["switch_times_s"] == [4.2]
    assert d.summary()["time_on_camera_s"] == {"a": 4.2, "b": 0.0}


def test_non_increasing_timestamps_are_zero_length():
    d = Director(["a", "b"])
    d.update(5.0, {"a": ball()})
    assert d.update(5.0, {"a": ball()}) == "a"
    assert d.update(3.0, {"b": ball()}) == "a"  # earlier time: no time passes, no error
    assert d.update(6.0, {"a": ball()}) == "a"
    s = d.summary()
    assert s["time_on_camera_s"] == {"a": 1.0, "b": 0.0}
    assert s["switches"] == 0


def test_missing_camera_key_is_not_seeing():
    d = Director(["a", "b"])
    d.update(0.0, {"a": ball(), "b": ball()})
    # "a" errored and was left out of the mapping
    assert d.update(1.0, {"b": ball()}) == "a"
    assert d.update(2.1, {"b": ball()}) == "b"


def test_unknown_camera_names_are_ignored():
    d = Director(["a", "b"])
    assert d.update(0.0, {"mystery": ball(99)}) is None
    d.update(1.0, {"a": ball()})
    assert d.update(4.0, {"mystery": ball(99)}) == "a"
    assert d.update(7.0, {"mystery": ball(99)}) == "a"
    s = d.summary()
    assert "mystery" not in s["time_on_camera_s"]
    assert s["switches"] == 0
    assert s["longest_unseen_s"] == 3.0  # 4.0 to 7.0: "mystery" does not count as a camera seeing it


def test_switching_off_never_switches():
    d = Director(["a", "b"], last_resort=["sky"], switching=False)
    assert d.update(0.0, {"a": ball()}) == "a"
    for i in range(1, 100):
        assert d.update(i * 0.5, {"b": ball(40), "sky": ball(40)}) == "a"
    s = d.summary()
    assert s["switches"] == 0
    assert s["switch_times_s"] == []
    assert s["active_camera"] == "a"
    assert s["time_on_camera_s"] == {"a": 49.5, "b": 0.0, "sky": 0.0}


def test_lose_after_s_is_a_parameter():
    d = Director(["a", "b"], lose_after_s=0.5)
    d.update(0.0, {"a": ball()})
    assert d.update(0.5, {"b": ball()}) == "a"
    assert d.update(0.6, {"b": ball()}) == "b"


def test_summary_bookkeeping():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {})                      # nobody sees it yet
    d.update(1.0, {"a": ball()})           # a becomes active; unseen 0.0 to 1.0
    d.update(2.0, {"a": ball()})
    d.update(3.0, {})                      # unseen from 3.0
    d.update(4.5, {"b": ball()})           # seen again: 1.5 s unseen; a lost 2.5 s, switch to b
    d.update(6.0, {"b": ball()})
    d.update(7.0, {})                      # unseen from 7.0
    d.update(9.5, {"sky": ball()})         # 2.5 s unseen; b lost 3.5 s, switch to sky
    d.update(10.0, {"sky": ball()})
    assert d.summary() == {
        "active_camera": "sky",
        "switches": 2,
        "switch_times_s": [4.5, 9.5],
        "time_on_camera_s": {"a": 3.5, "b": 5.0, "sky": 0.5},
        "longest_unseen_s": 2.5,
    }


def test_longest_unseen_open_at_the_end_runs_to_last_update():
    d = Director(["a"])
    d.update(0.0, {"a": ball()})
    d.update(1.0, {})
    d.update(4.25, {})
    assert d.summary()["longest_unseen_s"] == 3.25


def test_longest_unseen_is_zero_when_some_camera_always_sees():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.0, {"a": ball()})
    d.update(1.0, {"sky": ball()})
    d.update(2.0, {"b": ball()})
    assert d.summary()["longest_unseen_s"] == 0.0


def test_summary_before_any_update():
    assert Director(["a"], last_resort=["sky"]).summary() == {
        "active_camera": None,
        "switches": 0,
        "switch_times_s": [],
        "time_on_camera_s": {"a": 0.0, "sky": 0.0},
        "longest_unseen_s": 0.0,
    }


def test_summary_is_plain_json_with_rounded_floats():
    d = Director(["a", "b"], last_resort=["sky"])
    d.update(0.1234567, {"a": ball()})
    d.update(1.0, {})
    d.update(2.3456789, {"b": ball(), "sky": ball()})
    d.update(3.3333333, {"b": ball()})
    s = d.summary()
    assert json.loads(json.dumps(s)) == s
    assert s["switch_times_s"] == [2.35]
    assert s["time_on_camera_s"] == {"a": 2.22, "b": 0.99, "sky": 0.0}
    assert s["longest_unseen_s"] == 1.35
    assert type(s["switches"]) is int
    for value in s["switch_times_s"] + list(s["time_on_camera_s"].values()) + [s["longest_unseen_s"]]:
        assert type(value) is float
        assert round(value, 2) == value
