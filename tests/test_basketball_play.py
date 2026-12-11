"""Tests run with ``python3 -m unittest discover -s tests``."""

from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.basketball_play import (
    BALL_RADIUS_M,
    OFFENSE, DEFENSE, SHOT_START_S, SHOT_END_S, LAND_S, HOOP, GATHER_S, TAKEOFF_S, PLAYER_LAND_S,
    DURATION_S,
    HAND_HEIGHT_M,
    HAND_OFFSET_Y_M,
    PASS_END_S,
    PASS_START_S,
    Pose,
    frame_at,
)


class BasketballPlayTests(unittest.TestCase):
    def assert_position_close(self, actual, expected, places=7):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=places)

    def test_deterministic_and_all_props_present(self):
        for t in (0, 0.3, 2.3, 3.5, 5.9, DURATION_S):
            frame = frame_at(t)
            self.assertEqual(frame, frame_at(t))
            self.assertEqual(set(frame.poses), set(OFFENSE + DEFENSE) | {"basketball"})
            self.assertEqual(frame.poses["basketball"].orientation_wxyz, (1, 0, 0, 0))

    def test_times_outside_play_clamp_to_endpoints(self):
        self.assertEqual(frame_at(-30), frame_at(0))
        self.assertEqual(frame_at(30), frame_at(DURATION_S))

    def test_nonfinite_time_is_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                frame_at(value)

    def test_reset_returns_fresh_initial_poses(self):
        initial = frame_at(0)
        frame_at(4.3)
        self.assertEqual(frame_at(0), initial)
        # Mutating one frame must not corrupt a later reset.
        initial.poses["basketball"] = Pose((99, 99, 99))
        self.assertNotEqual(frame_at(0), initial)

    def test_ball_never_passes_through_floor(self):
        for i in range(601):
            t = DURATION_S * i / 600
            ball = frame_at(t).poses["basketball"].position
            self.assertGreaterEqual(ball[2], BALL_RADIUS_M - 1e-12)
            self.assertTrue(all(math.isfinite(value) for value in ball))

    def test_dribble_touches_ground_and_returns_to_hand(self):
        for t in (PASS_START_S / 6, PASS_END_S + (GATHER_S - PASS_END_S) / 6):
            self.assertAlmostEqual(frame_at(t).poses["basketball"].position[2], BALL_RADIUS_M)
        for t in (0, PASS_START_S, PASS_END_S, GATHER_S):
            self.assertAlmostEqual(frame_at(t).poses["basketball"].position[2], HAND_HEIGHT_M)

    def test_pass_starts_and_ends_in_player_hands(self):
        for t, name in ((PASS_START_S, "player-a"), (PASS_END_S, "player-b")):
            frame = frame_at(t)
            player = frame.poses[name].position
            self.assert_position_close(
                frame.poses["basketball"].position,
                (player[0], player[1] + HAND_OFFSET_Y_M, HAND_HEIGHT_M),
            )
        midpoint = frame_at((PASS_START_S + PASS_END_S) / 2)
        self.assertAlmostEqual(midpoint.poses["basketball"].position[2], 1.7)

    def test_motion_is_continuous_at_phase_boundaries(self):
        for boundary in (PASS_START_S, PASS_END_S, SHOT_START_S, SHOT_END_S, LAND_S, GATHER_S, TAKEOFF_S, PLAYER_LAND_S, 4.3):
            before, after = frame_at(boundary - 1e-6), frame_at(boundary + 1e-6)
            for name in before.poses:
                distance = math.dist(before.poses[name].position, after.poses[name].position)
                self.assertLess(distance, 1e-4)

    def test_player_feet_stay_on_court(self):
        for i in range(101):
            for name in OFFENSE + DEFENSE:
                x, y, z = frame_at(i / 10).poses[name].position
                self.assertTrue(0.6 <= x <= 3.8)
                self.assertTrue(-1.5 <= y <= 1.5)
                self.assertGreaterEqual(z, 0)
                if name != "player-b":
                    self.assertEqual(z, 0)

    def test_cues_follow_play_order(self):
        self.assertEqual(frame_at(0).cue, "dribble-a")
        self.assertEqual(frame_at(PASS_START_S).cue, "pass-a-to-b")
        self.assertEqual(frame_at(PASS_END_S).cue, "dribble-b")

    def test_shot_passes_through_rim_and_finishes_above_floor(self):
        self.assert_position_close(frame_at(SHOT_END_S).poses["basketball"].position, HOOP)
        self.assertEqual(frame_at(SHOT_START_S).cue, "layup-b")
        self.assertEqual(frame_at(DURATION_S).cue, "complete")
        self.assertAlmostEqual(frame_at(DURATION_S).poses["basketball"].position[2], BALL_RADIUS_M)

    def test_brunson_beats_defender_and_jumps_for_layup(self):
        catch = frame_at(PASS_END_S).poses
        finish = frame_at(SHOT_START_S).poses
        self.assertLess(catch["player-b"].position[0], catch["defender-b"].position[0])
        self.assertGreater(finish["player-b"].position[0], finish["defender-b"].position[0] + 0.5)
        self.assertAlmostEqual(finish["player-b"].position[2], 0.36)
        self.assertGreater(finish["basketball"].position[2], 2.0)
        self.assertEqual(frame_at(GATHER_S).ball_owner, "player-b")
        self.assertIsNone(frame_at(SHOT_START_S).ball_owner)
        self.assertEqual(frame_at(PLAYER_LAND_S).poses["player-b"].position[2], 0)

    def test_ball_ownership_and_player_spacing(self):
        self.assertEqual(frame_at(1).ball_owner, "player-a")
        self.assertIsNone(frame_at(2.5).ball_owner)
        self.assertEqual(frame_at(4).ball_owner, "player-b")
        self.assertIsNone(frame_at(7).ball_owner)
        for i in range(1001):
            poses = frame_at(i / 100).poses
            players = OFFENSE + DEFENSE
            for j, name in enumerate(players):
                for other in players[j + 1:]:
                    self.assertGreater(math.dist(poses[name].position, poses[other].position), 0.48)


if __name__ == "__main__":
    unittest.main()
