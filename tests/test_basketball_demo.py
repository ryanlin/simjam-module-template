import unittest

from models.basketball_demo import rehearse


class DemoTests(unittest.TestCase):
    def test_feedback_passes_and_frozen_camera_fails_same_play(self):
        tracked, frozen = rehearse(track=True), rehearse(track=False)
        self.assertTrue(tracked["result"]["passed"])
        self.assertFalse(frozen["result"]["passed"])
        self.assertEqual([f["positions"] for f in tracked["frames"]],
                         [f["positions"] for f in frozen["frames"]])
        self.assertLess(tracked["result"]["metrics"]["mean_pixel_error"],
                        frozen["result"]["metrics"]["mean_pixel_error"])

    def test_rehearsal_is_repeatable(self):
        self.assertEqual(rehearse(), rehearse())
