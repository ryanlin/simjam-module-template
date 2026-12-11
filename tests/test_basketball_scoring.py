import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.basketball_scoring import failure, in_region, project_to_pixel, score


class ProjectionTests(unittest.TestCase):
    def test_projection_uses_optical_axes(self):
        self.assertEqual(project_to_pixel((1, 0.5, 2), 100, 200, 320, 240), (370, 290))

    def test_camera_plane_and_behind_are_invisible(self):
        for z in (0, -1):
            self.assertIsNone(project_to_pixel((1, 2, z), 100, 100, 320, 240))

    def test_invalid_projection_is_rejected(self):
        for point in ((0, 0, math.nan), (math.inf, 0, 1), (0, 1)):
            with self.assertRaises(ValueError):
                project_to_pixel(point, 100, 100, 320, 240)
        with self.assertRaises(ValueError):
            project_to_pixel((0, 0, 1), 0, 100, 320, 240)

    def test_region_includes_edges_and_excludes_outside(self):
        self.assertTrue(in_region(64, 48, 640, 480))
        self.assertTrue(in_region(576, 432, 640, 480))
        self.assertFalse(in_region(63.99, 48, 640, 480))
        self.assertFalse(in_region(576, 432.01, 640, 480))

    def test_invalid_region(self):
        for kwargs in ({"width": 0}, {"region_fraction": 1.1}, {"region_fraction": 0}, {"u": math.nan}):
            args = dict(u=320, v=240, width=640, height=480)
            args.update(kwargs)
            with self.assertRaises(ValueError):
                in_region(**args)


class ScoreTests(unittest.TestCase):
    @staticmethod
    def samples(count=51):
        return [(5 * i / (count - 1), True, 10.0) for i in range(count)]

    def test_all_visible_passes_with_plain_metrics(self):
        result = score(self.samples())
        self.assertTrue(result["passed"])
        self.assertEqual(result["metrics"], dict(in_frame_pct=100.0, longest_gap_s=0.0,
                         mean_pixel_error=10.0, samples=51, observed_s=5.0))

    def test_exact_90_percent_passes(self):
        # One final invisible sample has zero held duration, but counts toward percentage.
        samples = self.samples(10)
        samples[-1] = (5.0, False, None)
        self.assertTrue(score(samples)["passed"])
        self.assertEqual(score(samples)["metrics"]["in_frame_pct"], 90.0)

    def test_low_fraction_fails(self):
        samples = [(i / 10, i % 2 == 0, None) for i in range(51)]
        result = score(samples)
        self.assertFalse(result["passed"])
        self.assertIn("in frame", result["summary"])

    def test_long_gap_fails_even_when_overall_fraction_is_high(self):
        # Enough clustered visible observations to exceed 90%; one long absence.
        samples = [(i / 100, True, 1.0) for i in range(90)]
        samples += [(1.0, False, None), (1.8, True, 1.0), (5.0, True, 1.0)]
        result = score(samples)
        self.assertFalse(result["passed"])
        self.assertGreater(result["metrics"]["in_frame_pct"], 90)
        self.assertAlmostEqual(result["metrics"]["longest_gap_s"], 0.8)
        self.assertIn("in a row", result["summary"])

    def test_exact_gap_limit_passes_and_trailing_gap_is_measured(self):
        samples = self.samples()
        for i in range(45, 51):
            samples[i] = (i / 10, False, None)
        result = score(samples, min_fraction=0.8)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["metrics"]["longest_gap_s"], 0.5)

    def test_empty_and_short_runs_fail(self):
        self.assertFalse(score([])["passed"])
        self.assertFalse(score([(0, True, None), (5, True, None)])["passed"])

    def test_time_coverage_required_even_with_many_samples(self):
        for samples in (
            [(i / 10, True, None) for i in range(11)],
            [(1 + i / 10, True, None) for i in range(41)],
        ):
            result = score(samples)
            self.assertFalse(result["passed"])
            self.assertIn("incomplete", result["summary"])

    def test_missing_errors_produce_none_mean(self):
        samples = [(t, visible, None) for t, visible, _ in self.samples()]
        self.assertIsNone(score(samples)["metrics"]["mean_pixel_error"])

    def test_generator_input_supported(self):
        self.assertTrue(score(iter(self.samples()))["passed"])

    def test_bad_sample_data_is_rejected(self):
        invalid = [
            [(0, True, None), (0, True, None)],
            [(1, True, None), (0, True, None)],
            [(math.nan, True, None)],
            [(0, True, math.inf)],
            [(0, True, -1)],
            [(0, 1, None)],
            [(-0.1, True, None)],
            [(5.1, True, None)],
            [(0, True)],
        ]
        for samples in invalid:
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                score(samples)

    def test_threshold_validation(self):
        for kwargs in ({"min_fraction": 2}, {"max_gap_s": -1}, {"window_s": 0},
                       {"min_samples": 1}, {"min_samples": True}, {"window_s": math.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                score([], **kwargs)

    def test_failure_result_has_same_shape(self):
        result = failure("never found basketball")
        self.assertFalse(result["passed"])
        self.assertEqual(result["summary"], "never found basketball")
        self.assertEqual(set(result["metrics"]), set(score(self.samples())["metrics"]))


if __name__ == "__main__":
    unittest.main()
