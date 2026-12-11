import math
import unittest

from models.basketball_camera import Camera, tracking_step


class CameraTests(unittest.TestCase):
    def test_aim_projects_to_centre(self):
        camera = Camera()
        target = (2, 0.5, 1.2)
        camera.aim_at(target)
        u, v = camera.pixel(target)
        self.assertAlmostEqual(u, 320)
        self.assertAlmostEqual(v, 240)

    def test_target_behind_camera(self):
        camera = Camera(position=(0, 0, 0))
        self.assertIsNone(camera.pixel((-1, 0, 0)))

    def test_feedback_reduces_image_error(self):
        camera = Camera(position=(0, 0, 0))
        target = (2, 0.2, 0.1)
        before = math.dist(camera.pixel(target), (320, 240))
        tracking_step(camera, camera.pixel(target), 1 / 30)
        self.assertLess(math.dist(camera.pixel(target), (320, 240)), before)

    def test_lost_target_holds_and_slew_is_bounded(self):
        camera = Camera()
        tracking_step(camera, None, 0.1)
        self.assertEqual((camera.yaw, camera.pitch), (0, 0))
        tracking_step(camera, (640, 480), 0.1, max_rate_deg_s=10)
        self.assertLessEqual(abs(camera.yaw), math.radians(1))
        self.assertLessEqual(abs(camera.pitch), math.radians(1))
