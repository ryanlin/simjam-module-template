"""Offline pan/tilt camera model and a bounded image-error controller.

This is a local prototype, NOT calibrated UR5e joint control. The preview uses
ideal ball detection; live images, camera transforms and joint mapping must be
verified on an isolated Isaac machine before the robot-tracking task is ready.
"""

from dataclasses import dataclass
import math


@dataclass
class Camera:
    position: tuple[float, float, float] = (0.0, -3.0, 1.5)
    yaw: float = 0.0
    pitch: float = 0.0
    width: int = 640
    height: int = 480
    horizontal_fov_deg: float = 36.0

    @property
    def focal(self) -> float:
        return self.width / (2 * math.tan(math.radians(self.horizontal_fov_deg) / 2))

    def aim_at(self, target: tuple[float, float, float]) -> None:
        x, y, z = (b - a for a, b in zip(self.position, target))
        self.yaw = math.atan2(y, x)
        self.pitch = math.atan2(z, math.hypot(x, y))

    def optical_point(self, target: tuple[float, float, float]) -> tuple[float, float, float]:
        dx, dy, dz = (b - a for a, b in zip(self.position, target))
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        # Optical axes: X right, Y down, Z forward. World Z points up.
        return (sy * dx - cy * dy,
                sp * cy * dx + sp * sy * dy - cp * dz,
                cp * cy * dx + cp * sy * dy + sp * dz)

    def pixel(self, target: tuple[float, float, float]) -> tuple[float, float] | None:
        x, y, z = self.optical_point(target)
        if z <= 0:
            return None
        return (self.width / 2 + self.focal * x / z,
                self.height / 2 + self.focal * y / z)


def tracking_step(camera: Camera, pixel: tuple[float, float] | None, dt: float,
                  *, gain: float = 12.0, max_rate_deg_s: float = 100.0) -> None:
    """Apply proportional visual feedback with a slew-rate limit.

    Lost/out-of-image detections hold position. Reacquisition is deliberately
    left for the live controller; the demo does not use hidden target positions
    to steer when the target is invisible.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if pixel is None:
        return
    u, v = pixel
    if not (0 <= u <= camera.width and 0 <= v <= camera.height):
        return
    limit = math.radians(max_rate_deg_s) * dt
    yaw_delta = -gain * math.atan((u - camera.width / 2) / camera.focal) * dt
    pitch_delta = -gain * math.atan((v - camera.height / 2) / camera.focal) * dt
    camera.yaw += max(-limit, min(limit, yaw_delta))
    camera.pitch = max(math.radians(-80), min(math.radians(80),
                       camera.pitch + max(-limit, min(limit, pitch_delta))))
