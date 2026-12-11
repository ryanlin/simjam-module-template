"""Deterministic offline rehearsal: script -> ideal image -> controller -> score.

No Viam imports, network calls, physical dynamics or hardware commands.
"""

import math

from models.basketball_camera import Camera, tracking_step
from models.basketball_play import DURATION_S, frame_at
from models.basketball_scoring import in_region, score


def rehearse(*, track: bool = True, hz: int = 30) -> dict:
    if hz < 10:
        raise ValueError("use at least 10 samples per second")
    camera = Camera()
    camera.aim_at(frame_at(0).poses["basketball"].position)
    samples, frames = [], []
    # First second is acquisition; score the rest of the possession.
    acquire_s = 1.0
    for index in range(round(DURATION_S * hz) + 1):
        t = index / hz
        frame = frame_at(t)
        pixel = camera.pixel(frame.poses["basketball"].position)
        visible = pixel is not None and 0 <= pixel[0] <= camera.width and 0 <= pixel[1] <= camera.height
        inside = pixel is not None and in_region(*pixel, camera.width, camera.height)
        error = math.hypot(pixel[0] - camera.width / 2, pixel[1] - camera.height / 2) if visible else None
        if t >= acquire_s:
            samples.append((t - acquire_s, inside, error))
        frames.append({
            "time": round(t, 4), "cue": frame.cue, "ball_owner": frame.ball_owner,
            "positions": {name: list(pose.position) for name, pose in frame.poses.items()},
            "camera": {"yaw": camera.yaw, "pitch": camera.pitch},
            "pixel": list(pixel) if pixel is not None else None,
            "visible": visible, "in_region": inside,
        })
        if track:
            tracking_step(camera, pixel if visible else None, 1 / hz)
    return {"duration_s": DURATION_S, "mode": "offline ideal-camera rehearsal", "track": track,
            "result": score(samples, window_s=DURATION_S - acquire_s), "frames": frames,
            "camera_position": list(camera.position), "width": camera.width,
            "height": camera.height, "focal": camera.focal}
