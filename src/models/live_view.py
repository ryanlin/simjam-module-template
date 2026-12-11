"""What the director camera shows: which camera is active, and each camera's latest frame.

Pure state, shared inside the module's process. The multi-camera run sets the
active camera every loop (`set_active`), and `detect.read_rgb_image` keeps the
last picture it read from each camera (`remember`). `director_cam.DirectorCam`
serves that picture, so watching the director camera during a run costs no
extra camera reads.
"""

import time
from typing import Any, Callable, Dict, Optional, Tuple

FRESH_S = 2.0  # a remembered frame older than this is not shown; the camera is read instead

_active: Optional[str] = None
_frames: Dict[str, Tuple[Any, float]] = {}


def set_active(name: Optional[str]) -> None:
    """Name of the camera the run is using now, or None when no run has picked one."""
    global _active
    _active = name


def get_active() -> Optional[str]:
    return _active


def remember(name: Optional[str], image: Any, *, clock: Callable[[], float] = time.monotonic) -> None:
    """Keep the latest picture read from the camera called `name` (ignored without a name)."""
    if name:
        _frames[str(name)] = (image, clock())


def latest(name: str, max_age_s: float = FRESH_S, *, clock: Callable[[], float] = time.monotonic) -> Any:
    """The remembered picture for `name` if it is at most `max_age_s` old, else None."""
    entry = _frames.get(name)
    if entry is None or clock() - entry[1] > max_age_s:
        return None
    return entry[0]


def clear() -> None:
    """Forget the active camera and every remembered frame."""
    global _active
    _active = None
    _frames.clear()
