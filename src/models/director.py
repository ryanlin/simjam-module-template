"""Choose which camera is the "active" one.

Pure logic: no Viam imports and no I/O, so it can be tested without a
simulator. Each loop, the caller hands `Director.update` the simulator time
and what every camera saw, and gets back the name of the active camera.

A sighting is what `find_ball` returned for that camera's frame:
`(u, v, radius_px)`, or None when the ball was not found (or the camera
errored, or was not read at all).

Rules:
    - Start on the first camera, in configured order, that sees the ball.
    - Stay on the active camera while it sees the ball, and for up to
      `lose_after_s` seconds of simulator time after its last sighting.
    - Once it has been lost for more than that, switch to a camera that sees
      the ball now: preferred cameras before last-resort ones, then the
      largest ball radius, then the earlier one in configured order.
    - If no other camera sees the ball, stay put and check again next update.
"""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

Sighting = Optional[Tuple[float, float, float]]  # (u, v, radius_px), or None

LOSE_AFTER_S = 2.0  # how long the active camera may go without the ball before a switch
_EPSILON_S = 1e-9   # so float noise at exactly `lose_after_s` does not count as "more than"


class Director:
    """Tracks the active camera and the record of switches for one run."""

    def __init__(
        self,
        cameras: Sequence[str],
        *,
        last_resort: Sequence[str] = (),
        lose_after_s: float = LOSE_AFTER_S,
        switching: bool = True,
    ) -> None:
        """`cameras` are the preferred cameras in priority order. `last_resort`
        cameras are chosen only when no preferred camera sees the ball.
        With `switching=False` the first active camera is kept for the whole run.
        """
        self._preferred: List[str] = list(dict.fromkeys(cameras))
        self._last_resort: List[str] = [c for c in dict.fromkeys(last_resort) if c not in self._preferred]
        self._lose_after_s = float(lose_after_s)
        self._switching = switching

        self._active: Optional[str] = None
        self._active_last_seen_s = 0.0  # when the active camera last saw the ball
        self._last_update_s: Optional[float] = None

        self._switch_times_s: List[float] = []
        self._time_on_camera_s: Dict[str, float] = {c: 0.0 for c in self._preferred + self._last_resort}
        self._unseen_since_s: Optional[float] = None  # start of the current stretch with no camera seeing the ball
        self._longest_unseen_s = 0.0

    @property
    def active(self) -> Optional[str]:
        """The active camera's name, or None if no camera has seen the ball yet."""
        return self._active

    def update(self, now_s: float, sightings: Mapping[str, Sighting]) -> Optional[str]:
        """Take one loop's sightings at simulator time `now_s`; return the active camera.

        A camera missing from `sightings`, or mapped to None, is not seeing the
        ball. Names that are not configured cameras are ignored. A timestamp
        that is not later than the previous one is treated as the same instant.
        """
        now_s = float(now_s)
        if self._last_update_s is not None:
            now_s = max(now_s, self._last_update_s)
            if self._active is not None:
                self._time_on_camera_s[self._active] += now_s - self._last_update_s
        self._last_update_s = now_s

        seeing_preferred = [c for c in self._preferred if sightings.get(c) is not None]
        seeing_last_resort = [c for c in self._last_resort if sightings.get(c) is not None]

        if seeing_preferred or seeing_last_resort:
            if self._unseen_since_s is not None:
                self._longest_unseen_s = max(self._longest_unseen_s, now_s - self._unseen_since_s)
                self._unseen_since_s = None
        elif self._unseen_since_s is None:
            self._unseen_since_s = now_s

        if self._active is None:
            # First selection: configured order, not radius. Not counted as a switch.
            first = (seeing_preferred or seeing_last_resort or [None])[0]
            if first is not None:
                self._active = first
                self._active_last_seen_s = now_s
            return self._active

        if sightings.get(self._active) is not None:
            self._active_last_seen_s = now_s
            return self._active

        lost_for_s = now_s - self._active_last_seen_s
        if self._switching and lost_for_s > self._lose_after_s + _EPSILON_S:
            candidates = seeing_preferred or seeing_last_resort
            if candidates:
                # max() keeps the first of equal radii, so ties go to configured order.
                self._active = max(candidates, key=lambda c: sightings[c][2])
                self._active_last_seen_s = now_s
                self._switch_times_s.append(now_s)
        return self._active

    def summary(self) -> dict:
        """The run's record, as plain JSON types for DoCommand's conversion.

        `time_on_camera_s` attributes each interval between two updates to the
        camera that was active during it. `longest_unseen_s` is the longest
        stretch in which no camera at all saw the ball, measured between
        updates; a stretch still open at the end runs to the last update.
        """
        longest = self._longest_unseen_s
        if self._unseen_since_s is not None and self._last_update_s is not None:
            longest = max(longest, self._last_update_s - self._unseen_since_s)
        return {
            "active_camera": self._active,
            "switches": len(self._switch_times_s),
            "switch_times_s": [round(t, 2) for t in self._switch_times_s],
            "time_on_camera_s": {c: round(t, 2) for c, t in self._time_on_camera_s.items()},
            "longest_unseen_s": round(longest, 2),
        }
