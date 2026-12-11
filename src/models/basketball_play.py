"""A deterministic ten-second basketball play, independent of Viam and Isaac.

The scene uses stylized player props whose origins are at their feet.  Positions
are in world metres with Z pointing up.  Call ``frame_at(sim_elapsed_s)`` and
apply each returned pose to the corresponding pre-created prop.  This is
scripted, kinematic choreography, not a physical dribbling or human-motion
simulation.  It gives the camera controller a repeatable moving subject.
"""

from dataclasses import dataclass
import math


DURATION_S = 10.0
SHOT_START_S = 6.5
SHOT_END_S = 7.2
GATHER_S = 5.8
TAKEOFF_S = 6.0
PLAYER_LAND_S = 7.1
LAND_S = 9.5
HOOP = (3.94, 0.0, 2.22)
OFFENSE = ("player-a", "player-b", "player-c")
DEFENSE = ("defender-a", "defender-b", "defender-c")
PASS_START_S = 2.0
PASS_END_S = 3.5
BALL_RADIUS_M = 0.12
HAND_HEIGHT_M = 1.05
HAND_OFFSET_Y_M = -0.2

Point = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


@dataclass(frozen=True)
class Pose:
    """A prop's world position and scalar-first quaternion orientation."""

    position: Point
    orientation_wxyz: Quaternion = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PlayFrame:
    """All moving prop poses and the active human-readable play cue."""

    poses: dict[str, Pose]
    cue: str
    ball_owner: str | None = None


def _lerp(start: Point, end: Point, fraction: float) -> Point:
    return tuple(a + (b - a) * fraction for a, b in zip(start, end))


def _smoothstep(fraction: float) -> float:
    """Keep players from abruptly starting or stopping at their waypoints."""
    fraction = max(0.0, min(1.0, fraction))
    return fraction * fraction * (3.0 - 2.0 * fraction)


def _player_positions(t: float) -> dict[str, Point]:
    """Blue spacing and a wing cut, with red defenders shading each attacker."""
    a = _lerp((1.1, -0.95, 0.0), (1.8, -0.95, 0.0), _smoothstep(t / PASS_START_S))
    b = _lerp((2.3, 1.25, 0.0), (2.65, 0.8, 0.0), _smoothstep(t / PASS_END_S))
    if t > PASS_END_S:
        # Change direction inside the defender, then accelerate past his hip.
        if t < 4.3:
            b = _lerp((2.65, 0.8, 0.0), (2.8, 0.15, 0.0),
                      _smoothstep((t - PASS_END_S) / (4.3 - PASS_END_S)))
        else:
            b = _lerp((2.8, 0.15, 0.0), (3.65, -0.25, 0.0),
                      _smoothstep((t - 4.3) / (GATHER_S - 4.3)))
    if TAKEOFF_S < t < PLAYER_LAND_S:
        if t <= SHOT_START_S:
            jump = 0.36 * _smoothstep((t - TAKEOFF_S) / (SHOT_START_S - TAKEOFF_S))
        else:
            jump = 0.36 * (1 - _smoothstep((t - SHOT_START_S) / (PLAYER_LAND_S - SHOT_START_S)))
        b = (b[0], b[1], jump)
    # R2 reacts late and trails the drive, rather than staying ahead of Brunson.
    defender_b = _lerp((2.95, 1.35, 0.0), (3.15, 0.95, 0.0),
                       _smoothstep(t / PASS_END_S))
    if t > 4.3:
        defender_b = _lerp((3.15, 0.95, 0.0), (3.0, 0.45, 0.0),
                           _smoothstep((t - 4.3) / (GATHER_S - 4.3)))
    c = _lerp((1.15, 1.2, 0.0), (2.7, 1.25, 0.0), _smoothstep(t / SHOT_START_S))
    return {
        "player-a": a, "player-b": b, "player-c": c,
        "defender-a": (a[0] + 0.7, a[1] + 0.1, 0.0),
        "defender-b": defender_b,
        "defender-c": (c[0] + 0.65, c[1] + 0.25, 0.0),
    }


def _hand(player: Point) -> Point:
    return (player[0], player[1] + HAND_OFFSET_Y_M, HAND_HEIGHT_M)


def _dribble(player: Point, elapsed_s: float, interval_s: float) -> Point:
    # Three complete bounces: each interval starts and ends at the hand.
    phase = math.pi * 3.0 * elapsed_s / interval_s
    height = HAND_HEIGHT_M - (HAND_HEIGHT_M - BALL_RADIUS_M) * math.sin(phase) ** 2
    return (player[0], player[1] + HAND_OFFSET_Y_M, height)


def frame_at(t: float) -> PlayFrame:
    """Return the repeatable play pose at elapsed simulator time ``t``.

    Negative time returns the initial frame; times beyond ten seconds return
    the final frame.  Non-finite times are rejected rather than emitting NaN
    poses.  Reset consists of applying ``frame_at(0)`` and restarting the clock.
    ``ball_owner`` is absent while a pass or shot is in flight.
    """
    t = float(t)
    if not math.isfinite(t):
        raise ValueError("Play time must be finite")
    t = max(0.0, min(DURATION_S, t))
    players = _player_positions(t)
    player_a, player_b = players["player-a"], players["player-b"]
    owner = None

    if t < PASS_START_S:
        ball = _dribble(player_a, t, PASS_START_S)
        cue = "dribble-a"
        owner = "player-a"
    elif t < PASS_END_S:
        fraction = (t - PASS_START_S) / (PASS_END_S - PASS_START_S)
        # Pass endpoints use the players' positions at release and catch,
        # keeping the ball continuous as the receiver moves toward the pass.
        release_a = _player_positions(PASS_START_S)["player-a"]
        catch_b = _player_positions(PASS_END_S)["player-b"]
        ball = _lerp(_hand(release_a), _hand(catch_b), fraction)
        ball = (ball[0], ball[1], ball[2] + 4.0 * 0.65 * fraction * (1.0 - fraction))
        cue = "pass-a-to-b"
    elif t < GATHER_S:
        ball = _dribble(player_b, t - PASS_END_S, GATHER_S - PASS_END_S)
        cue = "dribble-b"
        owner = "player-b"
    elif t < SHOT_START_S:
        fraction = _smoothstep((t - GATHER_S) / (SHOT_START_S - GATHER_S))
        ball = (player_b[0] + 0.18 * fraction,
                player_b[1] + HAND_OFFSET_Y_M,
                HAND_HEIGHT_M + player_b[2] + 0.7 * fraction)
        cue = "gather-b"
        owner = "player-b"
    elif t < SHOT_END_S:
        fraction = (t - SHOT_START_S) / (SHOT_END_S - SHOT_START_S)
        feet = _player_positions(SHOT_START_S)["player-b"]
        release = (feet[0] + 0.18, feet[1] + HAND_OFFSET_Y_M,
                   HAND_HEIGHT_M + feet[2] + 0.7)
        ball = _lerp(release, HOOP, fraction)
        ball = (ball[0], ball[1], ball[2] + 4 * 0.28 * fraction * (1 - fraction))
        cue = "layup-b"
    else:
        fraction = min(1.0, (t - SHOT_END_S) / (LAND_S - SHOT_END_S))
        ball = (HOOP[0], HOOP[1], HOOP[2] - (HOOP[2] - BALL_RADIUS_M) * fraction ** 2)
        cue = "basket" if t < LAND_S else "complete"

    # Red players face the blue attack. Fixed limbs remain intentionally simple.
    poses = {name: Pose(position, (0.0, 0.0, 0.0, 1.0) if name in DEFENSE
                        else (1.0, 0.0, 0.0, 0.0))
             for name, position in players.items()}
    poses["basketball"] = Pose(ball)
    return PlayFrame(poses=poses, cue=cue, ball_owner=owner)
