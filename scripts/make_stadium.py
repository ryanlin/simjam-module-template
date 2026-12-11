"""Write assets/stadium.usda: stepped stands around the court, with seated fans.

Scenery only, like the court: no physics, so nothing collides with it and the
ball's bounce can't change. Three stands face the basket end where the task
runs: one behind the baseline and one along each sideline. Each is a few rows
of steps with a bench and a seat-back on every row, split into sections by
aisles, and blocky fans (a body and a head, some with both arms up) sit in
most of the seats.

Coordinates are world coordinates (the `stadium` prop sits at the origin):
+x along the court away from the baseline at x = 0.6 m, +z up, in metres.
The stands start beyond the court's apron, the camera stands and towers and
every arm's reach; tests/test_stadium.py checks that against the machine config.

Colours keep away from the ball detector (src/models/detect.py), which takes
any saturated pixel within 25 degrees of orange (hue about 14 to 64 degrees),
with one deliberate exception: the orange seats.

The stands are in Knicks colours on black steps, in alternating rows: blue and
orange behind the baseline and along the left sideline (+y), blue and white
along the right sideline (-y). The orange is true Knicks orange (#F48328 on
screen, hue 27 degrees), which the detector does take for the ball. That is
the owner's decision (pull request #61): judges want to see the task both pass
and fail, so a camera that looks at the orange seats may lose the ball, while
one that looks at the blue and white stand has nothing to confuse it. Making
the tracking cope with the orange seats is left for later (issue #62).

Fans wear Knicks blue, white, silver and black, and skin tones are kept
unsaturated.

Everything of one colour is merged into one mesh, so the file has a handful of
meshes however many fans there are. A fixed seed picks who sits where, so the
file is the same on every run. Needs only the standard library. Don't edit
assets/stadium.usda by hand: change this script and run it.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

OUTPUT = Path(__file__).resolve().parent.parent / "assets" / "stadium.usda"

SEED = 39  # the issue number

ROWS = 7
ROW_DEPTH = 0.8         # each row is this much further out ...
ROW_RISE = 0.4          # ... and this much higher than the one in front
SEAT_PITCH = 0.65       # centre to centre along a row
AISLE = 1.0
OCCUPANCY = 0.6         # share of seats with a fan in them
ARMS_UP = 0.25          # share of fans with both arms up

# Where each stand's front row starts, and how far along it runs.
BASELINE_FRONT_X = -3.8          # behind the basket's support (to x = -2.7) and the sky tower's arm
SIDELINE_FRONT_Y = 10.6          # beyond the apron (|y| = 9.17), the sideline camera stands (to |y| = 9.25)
                                 # and those arms' reach, and the broadcast tower's arm
BASELINE_SPAN = (-SIDELINE_FRONT_Y, SIDELINE_FRONT_Y)   # y range of the stand behind the baseline
SIDELINE_SPAN = (BASELINE_FRONT_X, 12.0)                 # x range of each sideline stand
BASELINE_SECTION_SEATS = 8
SIDELINE_SECTION_SEATS = 10

# Within a row, measured outward from the row's front edge, and up from its tread.
BENCH = (0.25, 0.65, 0.42)       # from, to, height
BACK = (0.65, 0.72, 0.85)
TORSO = (0.40, 0.64, 0.55)       # from, to, height above the bench
TORSO_HALF_WIDTH = 0.19
HEAD = (0.42, 0.62, 0.22)        # from, to, height above the torso
HEAD_HALF_WIDTH = 0.10
ARM = (0.48, 0.56, 0.50)         # from, to, length above the shoulders
ARM_OFFSET = 0.21                # from the fan's centre line
ARM_HALF_WIDTH = 0.04

# name -> diffuse RGB, linear 0..1. Matte, so nothing mirrors the orange ball.
# Knicks blue is #006BB6 and silver #BEC0C2 on screen; these are their linear values.
# seat_orange is inside the detector's band on purpose; see the note at the top.
MATERIALS: Dict[str, Tuple[float, float, float]] = {
    "concrete": (0.03, 0.03, 0.035),       # black steps
    "seat": (0.0012, 0.1441, 0.4564),      # Knicks blue, #046AB4 on screen
    "seat_orange": (0.9047, 0.227, 0.0212),  # Knicks orange, #F48328 on screen (hue 27 deg)
    "seat_white": (0.92, 0.92, 0.92),      # white
    "jersey_blue": (0.00, 0.147, 0.468),
    "jersey_white": (0.92, 0.92, 0.92),
    "jersey_grey": (0.515, 0.527, 0.539),
    "jersey_black": (0.08, 0.08, 0.10),
    "skin_light": (0.72, 0.64, 0.58),
    "skin_medium": (0.55, 0.47, 0.42),
    "skin_dark": (0.30, 0.25, 0.22),
}
JERSEYS = ("jersey_blue", "jersey_blue", "jersey_blue", "jersey_white", "jersey_grey", "jersey_black")
SKINS = ("skin_light", "skin_medium", "skin_dark")
ROUGHNESS = 0.9

Point = Tuple[float, float, float]


@dataclass(frozen=True)
class Box:
    """One block of the stadium, axis-aligned, in world coordinates."""

    part: str      # concrete, bench, back, torso, head or arm
    material: str
    low: Point
    high: Point


@dataclass(frozen=True)
class Stand:
    """A stand, described in its own frame: u outward from its front edge, v along it."""

    name: str
    span: Tuple[float, float]
    section_seats: int

    def to_world(self, u: float, v: float, z: float) -> Point:
        if self.name == "baseline":
            return (BASELINE_FRONT_X - u, v, z)
        if self.name == "left":
            return (v, SIDELINE_FRONT_Y + u, z)
        return (v, -SIDELINE_FRONT_Y - u, z)

    def box(self, part: str, material: str, u: Sequence[float], v: Sequence[float], z: Sequence[float]) -> Box:
        a = self.to_world(u[0], v[0], z[0])
        b = self.to_world(u[1], v[1], z[1])
        low = tuple(round(min(a[i], b[i]), 3) for i in range(3))
        high = tuple(round(max(a[i], b[i]), 3) for i in range(3))
        return Box(part, material, low, high)  # type: ignore[arg-type]


# Seat colours of each stand's rows, front row first, alternating. Left is +y.
ROW_COLOURS = {
    "baseline": ("seat", "seat_orange"),   # Knicks blue and orange
    "left": ("seat", "seat_orange"),       # Knicks blue and orange
    "right": ("seat", "seat_white"),       # Knicks blue and white
}

STANDS = (
    Stand("baseline", BASELINE_SPAN, BASELINE_SECTION_SEATS),
    Stand("left", SIDELINE_SPAN, SIDELINE_SECTION_SEATS),
    Stand("right", SIDELINE_SPAN, SIDELINE_SECTION_SEATS),
)


def sections(span: Tuple[float, float], seats: int) -> List[Tuple[float, List[float]]]:
    """Fit as many whole sections of `seats` seats into the span as there is room for.

    Sections are separated by aisles and centred in the span. Returns each
    section as (its start along the stand, the centre of each of its seats).
    """
    length = span[1] - span[0]
    width = seats * SEAT_PITCH
    count = max(1, int((length + AISLE) // (width + AISLE)))
    used = count * width + (count - 1) * AISLE
    start = span[0] + (length - used) / 2
    out = []
    for i in range(count):
        s = start + i * (width + AISLE)
        out.append((s, [s + SEAT_PITCH * (j + 0.5) for j in range(seats)]))
    return out


def boxes() -> List[Box]:
    rng = random.Random(SEED)
    out: List[Box] = []
    for stand in STANDS:
        layout = sections(stand.span, stand.section_seats)
        first, last = layout[0][0], layout[-1][0] + stand.section_seats * SEAT_PITCH
        for row in range(ROWS):
            u0 = row * ROW_DEPTH
            tread = (row + 1) * ROW_RISE
            # The step itself, solid to the ground, the full length of the stand.
            out.append(stand.box("concrete", "concrete", (u0, u0 + ROW_DEPTH), (first, last), (0.0, tread)))
            seat = ROW_COLOURS[stand.name][row % 2]  # alternating rows
            for start, seats in layout:
                end = start + len(seats) * SEAT_PITCH
                out.append(stand.box("bench", seat, (u0 + BENCH[0], u0 + BENCH[1]), (start, end), (tread, tread + BENCH[2])))
                out.append(stand.box("back", seat, (u0 + BACK[0], u0 + BACK[1]), (start, end), (tread, tread + BACK[2])))
                for v in seats:
                    if rng.random() >= OCCUPANCY:
                        continue
                    jersey, skin = rng.choice(JERSEYS), rng.choice(SKINS)
                    arms_up = rng.random() < ARMS_UP
                    seat_top = tread + BENCH[2]
                    shoulders = seat_top + TORSO[2]
                    out.append(stand.box("torso", jersey, (u0 + TORSO[0], u0 + TORSO[1]), (v - TORSO_HALF_WIDTH, v + TORSO_HALF_WIDTH), (seat_top, shoulders)))
                    out.append(stand.box("head", skin, (u0 + HEAD[0], u0 + HEAD[1]), (v - HEAD_HALF_WIDTH, v + HEAD_HALF_WIDTH), (shoulders, shoulders + HEAD[2])))
                    if arms_up:
                        for side in (-1, 1):
                            c = v + side * ARM_OFFSET
                            out.append(stand.box("arm", jersey, (u0 + ARM[0], u0 + ARM[1]), (c - ARM_HALF_WIDTH, c + ARM_HALF_WIDTH), (shoulders - 0.1, shoulders + ARM[2])))
    return out


def fans() -> int:
    return sum(1 for b in boxes() if b.part == "torso")


# --- writing USD --------------------------------------------------------------

def _number(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _triple(point: Sequence[float]) -> str:
    return "(" + ", ".join(_number(v) for v in point) + ")"


# Top and four sides. Every box rests on something (the ground, a step, a
# bench or a body), so its underside never shows; leaving it out keeps the
# file small.
_FACES = ((4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _corners(box: Box) -> List[Point]:
    (x0, y0, z0), (x1, y1, z1) = box.low, box.high
    return [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]


def render() -> str:
    """The text of stadium.usda: one mesh per colour."""
    by_material: Dict[str, List[Box]] = {name: [] for name in MATERIALS}
    for box in boxes():
        by_material[box.material].append(box)

    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "stadium"',
        '    doc = "Stadium stands with seated fans around the court, scenery only (no physics). Generated by scripts/make_stadium.py; do not edit by hand. Apache-2.0."',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "stadium"',
        "{",
        '    def Scope "materials"',
        "    {",
    ]
    for name, colour in MATERIALS.items():
        lines += [
            f'        def Material "{name}"',
            "        {",
            f"            token outputs:surface.connect = </stadium/materials/{name}/shader.outputs:surface>",
            "",
            '            def Shader "shader"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = {_triple(colour)}",
            f"                float inputs:roughness = {_number(ROUGHNESS)}",
            "                token outputs:surface",
            "            }",
            "        }",
        ]
    lines += ["    }", ""]
    for name, group in by_material.items():
        if not group:
            continue
        points: List[Point] = []
        indices: List[int] = []
        for box in group:
            base = len(points)
            points += _corners(box)
            for face in _FACES:
                indices += [base + i for i in face]
        low = tuple(min(p[i] for p in points) for i in range(3))
        high = tuple(max(p[i] for p in points) for i in range(3))
        lines += [
            f'    def Mesh "{name}" (',
            '        prepend apiSchemas = ["MaterialBindingAPI"]',
            "    )",
            "    {",
            "        uniform bool doubleSided = 1",
            f"        float3[] extent = [{_triple(low)}, {_triple(high)}]",
            f"        int[] faceVertexCounts = [{', '.join(['4'] * (len(indices) // 4))}]",
            f"        int[] faceVertexIndices = [{', '.join(str(i) for i in indices)}]",
            f"        rel material:binding = </stadium/materials/{name}>",
            f"        point3f[] points = [{', '.join(_triple(p) for p in points)}]",
            f"        color3f[] primvars:displayColor = [{_triple(MATERIALS[name])}]",
            '        uniform token subdivisionScheme = "none"',
            "    }",
            "",
        ]
    lines[-1] = "}"
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="don't write; exit 1 if the file is out of date")
    args = parser.parse_args()
    text = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != text:
            print(f"{OUTPUT} is out of date: run python scripts/make_stadium.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text, newline="\n")
    print(f"wrote {OUTPUT} ({len(text) / 1024:.0f} KB, {len(boxes())} boxes, {fans()} fans)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
