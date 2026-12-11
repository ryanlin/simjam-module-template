"""Generate assets/court.usda: a regulation NBA basketball court.

    python scripts/make_court.py            # rewrite assets/court.usda
    python scripts/make_court.py --check    # exit 1 if the file is out of date

The court is scenery. It has no colliders and no rigid bodies, so nothing in
the simulation touches it: the ball keeps bouncing on the ground plane. The
floor markings sit a few millimetres above the ground so they show.

The file's origin is centre court on the floor, +x toward one basket, +y
toward one sideline and +z up, in metres. `elements()` returns the same
geometry as plain data, which is what the tests check.

Colours are chosen so the ball detector (src/models/detect.py) can't take any
of them for the ball: nothing saturated within 25 degrees of orange. That is
why the rim is red, not orange, and the hardwood is pale.

Needs only the standard library. Don't edit assets/court.usda by hand.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

OUTPUT = Path(__file__).resolve().parent.parent / "assets" / "court.usda"

FT = 0.3048
IN = 0.0254

# Regulation dimensions (NBA rule book, rule 1), in metres.
COURT_LENGTH = 94 * FT
COURT_WIDTH = 50 * FT
HALF_LENGTH = COURT_LENGTH / 2
HALF_WIDTH = COURT_WIDTH / 2
LINE_WIDTH = 2 * IN
CENTRE_CIRCLE_RADIUS = 6 * FT
CENTRE_INNER_RADIUS = 2 * FT
KEY_HALF_WIDTH = 8 * FT
FREE_THROW_FROM_BASELINE = 19 * FT    # far edge of the free-throw line
FREE_THROW_CIRCLE_RADIUS = 6 * FT
BACKBOARD_FROM_BASELINE = 4 * FT      # front face
BACKBOARD_WIDTH = 6 * FT
BACKBOARD_HEIGHT = 3.5 * FT
BACKBOARD_BOTTOM = 10 * FT - 6 * IN   # the rim sits 6 in above the bottom edge
BACKBOARD_THICKNESS = 0.03
TARGET_WIDTH = 24 * IN                # the rectangle painted behind the rim
TARGET_HEIGHT = 18 * IN
RIM_HEIGHT = 10 * FT
RIM_INNER_RADIUS = 9 * IN
RIM_TUBE_RADIUS = 0.01
RIM_FROM_BASELINE = BACKBOARD_FROM_BASELINE + 15 * IN  # centre of the hoop
RESTRICTED_RADIUS = 4 * FT
THREE_POINT_RADIUS = 23.75 * FT
THREE_POINT_CORNER = 22 * FT          # sideways distance from the hoop in the corners
NET_LENGTH = 0.42
SUPPORT_FROM_BASELINE = 2.4            # centre of the post; not in the rule book
NET_BOTTOM_RADIUS = 0.15

APRON = 1.5  # floor shown beyond the boundary lines

# Heights of the floor layers above the ground plane. 2 mm apart so they
# don't flicker against each other; all far below the ball's 0.06 m radius.
Z_APRON = 0.002
Z_WOOD = 0.004
Z_PAINT = 0.006
Z_LINE = 0.008
Z_SPONSOR = 0.010  # painted over the centre markings, without flickering
FLOOR_TOP = Z_SPONSOR

PLANK_WIDTH = 0.254  # strips of slightly different wood, running the court's length

# name -> (diffuse RGB 0..1, roughness). The floor is matte so it doesn't
# mirror the orange ball.
MATERIALS: Dict[str, Tuple[Tuple[float, float, float], float]] = {
    "wood_a": ((0.80, 0.71, 0.60), 0.9),
    "wood_b": ((0.77, 0.68, 0.57), 0.9),
    "wood_c": ((0.83, 0.74, 0.63), 0.9),
    "paint": ((0.02, 0.24, 0.58), 0.9),
    "line": ((0.95, 0.95, 0.95), 0.9),
    "glass": ((0.88, 0.91, 0.94), 0.3),
    "rim": ((0.78, 0.05, 0.12), 0.5),
    "net": ((0.93, 0.93, 0.93), 0.9),
    "support": ((0.10, 0.12, 0.18), 0.7),
    "padding": ((0.03, 0.20, 0.50), 0.8),
    "sponsor_black": ((0.015, 0.015, 0.015), 0.9),
    "sponsor_white": ((0.95, 0.95, 0.95), 0.9),
}

# Official Viam wordmark outlines, in the SVG's 294.07 x 57.16 coordinates.
# Source: https://cdn.prod.website-files.com/62fba5686b6d47fe2a1ed2a6/62fba5686b6d47723d1ed2af_VIAM-logo-white.svg
# Triangles preserve the concave silhouettes without external textures or fonts.
VIAM_GLYPHS = (
    (((42.69, 28.8), (21.27, 0), (0, 0), (42.69, 57.16), (85.39, 0), (64.26, 0)),
     ((0, 1, 2), (0, 2, 3), (5, 0, 3), (3, 4, 5))),
    (((107, 0), (89.92, 0), (89.92, 57.16), (107, 57.16)),
     ((3, 0, 1), (1, 2, 3))),
    (((111.53, 57.16), (132.66, 57.16), (154.22, 28.36), (175.64, 57.16),
      (196.91, 57.16), (154.22, 0)),
     ((5, 0, 1), (5, 1, 2), (5, 2, 3), (3, 4, 5))),
    (((294.07, 0), (271.35, 0), (247.62, 28.94), (224.03, 0), (201.45, 0),
      (201.45, 57.16), (218.38, 57.16), (218.38, 20.84), (247.61, 57.16),
      (276.99, 20.84), (276.99, 57.16), (294.07, 57.16)),
     ((11, 0, 1), (2, 3, 4), (4, 5, 6), (4, 6, 7), (2, 4, 7),
      (2, 7, 8), (1, 2, 8), (1, 8, 9), (11, 1, 9), (9, 10, 11))),
)

CENTRE_LOGO_WIDTH = 8.0
SPONSOR_PANEL_CENTRES = (-8.0, 0.0, 8.0)
SPONSOR_PANEL_Y = HALF_WIDTH + 0.8
SPONSOR_PANEL_WIDTH = 3.2
SPONSOR_PANEL_HEIGHT = 0.95
SPONSOR_PANEL_DEPTH = 0.12

Point = Tuple[float, float, float]


@dataclass(frozen=True)
class Element:
    """One piece of the court: a mesh in a single colour."""

    name: str
    material: str
    points: Tuple[Point, ...]
    faces: Tuple[Tuple[int, ...], ...]

    @property
    def low(self) -> Point:
        return tuple(min(p[i] for p in self.points) for i in range(3))  # type: ignore[return-value]

    @property
    def high(self) -> Point:
        return tuple(max(p[i] for p in self.points) for i in range(3))  # type: ignore[return-value]

    @property
    def is_floor(self) -> bool:
        """True for flat markings on the floor, false for anything that stands up."""
        return self.high[2] <= FLOOR_TOP + 1e-9


def _rect(name: str, material: str, x0: float, x1: float, y0: float, y1: float, z: float) -> Element:
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return Element(name, material, ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)), ((0, 1, 2, 3),))


def _arc(
    name: str,
    material: str,
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
    start_deg: float,
    end_deg: float,
    z: float,
    segments: int,
) -> Element:
    """A flat band between two radii, from start_deg to end_deg (counter-clockwise)."""
    points: List[Point] = []
    for i in range(segments + 1):
        a = math.radians(start_deg + (end_deg - start_deg) * i / segments)
        c, s = math.cos(a), math.sin(a)
        points.append((cx + r_inner * c, cy + r_inner * s, z))
        points.append((cx + r_outer * c, cy + r_outer * s, z))
    faces = tuple((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(segments))
    return Element(name, material, tuple(points), faces)


def _box(name: str, material: str, low: Sequence[float], high: Sequence[float]) -> Element:
    (x0, y0, z0), (x1, y1, z1) = low, high
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    points = (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return Element(name, material, points, faces)


def _torus(name: str, material: str, centre: Point, ring_radius: float, tube_radius: float) -> Element:
    around, across = 32, 8
    points: List[Point] = []
    for i in range(around):
        a = 2 * math.pi * i / around
        for j in range(across):
            b = 2 * math.pi * j / across
            r = ring_radius + tube_radius * math.cos(b)
            points.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), centre[2] + tube_radius * math.sin(b)))
    faces = []
    for i in range(around):
        for j in range(across):
            a0, a1 = i * across, ((i + 1) % around) * across
            j1 = (j + 1) % across
            faces.append((a0 + j, a1 + j, a1 + j1, a0 + j1))
    return Element(name, material, tuple(points), tuple(faces))


def _net(name: str, centre: Point) -> Element:
    """Strips hanging from the rim and narrowing toward the bottom, with gaps between them."""
    strips = 12
    points: List[Point] = []
    faces = []
    for i in range(strips):
        a0 = 2 * math.pi * i / strips
        a1 = a0 + 2 * math.pi / strips * 0.45
        n = len(points)
        for a in (a0, a1):
            points.append((centre[0] + RIM_INNER_RADIUS * math.cos(a), centre[1] + RIM_INNER_RADIUS * math.sin(a), centre[2]))
            # the bottom is twisted a little, so the strips slant like a net
            b = a + 2 * math.pi / strips * 0.5
            points.append((centre[0] + NET_BOTTOM_RADIUS * math.cos(b), centre[1] + NET_BOTTOM_RADIUS * math.sin(b), centre[2] - NET_LENGTH))
        faces.append((n, n + 1, n + 3, n + 2))
    return Element(name, "net", tuple(points), tuple(faces))


def _mirror(element: Element, name: str) -> Element:
    """The same element at the other end of the court: rotated half a turn about centre court."""
    return Element(name, element.material, tuple((-x, -y, z) for x, y, z in element.points), element.faces)


def _floor() -> List[Element]:
    edge_x, edge_y = HALF_LENGTH + LINE_WIDTH + APRON, HALF_WIDTH + LINE_WIDTH + APRON
    out = [_rect("apron", "padding", -edge_x, edge_x, -edge_y, edge_y, Z_APRON)]

    # Hardwood: planks along the length of the court, in three close shades.
    woods = ("wood_a", "wood_b", "wood_c")
    planks = round(COURT_WIDTH / PLANK_WIDTH)
    for i in range(planks):
        y0 = -HALF_WIDTH + COURT_WIDTH * i / planks
        y1 = -HALF_WIDTH + COURT_WIDTH * (i + 1) / planks
        out.append(_rect(f"plank_{i:02d}", woods[(i * 7 + i // 3) % 3], -HALF_LENGTH, HALF_LENGTH, y0, y1, Z_WOOD))

    # Boundary lines lie outside the playing area; the court is measured to their inside edges.
    out.append(_rect("sideline_left", "line", -HALF_LENGTH - LINE_WIDTH, HALF_LENGTH + LINE_WIDTH, HALF_WIDTH, HALF_WIDTH + LINE_WIDTH, Z_LINE))
    out.append(_rect("sideline_right", "line", -HALF_LENGTH - LINE_WIDTH, HALF_LENGTH + LINE_WIDTH, -HALF_WIDTH - LINE_WIDTH, -HALF_WIDTH, Z_LINE))
    out.append(_rect("centre_line", "line", -LINE_WIDTH / 2, LINE_WIDTH / 2, -HALF_WIDTH, HALF_WIDTH, Z_LINE))
    out.append(_arc("centre_circle", "line", 0, 0, CENTRE_CIRCLE_RADIUS - LINE_WIDTH, CENTRE_CIRCLE_RADIUS, 0, 360, Z_LINE, 64))
    out.append(_arc("centre_inner_circle", "line", 0, 0, CENTRE_INNER_RADIUS - LINE_WIDTH, CENTRE_INNER_RADIUS, 0, 360, Z_LINE, 32))
    return out


def _end() -> List[Element]:
    """Everything at the +x end. The -x end is this, mirrored."""
    baseline = HALF_LENGTH
    hoop_x = baseline - RIM_FROM_BASELINE
    line_x = baseline - FREE_THROW_FROM_BASELINE  # far edge of the free-throw line
    out = [_rect("baseline", "line", baseline, baseline + LINE_WIDTH, -HALF_WIDTH, HALF_WIDTH, Z_LINE)]

    # The key ("the paint").
    out.append(_rect("key", "paint", line_x, baseline, -KEY_HALF_WIDTH, KEY_HALF_WIDTH, Z_PAINT))
    out.append(_rect("key_line_left", "line", line_x, baseline, KEY_HALF_WIDTH - LINE_WIDTH, KEY_HALF_WIDTH, Z_LINE))
    out.append(_rect("key_line_right", "line", line_x, baseline, -KEY_HALF_WIDTH, -KEY_HALF_WIDTH + LINE_WIDTH, Z_LINE))
    out.append(_rect("free_throw_line", "line", line_x, line_x + LINE_WIDTH, -KEY_HALF_WIDTH, KEY_HALF_WIDTH, Z_LINE))

    # Free-throw circle: solid on the side away from the basket, dashed inside the key.
    r = FREE_THROW_CIRCLE_RADIUS
    out.append(_arc("free_throw_circle", "line", line_x, 0, r - LINE_WIDTH, r, 90, 270, Z_LINE, 32))
    dashes = 6
    for i in range(dashes):
        start = -90 + 180 * (i + 0.25) / dashes
        out.append(_arc(f"free_throw_dash_{i}", "line", line_x, 0, r - LINE_WIDTH, r, start, start + 180 * 0.5 / dashes, Z_LINE, 3))

    # Restricted area: a half circle under the hoop, joined to the line of the backboard.
    r = RESTRICTED_RADIUS
    board_x = baseline - BACKBOARD_FROM_BASELINE
    out.append(_arc("restricted_arc", "line", hoop_x, 0, r - LINE_WIDTH, r, 90, 270, Z_LINE, 24))
    out.append(_rect("restricted_left", "line", hoop_x, board_x, r - LINE_WIDTH, r, Z_LINE))
    out.append(_rect("restricted_right", "line", hoop_x, board_x, -r, -r + LINE_WIDTH, Z_LINE))

    # Three-point line: straight in the corners, then an arc around the hoop.
    r = THREE_POINT_RADIUS
    corner_y = THREE_POINT_CORNER
    reach = math.sqrt(r * r - corner_y * corner_y)  # how far from the hoop the corners end
    angle = math.degrees(math.atan2(corner_y, -reach))
    out.append(_arc("three_point_arc", "line", hoop_x, 0, r - LINE_WIDTH, r, angle, 360 - angle, Z_LINE, 64))
    out.append(_rect("three_point_corner_left", "line", hoop_x - reach, baseline, corner_y - LINE_WIDTH, corner_y, Z_LINE))
    out.append(_rect("three_point_corner_right", "line", hoop_x - reach, baseline, -corner_y, -corner_y + LINE_WIDTH, Z_LINE))

    # Backboard, with the rectangle painted behind the rim.
    top = BACKBOARD_BOTTOM + BACKBOARD_HEIGHT
    out.append(_box("backboard", "glass", (board_x, -BACKBOARD_WIDTH / 2, BACKBOARD_BOTTOM), (board_x + BACKBOARD_THICKNESS, BACKBOARD_WIDTH / 2, top)))
    face, t = board_x - 0.004, 0.05  # 4 mm proud of the glass
    w, z0, z1 = TARGET_WIDTH / 2, RIM_HEIGHT, RIM_HEIGHT + TARGET_HEIGHT
    out.append(_box("target_bottom", "rim", (face, -w, z0), (board_x, w, z0 + t)))
    out.append(_box("target_top", "rim", (face, -w, z1 - t), (board_x, w, z1)))
    out.append(_box("target_left", "rim", (face, w - t, z0), (board_x, w, z1)))
    out.append(_box("target_right", "rim", (face, -w, z0), (board_x, -w + t, z1)))

    # Rim, the bracket that holds it, and the net.
    hoop = (hoop_x, 0.0, RIM_HEIGHT - RIM_TUBE_RADIUS)
    out.append(_torus("rim", "rim", hoop, RIM_INNER_RADIUS + RIM_TUBE_RADIUS, RIM_TUBE_RADIUS))
    out.append(_box("rim_bracket", "rim", (hoop_x + RIM_INNER_RADIUS, -0.06, RIM_HEIGHT - 0.08), (board_x, 0.06, RIM_HEIGHT)))
    out.append(_net("net", (hoop_x, 0.0, RIM_HEIGHT - 2 * RIM_TUBE_RADIUS)))

    # The support stands well behind the baseline and reaches over it to the
    # backboard, which leaves the strip behind the baseline free for cameras.
    post_x = baseline + SUPPORT_FROM_BASELINE
    out.append(_box("support_base", "padding", (post_x - 0.5, -0.6, 0.0), (post_x + 0.9, 0.6, 0.6)))
    out.append(_box("support_post", "support", (post_x - 0.15, -0.15, 0.6), (post_x + 0.15, 0.15, 3.5)))
    out.append(_box("support_arm", "support", (board_x + BACKBOARD_THICKNESS, -0.1, 3.2), (post_x + 0.15, 0.1, 3.4)))
    return out


def _wordmark(name: str, material: str, centre: Point, width: float,
              upright: bool = False) -> Element:
    """Logo readable from the -y broadcast side, on the floor or a panel."""
    points = []
    faces = []
    scale = width / 294.07
    for outline, triangles in VIAM_GLYPHS:
        offset = len(points)
        for x, y in outline:
            u, v = (x - 294.07 / 2) * scale, (57.16 / 2 - y) * scale
            points.append((centre[0] + u, centre[1] if upright else centre[1] + v,
                           centre[2] + v if upright else centre[2]))
        faces.extend(tuple(offset + i for i in face) for face in triangles)
    return Element(name, material, tuple(points), tuple(faces))


def _sponsorship() -> List[Element]:
    out = [_wordmark("viam_centre_logo", "sponsor_black", (0, 0, Z_SPONSOR),
                     CENTRE_LOGO_WIDTH)]
    # Quarter turns keep each board facing into the court. Baseline boards
    # flank the basket supports, leaving the middle clear for the cameras.
    placements = [(x, SPONSOR_PANEL_Y, 0) for x in SPONSOR_PANEL_CENTRES]
    placements += [(x, -SPONSOR_PANEL_Y, 2) for x in SPONSOR_PANEL_CENTRES]
    placements += [(HALF_LENGTH + 0.8, y, 3) for y in (-4.8, 4.8)]
    placements += [(-HALF_LENGTH - 0.8, y, 1) for y in (-4.8, 4.8)]
    for i, (x, y, turns) in enumerate(placements, 1):
        half_w, half_d = SPONSOR_PANEL_WIDTH / 2, SPONSOR_PANEL_DEPTH / 2
        board = _box(f"viam_panel_{i}", "sponsor_black",
                     (-half_w, -half_d, Z_APRON),
                     (half_w, half_d, Z_APRON + SPONSOR_PANEL_HEIGHT))
        front = _wordmark(f"viam_panel_logo_{i}", "sponsor_white",
                          (0, -half_d - 0.004, Z_APRON + SPONSOR_PANEL_HEIGHT / 2),
                          2.6, upright=True)
        # Print the back too so overview cameras outside the court can read it.
        rear = Element(f"viam_panel_rear_logo_{i}", front.material,
                       tuple((-u, -v, z) for u, v, z in front.points), front.faces)
        for element in (board, front, rear):
            points = []
            for u, v, z in element.points:
                for _ in range(turns):
                    u, v = -v, u
                points.append((x + u, y + v, z))
            out.append(Element(element.name, element.material, tuple(points), element.faces))
    return out


def elements() -> List[Element]:
    """Every piece of the court, in the file's frame (origin at centre court)."""
    out = _floor() + _sponsorship()
    for element in _end():
        out.append(Element(f"{element.name}_a", element.material, element.points, element.faces))
        out.append(_mirror(element, f"{element.name}_b"))
    return out


def _number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _triple(point: Sequence[float]) -> str:
    return "(" + ", ".join(_number(v) for v in point) + ")"


def render() -> str:
    """The text of court.usda."""
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "court"',
        '    doc = "Regulation NBA basketball court, scenery only (no physics). Generated by scripts/make_court.py; do not edit by hand. Apache-2.0."',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "court"',
        "{",
        '    def Scope "materials"',
        "    {",
    ]
    for name, (colour, roughness) in MATERIALS.items():
        lines += [
            f'        def Material "{name}"',
            "        {",
            f"            token outputs:surface.connect = </court/materials/{name}/shader.outputs:surface>",
            "",
            '            def Shader "shader"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = {_triple(colour)}",
            f"                float inputs:roughness = {_number(roughness)}",
            "                token outputs:surface",
            "            }",
            "        }",
        ]
    lines += ["    }", ""]
    for element in elements():
        colour = MATERIALS[element.material][0]
        counts = ", ".join(str(len(face)) for face in element.faces)
        indices = ", ".join(str(i) for face in element.faces for i in face)
        points = ", ".join(_triple(p) for p in element.points)
        lines += [
            f'    def Mesh "{element.name}" (',
            '        prepend apiSchemas = ["MaterialBindingAPI"]',
            "    )",
            "    {",
            "        uniform bool doubleSided = 1",
            f"        float3[] extent = [{_triple(element.low)}, {_triple(element.high)}]",
            f"        int[] faceVertexCounts = [{counts}]",
            f"        int[] faceVertexIndices = [{indices}]",
            f"        rel material:binding = </court/materials/{element.material}>",
            f"        point3f[] points = [{points}]",
            f"        color3f[] primvars:displayColor = [{_triple(colour)}]",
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
            print(f"{OUTPUT} is out of date: run python scripts/make_court.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text)
    print(f"wrote {OUTPUT} ({len(text) / 1024:.0f} KB, {len(elements())} meshes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
