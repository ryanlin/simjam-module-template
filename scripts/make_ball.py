#!/usr/bin/env python3
"""Generate the basketball's visual mesh and portable leather material maps.

Run with the project virtualenv: ``venv/bin/python scripts/make_ball.py``.
The original spherical collision primitive and its physics are retained.
Only the visible surface is replaced; this script does not contact Viam.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RADIUS = 0.119
WIDTH, HEIGHT = 2048, 1024
SEED = 11


def _smoothstep(low: float, high: float, values: np.ndarray) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_maps(directory: Path) -> None:
    """Write deterministic, seamless-u leather maps using existing dependencies."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    # Small jittered, staggered leather pebbles, approximately 2.7 mm apart.
    spacing = 7.5
    rows, columns = math.ceil(HEIGHT / spacing), math.ceil(WIDTH / spacing)
    jitter_x = rng.uniform(-1.05, 1.05, (rows, columns)).astype(np.float32)
    jitter_y = rng.uniform(-1.05, 1.05, (rows, columns)).astype(np.float32)
    cell_row = np.floor(yy / spacing).astype(np.int32)
    distance = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
    for dy in (-1, 0, 1):
        row = (cell_row + dy) % rows
        shift = (row % 2) * spacing / 2
        cell_column = np.floor((xx - shift) / spacing).astype(np.int32)
        for dx in (-1, 0, 1):
            column = (cell_column + dx) % columns
            centre_x = column * spacing + shift + spacing / 2 + jitter_x[row, column]
            centre_y = row * spacing + spacing / 2 + jitter_y[row, column]
            delta_x = (xx - centre_x + WIDTH / 2) % WIDTH - WIDTH / 2
            delta_y = (yy - centre_y + HEIGHT / 2) % HEIGHT - HEIGHT / 2
            distance = np.minimum(distance, np.hypot(delta_x, delta_y))
    pebbles = np.clip(1 - (distance / 3.6) ** 2, 0, 1) ** 0.65
    grain = rng.normal(0, 0.035, pebbles.shape).astype(np.float32)

    # Three orthogonal great-circle channels produce eight curved panels.
    longitude = (xx + 0.5) / WIDTH * 2 * math.pi
    latitude = (yy + 0.5) / HEIGHT * math.pi
    sx = np.sin(latitude) * np.cos(longitude)
    sy = np.sin(latitude) * np.sin(longitude)
    sz = np.cos(latitude)
    channel_distance = np.minimum.reduce((
        np.abs(sz),
        np.abs((sx + sy) / math.sqrt(2)),
        np.abs((sx - sy) / math.sqrt(2)),
    ))
    # About 2.3 mm channel width, with a softly beveled edge.
    seams = 1 - _smoothstep(0.006, 0.012, channel_distance)
    groove = 1 - _smoothstep(0.003, 0.020, channel_distance)
    leather_height = (0.30 * pebbles + grain * 0.12) * (1 - seams) - 0.33 * groove
    gx = (np.roll(leather_height, -1, 1) - np.roll(leather_height, 1, 1)) / 2
    gy = np.gradient(leather_height, axis=0)
    normal = np.stack((-gx * 3.5, gy * 3.5, np.ones_like(gx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal_pixels = np.uint8(np.clip((normal * 0.5 + 0.5) * 255, 0, 255))

    variation = np.clip(0.91 + pebbles * 0.13 + grain * 0.16, 0.80, 1.06)
    # sRGB texture values approximate the corrected linear (1, .08, 0) material.
    orange = np.array((0.98, 0.335, 0.055), dtype=np.float32)
    seam_color = np.array((0.085, 0.069, 0.053), dtype=np.float32)
    albedo = orange[None, None, :] * variation[:, :, None]
    albedo = albedo * (1 - seams[:, :, None]) + seam_color * seams[:, :, None]
    albedo_image = Image.fromarray(np.uint8(np.clip(albedo * 255, 0, 255)))

    # Original restrained branding, away from the channels and silhouette.
    draw = ImageDraw.Draw(albedo_image)
    font = ImageFont.load_default(size=36)
    small_font = ImageFont.load_default(size=17)
    label_x, label_y = 0.50 * WIDTH, 0.38 * HEIGHT
    draw.text((label_x, label_y), "SIM JAM", font=font, anchor="mm", fill=(44, 28, 17))
    draw.text((label_x, label_y + 30), "OFFICIAL SIZE 7", font=small_font, anchor="mm", fill=(59, 37, 21))

    roughness = np.clip(0.63 + (1 - pebbles) * 0.11 + seams * 0.10 + grain * 0.06, 0.58, 0.86)
    albedo_image.save(directory / "basketball_albedo.png")
    Image.fromarray(normal_pixels).save(directory / "basketball_normal.png")
    Image.fromarray(np.uint8(roughness * 255)).save(directory / "basketball_roughness.png")


def _array(values, formatter) -> str:
    return ", ".join(formatter(value) for value in values)


def make_usda(texture_dir: str) -> str:
    """A UV render mesh plus the exact existing invisible sphere collider."""
    longitude_steps, latitude_steps = 96, 48
    points, normals, uv = [], [], []
    for row in range(latitude_steps + 1):
        theta = math.pi * row / latitude_steps
        for column in range(longitude_steps + 1):
            phi = 2 * math.pi * column / longitude_steps
            normal = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))
            normals.append(normal)
            points.append(tuple(RADIUS * value for value in normal))
            uv.append((column / longitude_steps, 1 - row / latitude_steps))
    indices = []
    for row in range(latitude_steps):
        for column in range(longitude_steps):
            a = row * (longitude_steps + 1) + column
            indices.extend((a, a + longitude_steps + 1, a + longitude_steps + 2, a + 1))
    vec = lambda point: "(" + ", ".join(f"{value:.7f}" for value in point) + ")"
    point_text = _array(points, vec)
    normal_text = _array(normals, vec)
    uv_text = _array(uv, vec)
    index_text = _array(indices, str)
    face_text = ", ".join(["4"] * (longitude_steps * latitude_steps))
    return f'''#usda 1.0
(
    defaultPrim = "ball"
    doc = "Procedural leather basketball. Generated by scripts/make_ball.py; Apache-2.0. Visual upgrade only: original sphere collision and physics retained."
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "ball" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = 0.62
    vector3f physics:velocity = (0, 0.6, 0)

    def Sphere "geom" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        double radius = 0.119
        float3[] extent = [(-0.119, -0.119, -0.119), (0.119, 0.119, 0.119)]
        token visibility = "invisible"
        rel material:binding = </ball/orange>
        rel material:binding:physics = </ball/bouncy>
    }}

    def Mesh "leather" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        point3f[] points = [{point_text}]
        normal3f[] normals = [{normal_text}] (interpolation = "vertex")
        int[] faceVertexCounts = [{face_text}]
        int[] faceVertexIndices = [{index_text}]
        texCoord2f[] primvars:st = [{uv_text}] (interpolation = "vertex")
        float3[] extent = [(-0.119, -0.119, -0.119), (0.119, 0.119, 0.119)]
        rel material:binding = </ball/orange>
    }}

    def Material "orange"
    {{
        token outputs:surface.connect = </ball/orange/shader.outputs:surface>
        def Shader "shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (1, 0.08, 0)
            color3f inputs:diffuseColor.connect = </ball/orange/albedo.outputs:rgb>
            color3f inputs:emissiveColor = (0, 0, 0)
            float inputs:roughness = 0.68
            float inputs:roughness.connect = </ball/orange/roughness.outputs:r>
            normal3f inputs:normal.connect = </ball/orange/normal.outputs:rgb>
            token outputs:surface
        }}
        def Shader "st"
        {{
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }}
        def Shader "albedo"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{texture_dir}/basketball_albedo.png@
            float2 inputs:st.connect = </ball/orange/st.outputs:result>
            token inputs:sourceColorSpace = "sRGB"
            token inputs:wrapS = "repeat"
            token inputs:wrapT = "clamp"
            float3 outputs:rgb
        }}
        def Shader "normal"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{texture_dir}/basketball_normal.png@
            float2 inputs:st.connect = </ball/orange/st.outputs:result>
            token inputs:sourceColorSpace = "raw"
            token inputs:wrapS = "repeat"
            token inputs:wrapT = "clamp"
            float4 inputs:scale = (2, 2, 2, 1)
            float4 inputs:bias = (-1, -1, -1, 0)
            float3 outputs:rgb
        }}
        def Shader "roughness"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{texture_dir}/basketball_roughness.png@
            float2 inputs:st.connect = </ball/orange/st.outputs:result>
            token inputs:sourceColorSpace = "raw"
            token inputs:wrapS = "repeat"
            token inputs:wrapT = "clamp"
            float outputs:r
        }}
    }}

    def Material "bouncy" (
        prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]
    )
    {{
        float physics:restitution = 1.0
        float physics:staticFriction = 0
        float physics:dynamicFriction = 0
        uniform token physxMaterial:restitutionCombineMode = "max"
        uniform token physxMaterial:frictionCombineMode = "min"
    }}
}}
'''


def generate(output: Path) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    texture_dir = output.parent / "ball_textures"
    make_maps(texture_dir)
    output.write_text(make_usda("ball_textures"))
    print(f"Generated {output}")
    print(f"Texture maps: {texture_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local" / "visual-upgrade" / "assets" / "ball.usda")
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()
