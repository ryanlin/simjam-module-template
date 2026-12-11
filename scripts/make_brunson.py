#!/usr/bin/env python3
"""Generate six detailed, root-compatible Brunson USD parts with Blender.

Run locally, never on the simulator VM:
  Blender --background --factory-startup --python scripts/make_brunson.py -- --output local/visual-upgrade/assets

The six roots retain the original cube figure's pivots. Front is -X, +Z is up,
and units are metres. Hidden box colliders preserve the old physical envelope;
the face, jersey lettering, hair, hands and shoes are visual geometry only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
from pxr import Gf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parents[1]
PIVOTS = {
    "brunson_head": (2.3, 0.0, 1.74),
    "brunson_torso": (2.3, 0.0, 1.25),
    "brunson_arm_l": (2.3, 0.29, 1.28),
    "brunson_arm_r": (2.3, -0.29, 1.28),
    "brunson_leg_l": (2.3, 0.11, 0.45),
    "brunson_leg_r": (2.3, -0.11, 0.45),
}
BOXES = {
    "brunson_head": (0.22, 0.22, 0.28),
    "brunson_torso": (0.22, 0.46, 0.7),
    "brunson_arm_l": (0.12, 0.12, 0.6),
    "brunson_arm_r": (0.12, 0.12, 0.6),
    "brunson_leg_l": (0.16, 0.16, 0.9),
    "brunson_leg_r": (0.16, 0.16, 0.9),
}
MATERIALS = {}


def srgb_hex(value):
    """Convert a display/reference colour into linear USD shader RGB."""
    values = [int(value.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in values)


def material(name, color, roughness=0.55, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    MATERIALS[name] = mat
    return mat


def setup_materials():
    MATERIALS.clear()
    # Match the user's warm-tan reference, rather than changing the person's
    # complexion to accommodate the current orange colour detector.
    material("skin", srgb_hex("#C17A42"), 0.62)
    material("skin_light", srgb_hex("#D48C50"), 0.63)
    material("skin_shadow", srgb_hex("#9A5A33"), 0.72)
    mouth = material("mouth", srgb_hex("#633629"), 1.0)
    specular = mouth.node_tree.nodes.get("Principled BSDF").inputs.get("Specular IOR Level")
    if specular is not None:
        specular.default_value = 0.0
    material("hair", (0.012, 0.008, 0.007), 0.82)
    material("hair_ridge", (0.025, 0.016, 0.012), 0.76)
    material("eyebrow", (0.025, 0.012, 0.010), 0.8)
    material("eye_white", (0.77, 0.76, 0.71), 0.32)
    material("iris", (0.045, 0.020, 0.012), 0.34)
    material("pupil", (0.002, 0.002, 0.002), 0.28)
    # Match the deeper royal fabric in the Icon jersey reference. The flat
    # brand swatch rendered too cyan under the scene's lights and tone mapping.
    material("royal_blue", srgb_hex("#203C96"), 0.86)
    material("blue_shadow", srgb_hex("#09245B"), 0.9)
    material("blue_highlight", srgb_hex("#2355AD"), 0.82)
    material("white", (0.88, 0.90, 0.92), 0.65)
    material("sock", (0.75, 0.78, 0.80), 0.88)
    material("sole", (0.63, 0.67, 0.70), 0.8)
    material("shoe", (0.025, 0.035, 0.055), 0.57)


def finish(obj, name, mat):
    obj.name = name
    obj.data.materials.append(MATERIALS[mat])
    if obj.type == "MESH":
        for face in obj.data.polygons:
            face.use_smooth = True
    return obj


def ellipsoid(name, position, scale, mat, segments=24, rings=12):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, location=position)
    obj = finish(bpy.context.object, name, mat)
    obj.scale = scale
    return obj


def segment(name, start, end, radius_a, radius_b, mat, sides=20):
    a, b = Vector(start), Vector(end)
    axis = b - a
    bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=radius_a, radius2=radius_b,
                                    depth=axis.length, location=(a + b) * 0.5)
    obj = finish(bpy.context.object, name, mat)
    obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    bevel = obj.modifiers.new("rounded_edges", "BEVEL")
    bevel.width = min(radius_a, radius_b) * 0.35
    bevel.segments = 3
    return obj


def curve(name, points, radius, mat):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.resolution_u = 2
    data.bevel_depth = radius
    data.bevel_resolution = 2
    data.use_fill_caps = True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for p, co in zip(spline.points, points):
        p.co = (*co, 1)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(MATERIALS[mat])
    return obj


def ring(name, position, rx, ry, radius, mat, points=48):
    x, y, z = position
    return curve(name, [(x + rx * math.cos(t * math.tau / points),
                         y + ry * math.sin(t * math.tau / points), z)
                        for t in range(points + 1)], radius, mat)


def text(name, body, position, size, mat, back=False):
    data = bpy.data.curves.new(name, "FONT")
    data.body = body
    data.size = size
    data.align_x = "CENTER"
    data.align_y = "CENTER"
    data.extrude = 0.00055
    data.bevel_depth = 0.00012
    data.bevel_resolution = 1
    data.resolution_u = 4
    font = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    if font.exists():
        data.font = bpy.data.fonts.load(str(font), check_existing=True)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = position
    # Text local X is screen-right, local Y is world-up, normal faces +/-X.
    orientation = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))) if back else Matrix(((0, 0, -1), (-1, 0, 0), (0, 1, 0)))
    obj.rotation_euler = orientation.to_euler()
    data.materials.append(MATERIALS[mat])
    return obj


def body_mesh(name, levels, mat, sides=32):
    # (height, x-centre, depth-radius, width-radius), with rounded cross sections.
    vertices = []
    for z, x, rx, ry in levels:
        for i in range(sides):
            a = math.tau * i / sides
            vertices.append((x + rx * math.cos(a), ry * math.sin(a), z))
    faces = [tuple(reversed(range(sides)))]
    for row in range(len(levels) - 1):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((row * sides + i, row * sides + j, (row + 1) * sides + j, (row + 1) * sides + i))
    faces.append(tuple((len(levels) - 1) * sides + i for i in range(sides)))
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return finish(obj, name, mat)


def build_head():
    x, z = 2.3, 1.74
    ellipsoid("head_shape", (x, 0, z), (0.096, 0.124, 0.135), "skin", 32, 20)

    def face_front(py, pz):
        # Use one continuous skin surface. The overlapping jaw used to create
        # an abrupt lighting seam around the mouth and lower cheeks.
        head_q = 1 - (py / 0.124) ** 2 - (pz / 0.135) ** 2
        return -0.096 * math.sqrt(head_q) if head_q >= 0 else -0.025

    for sign in (-1, 1):
        ellipsoid("ear", (x + 0.008, sign * 0.122, z - 0.001), (0.020, 0.014, 0.030), "skin")
        ellipsoid("ear_inner", (x - 0.001, sign * 0.131, z - 0.002), (0.009, 0.0025, 0.017), "skin_shadow", 16, 8)
        # The reference has simple dark eyes rather than projecting white eyeballs.
        py, pz = sign * 0.045, 0.026
        px = face_front(py, pz) - 0.0015
        ellipsoid("eye", (x + px, py, z + pz), (0.0027, 0.0065, 0.0105), "pupil", 20, 12)
        ellipsoid("eye_glint", (x + px - 0.0026, py - 0.001, z + pz + 0.003), (0.0006, 0.0013, 0.0015), "eye_white", 12, 8)
        eyebrow = []
        for i in range(9):
            t = i / 8
            by = sign * (0.027 + 0.035 * t)
            bz = 0.055 + 0.006 * math.sin(math.pi * t)
            eyebrow.append((x + face_front(by, bz) - 0.002, by, z + bz))
        curve("eyebrow", eyebrow, 0.0028, "eyebrow")
    ellipsoid("nose_tip", (x - 0.098, 0, z - 0.006), (0.0075, 0.014, 0.013), "skin")
    curve("nose_contour", [(x - 0.103, -0.008, z + 0.002),
                            (x - 0.106, -0.012, z - 0.009),
                            (x - 0.104, -0.004, z - 0.015),
                            (x - 0.101, 0.007, z - 0.013)], 0.0017, "skin_shadow")

    # The beard is a thin conforming patch, not a second jaw or cheek lobes.
    vertices, faces = [], []
    beard_rows, beard_cols = 12, 24
    for row in range(beard_rows + 1):
        t = row / beard_rows
        for column in range(beard_cols + 1):
            a = -1 + 2 * column / beard_cols
            top = -0.082 + 0.059 * abs(a) ** 1.2
            bottom = -0.127 + 0.012 * a * a
            pz = top * (1 - t) + bottom * t
            py = a * 0.089 * (1 - 0.28 * t)
            px = face_front(py, pz) - 0.0015
            vertices.append((x + px, py, z + pz))
    for row in range(beard_rows):
        for column in range(beard_cols):
            a = row * (beard_cols + 1) + column
            faces.append((a, a + 1, a + beard_cols + 2, a + beard_cols + 1))
    mesh = bpy.data.meshes.new("close_beard")
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("close_beard", mesh)
    bpy.context.collection.objects.link(obj)
    finish(obj, "close_beard", "hair")
    # A simple closed smile: one shallow ribbon and one matte brown material,
    # with no separate lip rims, tooth band, or mouth-interior layers.
    vertices, faces = [], []
    columns = 40
    for row in (-1, 1):
        for column in range(columns + 1):
            a = -1 + 2 * column / columns
            py = a * 0.044
            pz = -0.051 + 0.013 * a * a
            pz += row * 0.0015 * math.sqrt(max(0.0, 1 - a * a))
            vertices.append((x + face_front(py, pz) - 0.0018, py, z + pz))
    for column in range(columns):
        faces.append((column, column + 1, column + columns + 2, column + columns + 1))
    mesh = bpy.data.meshes.new("single_shade_smile")
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("single_shade_smile", mesh)
    bpy.context.collection.objects.link(obj)
    finish(obj, "single_shade_smile", "mouth")
    # Two short moustache wings belong under the nose. They are separated from
    # the upper lip by a visible strip of skin, never drawn across the teeth.
    for sign in (-1, 1):
        points = []
        for py, pz in ((0.002, -0.024), (0.012, -0.025), (0.022, -0.024), (0.031, -0.022)):
            py *= sign
            points.append((x + face_front(py, pz) - 0.0023, py, z + pz))
        curve("moustache_wing", points, 0.0025, "hair")
    # A close scalp cap has a high front hairline and a lower back hairline.
    # Every braid follows that scalp surface; no cylinders hang over the eyes.
    vertices, faces = [], []
    sides, rows = 40, 10
    for row in range(rows + 1):
        for i in range(sides):
            phi = math.tau * i / sides
            edge_z = 0.079 - 0.104 * (1 + math.cos(phi)) / 2
            theta = math.acos(edge_z / 0.139) * row / rows
            vertices.append((x + 0.099 * math.sin(theta) * math.cos(phi),
                             0.127 * math.sin(theta) * math.sin(phi),
                             z + 0.139 * math.cos(theta)))
    for row in range(rows):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((row * sides + i, row * sides + j, (row + 1) * sides + j, (row + 1) * sides + i))
    mesh = bpy.data.meshes.new("scalp")
    mesh.from_pydata(vertices, [], faces)
    obj = bpy.data.objects.new("scalp", mesh)
    bpy.context.collection.objects.link(obj)
    finish(obj, "scalp", "hair")
    for index in range(9):
        y = (index - 4) * 0.021
        points = []
        start_x = -0.099 * math.sqrt(max(0, 1 - (0.079 / 0.139) ** 2 - (y / 0.127) ** 2))
        end_x = 0.099 * math.sqrt(max(0, 1 - (y / 0.127) ** 2)) * 0.95
        for step in range(21):
            t = step / 20
            px = start_x * (1 - t) + end_x * t
            top = max(0, 1 - (px / 0.099) ** 2 - (y / 0.127) ** 2) ** 0.5
            points.append((x + px, y, z + 0.139 * top + 0.002))
        curve("cornrow", points, 0.0042, "hair_ridge")
        for step in range(3, 19, 2):
            center = points[step]
            ellipsoid("braid_link", center, (0.006, 0.0045, 0.003), "hair", 12, 6)
    def hanging_braid(name, points, radius=0.0052):
        curve(name, points, radius, "hair")
        for segment_index, (a, b) in enumerate(zip(points, points[1:])):
            a, b = Vector(a), Vector(b)
            steps = max(1, int((b - a).length / 0.012))
            for step in range(steps):
                center = a.lerp(b, (step + 0.5) / steps)
                link = ellipsoid("hanging_braid_link", center, (radius * 1.15, radius * 1.1, 0.007),
                                 "hair_ridge" if (step + segment_index) % 2 else "hair", 10, 6)
                link.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()

    for index in range(5):
        y = (index - 2) * 0.024
        hanging_braid("nape_braid", [(x + 0.089, y, z + 0.040),
                                      (x + 0.109, y + 0.004, z - 0.010),
                                      (x + 0.117, y + 0.008, z - 0.080),
                                      (x + 0.110, y + 0.012, z - 0.135)], 0.0048)
    # Longer side braids fall behind the ears and remain visible in a 3/4 view.
    # Their roots are on the side/back cap; the forehead stays completely clear.
    for sign in (-1, 1):
        for index in range(3):
            px = -0.006 + index * 0.033
            py = 0.122 - index * 0.007
            hanging_braid("side_braid", [(x + px, sign * py, z + 0.052),
                                          (x + px + 0.022, sign * (py + 0.010), z + 0.005),
                                          (x + px + 0.030, sign * (py + 0.018), z - 0.075),
                                          (x + px + 0.020, sign * (py + 0.014), z - 0.118 - index * 0.007)], 0.0052)


def build_torso():
    x = 2.3
    ellipsoid("neck", (x + 0.002, 0, 1.602), (0.066, 0.069, 0.081), "skin")
    body_mesh("jersey", [(0.91, x, 0.100, 0.166), (1.04, x, 0.107, 0.174),
                         (1.27, x, 0.119, 0.204), (1.46, x, 0.122, 0.218),
                         (1.555, x + 0.012, 0.087, 0.188)], "royal_blue")
    ring("waistband", (x, 0, 0.925), 0.103, 0.173, 0.010, "blue_shadow")
    ring("waist_piping", (x, 0, 0.943), 0.104, 0.175, 0.0035, "white")
    # A curved white U-neck and light armhole piping frame the jersey.
    curve("neck_piping", [(x - 0.075, -0.077, 1.553), (x - 0.108, -0.055, 1.520),
                           (x - 0.119, 0, 1.505), (x - 0.108, 0.055, 1.520),
                           (x - 0.075, 0.077, 1.553)], 0.005, "white")
    for sign in (-1, 1):
        curve("armhole_piping", [(x - 0.060, sign * 0.177, 1.550),
                                  (x - 0.103, sign * 0.194, 1.450),
                                  (x - 0.102, sign * 0.194, 1.340)], 0.004, "white")
        curve("jersey_side_seam", [(x + 0.005, sign * 0.176, 0.975),
                                   (x + 0.008, sign * 0.201, 1.220),
                                   (x + 0.010, sign * 0.214, 1.380)], 0.009, "white")
        # Shorts are part of the torso so the original six-root contract holds.
        segment("shorts_leg", (x, sign * 0.105, 0.71), (x, sign * 0.105, 0.94), 0.097, 0.106, "royal_blue", 28)
        ring("shorts_hem", (x, sign * 0.105, 0.725), 0.096, 0.096, 0.005, "white")
        curve("shorts_side", [(x, sign * 0.202, 0.735), (x, sign * 0.200, 0.900)], 0.008, "white")
    text("chest_wordmark", "NEW YORK", (x - 0.124, 0, 1.405), 0.059, "white")
    text("front_number", "11", (x - 0.124, 0, 1.210), 0.187, "white")
    text("back_name", "BRUNSON", (x + 0.123, 0, 1.425), 0.051, "white", back=True)
    text("back_number", "11", (x + 0.123, 0, 1.215), 0.187, "white", back=True)
    text("shorts_number", "11", (x - 0.101, -0.110, 0.830), 0.055, "white")
    # Hem folds read as fabric at normal viewing distances without texture files.
    for y in (-0.13, -0.065, 0.065, 0.13):
        curve("fabric_fold", [(x - 0.103, y, 0.965), (x - 0.112, y * 1.02, 1.045),
                               (x - 0.116, y * 1.01, 1.090)], 0.0018, "blue_highlight")


def build_arm(sign):
    x, y = 2.3, sign * 0.29
    # Bring the right palm to the existing fast-break ball anchor without
    # changing the figure root, ball spawn, or scripted shot path.
    hand_dx, hand_dz = (-0.070, 0.025) if sign == -1 else (0.0, 0.0)
    ellipsoid("deltoid", (x, sign * 0.259, 1.490), (0.080, 0.074, 0.100), "skin")
    segment("upper_arm", (x - 0.010, y, 1.270), (x, sign * 0.260, 1.505), 0.051, 0.065, "skin")
    ellipsoid("elbow", (x - 0.012, y, 1.270), (0.050, 0.051, 0.052), "skin")
    segment("forearm", (x - 0.008 + hand_dx, y, 1.060 + hand_dz), (x - 0.014, y, 1.270), 0.035, 0.048, "skin")
    # Pale wristband adds a readable break between the forearm and hand.
    segment("wristband", (x - 0.009 + hand_dx, y, 1.057 + hand_dz), (x - 0.009 + hand_dx, y, 1.095 + hand_dz), 0.036, 0.037, "white")
    ellipsoid("palm", (x - 0.008 + hand_dx, y, 1.026 + hand_dz), (0.025, 0.037, 0.040), "skin")
    for finger in range(4):
        fy = y + (finger - 1.5) * 0.013
        ellipsoid("finger", (x - 0.012 + hand_dx, fy, 0.994 + hand_dz + (0.002 if finger in (0, 3) else 0)),
                  (0.012, 0.0062, 0.014), "skin", 12, 8)
    ellipsoid("thumb", (x - 0.029 + hand_dx, y - sign * 0.033, 1.019 + hand_dz), (0.014, 0.014, 0.024), "skin", 16, 8)
    # A restrained elbow highlight prevents the arm from looking like one tube.
    ellipsoid("elbow_cap", (x + 0.028, y, 1.267), (0.019, 0.033, 0.034), "skin_shadow", 16, 10)


def build_leg(sign):
    x, y = 2.3, sign * 0.11
    segment("thigh", (x + 0.002, y, 0.495), (x, y, 0.780), 0.061, 0.075, "skin")
    ellipsoid("knee", (x - 0.010, y, 0.500), (0.065, 0.063, 0.066), "skin")
    segment("shin", (x, y, 0.155), (x + 0.008, y, 0.480), 0.035, 0.052, "skin")
    ellipsoid("calf", (x + 0.024, y, 0.345), (0.052, 0.049, 0.110), "skin")
    segment("sock", (x, y, 0.095), (x, y, 0.235), 0.040, 0.041, "sock")
    ring("sock_band", (x, y, 0.218), 0.041, 0.041, 0.004, "royal_blue")
    ring("sock_top", (x, y, 0.237), 0.041, 0.041, 0.003, "white")
    # Layered sneaker silhouette: toe/front extends toward -X.
    ellipsoid("outsole", (x - 0.045, y, 0.033), (0.137, 0.066, 0.026), "sole", 28, 12)
    ellipsoid("midsole", (x - 0.045, y, 0.047), (0.134, 0.065, 0.027), "white", 28, 12)
    ellipsoid("shoe_upper", (x - 0.035, y, 0.079), (0.120, 0.060, 0.046), "shoe", 28, 14)
    ellipsoid("heel_collar", (x + 0.025, y, 0.100), (0.050, 0.057, 0.048), "royal_blue")
    for i in range(5):
        px = x - 0.082 + i * 0.018
        curve("lace", [(px - 0.004, y - 0.027, 0.114), (px + 0.004, y + 0.027, 0.114)], 0.0023, "white")
    for outer in (-1, 1):
        curve("shoe_panel", [(x - 0.130, y + outer * 0.047, 0.070),
                              (x - 0.055, y + outer * 0.058, 0.073),
                              (x + 0.025, y + outer * 0.052, 0.082)], 0.003, "blue_highlight")


def build_part(name):
    """Build a part as local meshes around its original root pivot."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    setup_materials()
    if name == "brunson_head":
        build_head()
    elif name == "brunson_torso":
        build_torso()
    elif name.startswith("brunson_arm_"):
        build_arm(1 if name.endswith("_l") else -1)
    elif name.startswith("brunson_leg_"):
        build_leg(1 if name.endswith("_l") else -1)
    else:
        raise ValueError(f"unknown Brunson part: {name}")
    pivot = Vector(PIVOTS[name])
    for obj in list(bpy.context.scene.objects):
        obj.location -= pivot
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = "visuals"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.scene.cursor.location = (0, 0, 0)
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    return obj


def export_part(name, output):
    obj = build_part(name)
    filepath = output / f"{name}.usda"
    bpy.ops.wm.usd_export(
        filepath=str(filepath), selected_objects_only=True, export_animation=False,
        export_materials=True, generate_preview_surface=True, generate_materialx_network=False,
        export_meshes=True, export_lights=False, export_cameras=False,
        relative_paths=True, root_prim_path=f"/{name}", meters_per_unit=1.0,
        convert_scene_units="METERS",
    )
    stage = Usd.Stage.Open(str(filepath))
    root = stage.GetPrimAtPath(f"/{name}")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    proxy = UsdGeom.Cube.Define(stage, f"/{name}/collision_proxy")
    proxy.CreateSizeAttr(1.0)
    proxy.AddScaleOp().Set(Gf.Vec3f(*BOXES[name]))
    proxy.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    proxy.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())
    stage.GetRootLayer().Save()
    return {"file": filepath.name, "pivot": PIVOTS[name], "collision_size": BOXES[name],
            "vertices": len(obj.data.vertices), "polygons": len(obj.data.polygons)}


def generate(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0
    parts = {name: export_part(name, output) for name in PIVOTS}
    manifest = {
        "front_axis": "-X", "up_axis": "Z", "meters_per_unit": 1,
        "description": "Original procedural stylized Brunson athlete; six root-compatible parts.",
        "hand_contact_local": [0, 0, -0.30], "ball_radius_m": 0.119,
        "parts": parts,
    }
    (output / "brunson-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local/visual-upgrade/assets")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    generate(parser.parse_args(argv).output)


if __name__ == "__main__":
    main()
