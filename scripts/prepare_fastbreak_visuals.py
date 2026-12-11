#!/usr/bin/env python3
"""Package approved visuals while preserving the current fast-break physics.

Run after make_ball.py and make_brunson.py. No Viam calls or config writes to
the live machine are made. --config can point at a fresh saved machine config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.brunson import FB_HAND_OFFSET_M, PARTS

MAPS = ("basketball_albedo.png", "basketball_normal.png", "basketball_roughness.png")


def physics_attributes(prim):
    return {
        attr.GetName(): attr.Get()
        for attr in prim.GetAttributes()
        if attr.GetName().startswith(("physics:", "physxRigidBody:"))
    }


def prepare(parts: Path, config_path: Path, output: Path) -> dict:
    parts, output = parts.resolve(), output.resolve()
    required = [parts / f"{name}.usda" for name in PARTS]
    required += [parts / "ball.usda", parts / "brunson-manifest.json"]
    required += [parts / "ball_textures" / name for name in MAPS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError("missing required visual assets: " + ", ".join(missing))
    bundle = output / "bundle"
    if output == parts or output.is_relative_to(parts) or parts.is_relative_to(output):
        raise ValueError("output and source asset directories must be separate")
    if output.exists():
        raise ValueError(f"use a fresh output directory, already exists: {output}")
    config = json.loads(config_path.read_text())
    world = next(c for c in config["components"] if c["name"] == "sim-world")
    props = {p["name"]: p for p in world["attributes"]["props"]}
    if "brunson" not in props or "ball" not in props:
        raise ValueError("config must contain the one-piece brunson and ball props")
    bundle.mkdir(parents=True)

    # Retain the authoritative body's root, mass, inertia and launch settings.
    source = Usd.Stage.Open(str(ROOT / "assets" / "brunson.usda"))
    source.GetRootLayer().Export(str(bundle / "brunson.usda"))
    body = Usd.Stage.Open(str(bundle / "brunson.usda"))
    root = body.GetDefaultPrim()
    pivots = {}
    for name in PARTS:
        old = body.GetPrimAtPath(f"{root.GetPath()}/{name.removeprefix('brunson_')}")
        if not old:
            raise ValueError(f"body template is missing the pivot for {name}")
        pivots[name] = UsdGeom.Xformable(old).GetLocalTransformation().ExtractTranslation()
    for child in list(root.GetChildren()):
        body.RemovePrim(child.GetPath())
    for name in PARTS:
        path = root.GetPath().AppendChild(name)
        prim = body.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(str(parts / f"{name}.usda"))
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(pivots[name]))
        body.OverridePrim(path.AppendChild("collision_proxy")).SetActive(False)
    if physics_attributes(root) != physics_attributes(source.GetDefaultPrim()):
        raise ValueError("body root physics changed during assembly")
    if any(p.HasAPI(UsdPhysics.CollisionAPI) for p in body.Traverse()):
        raise ValueError("the fast-break figure must have no colliders")
    if sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in body.Traverse()) != 1:
        raise ValueError("the figure must contain exactly one rigid body")
    # Flatten part references so the deployed body is one self-contained file.
    body.Flatten().Export(str(bundle / "brunson-flat.usda"))
    body = None
    (bundle / "brunson-flat.usda").replace(bundle / "brunson.usda")

    # Only the render mesh/material change; retain fast-break gravity and velocity.
    source_ball = Usd.Stage.Open(str(ROOT / "assets" / "fastbreak_ball.usda"))
    source_ball.GetRootLayer().Export(str(bundle / "fastbreak_ball.usda"))
    ball = Usd.Stage.Open(str(bundle / "fastbreak_ball.usda"))
    visuals = Usd.Stage.Open(str(parts / "ball.usda"))
    for name in ("leather", "orange"):
        if not Sdf.CopySpec(visuals.GetRootLayer(), f"/ball/{name}", ball.GetRootLayer(), f"/ball/{name}"):
            raise ValueError(f"could not copy basketball visual {name}")
    UsdGeom.Imageable(ball.GetPrimAtPath("/ball/geom")).MakeInvisible()
    if physics_attributes(ball.GetDefaultPrim()) != physics_attributes(source_ball.GetDefaultPrim()):
        raise ValueError("ball root physics changed during assembly")
    if sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in ball.Traverse()) != 1:
        raise ValueError("the ball must retain its single sphere collider")
    ball.GetRootLayer().Save()
    shutil.copytree(parts / "ball_textures", bundle / "ball_textures")
    for stage in (Usd.Stage.Open(str(bundle / "brunson.usda")), ball):
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    value = attr.Get()
                    if value and value.path and not value.resolvedPath:
                        raise ValueError(f"unresolved dependency: {value.path}")

    old_paths = {name: props[name]["usd_path"] for name in ("brunson", "ball")}
    props["brunson"]["usd_path"] = str(bundle / "brunson.usda")
    props["ball"]["usd_path"] = str(bundle / "fastbreak_ball.usda")
    (output / "machine-config.json").write_text(json.dumps(config, indent=2) + "\n")
    hashes = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(bundle.rglob("*")) if p.is_file()}
    archive = output / "visual-assets.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(bundle)))
    manifest = {"local_only": True, "config_source": str(config_path.resolve()),
                "previous_asset_paths": old_paths, "files_sha256": hashes,
                "archive": str(archive), "hand_offset_m": list(FB_HAND_OFFSET_M),
                "figure_rigid_bodies": 1, "figure_colliders": 0,
                "ball_colliders": 1, "launch_velocity": [-3, 0, 0]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, default=ROOT / "local/visual-upgrade/assets")
    parser.add_argument("--config", type=Path, default=ROOT / "machine-configs/isaac.json")
    parser.add_argument("--output", type=Path, default=ROOT / "local/visual-upgrade/fastbreak")
    args = parser.parse_args()
    try:
        result = prepare(args.parts, args.config, args.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
