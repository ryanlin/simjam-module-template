#!/usr/bin/env python3
"""Assemble the new visuals and write a local scene draft without contacting Viam.

Generate the Brunson and basketball assets first. This copies their complete
asset bundle into local/visual-upgrade/bundle and writes machine-config.json.
The draft starts from isaac-bounce.json, the archived six-part scene; it does
not replace the one-piece fast-break scene in isaac.json. The default config
uses laptop paths for local review. After the bundle has
been published, --asset-base can generate a separate config using its public
URL or its directory on the simulator host. This script never applies it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
PARTS = (
    "brunson_leg_l", "brunson_leg_r", "brunson_torso",
    "brunson_arm_l", "brunson_arm_r", "brunson_head",
)


def prepare(parts: Path, ball: Path, output: Path, asset_base: str | None = None) -> dict:
    parts, ball, output = parts.resolve(), ball.resolve(), output.resolve()
    bundle = output / "bundle"
    if bundle == parts or bundle.is_relative_to(parts):
        raise ValueError("the output bundle must not be inside the source body-part directory")
    for name in PARTS:
        if not (parts / f"{name}.usda").is_file():
            raise ValueError(f"missing body asset: {parts / (name + '.usda')}")
    if not ball.is_file():
        raise ValueError(f"missing ball asset: {ball}")

    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(parts, bundle, dirs_exist_ok=True)
    shutil.copy2(ball, bundle / "ball.usda")
    textures = ball.parent / "ball_textures"
    if textures.is_dir():
        shutil.copytree(textures, bundle / "ball_textures", dirs_exist_ok=True)

    config = json.loads((ROOT / "machine-configs" / "isaac-bounce.json").read_text())
    world = next(component for component in config["components"] if component["name"] == "sim-world")
    props = {prop["name"]: prop for prop in world["attributes"]["props"]}
    base = asset_base.rstrip("/") if asset_base else str(bundle)
    preserved = {}
    for name in PARTS:
        prop = props[name]
        preserved[name] = {key: value for key, value in prop.items() if key in ("position", "orientation_wxyz")}
        for key in ("size", "scale", "color"):
            prop.pop(key, None)
        prop.update(type="usd", usd_path=f"{base}/{name}.usda", fixed=True)
    props["ball"]["usd_path"] = f"{base}/ball.usda"
    config_path = output / "machine-config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    files = {
        str(path.relative_to(bundle)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(bundle.rglob("*")) if path.is_file()
    }
    archive = shutil.make_archive(str(output / "visual-assets"), "zip", root_dir=bundle)
    manifest = {
        "local_only": asset_base is None,
        "config": str(config_path),
        "bundle": str(bundle),
        "archive": archive,
        "asset_base": base,
        "preserved_body_transforms": preserved,
        "files_sha256": files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", type=Path, default=ROOT / "local" / "visual-upgrade" / "assets")
    parser.add_argument("--ball", type=Path, default=ROOT / "local" / "visual-upgrade" / "assets" / "ball.usda")
    parser.add_argument("--output", type=Path, default=ROOT / "local" / "visual-upgrade")
    parser.add_argument("--asset-base", help="published bundle URL or simulator-host path; omitted for local review")
    args = parser.parse_args()
    try:
        manifest = prepare(args.parts, args.ball, args.output, args.asset_base)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
