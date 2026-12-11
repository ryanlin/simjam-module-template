#!/usr/bin/env python3
"""Generate an opt-in scene patch from a saved live config; never deploy it."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.basketball_scene import write_assets
from models.three_on_three import positions_at


def prepare(config, asset_base):
    if not asset_base or not (asset_base.startswith("/") or "://" in asset_base):
        raise ValueError("asset_base must be a simulator-readable absolute path or URL")
    result = copy.deepcopy(config)
    world = next(c for c in result["components"] if c["name"] == "sim-world")
    service = next(c for c in result["services"] if c["name"] == "simjam-test")
    props = world["attributes"]["props"]
    by_name = {p["name"]: p for p in props}
    if not {"brunson", "ball", "court"}.issubset(by_name):
        raise ValueError("the live fast-break court, Brunson and ball are required")
    hoop = service.get("attributes", {}).get("hoop", [2.2, 0, 3.05])
    positions = positions_at(0, hoop)
    for name, (position, orientation) in positions.items():
        if name in {"brunson", "ball"}:
            # Preserve approved assets, physics, and the existing package references.
            by_name[name]["position"] = position
            by_name[name]["orientation_wxyz"] = orientation
            continue
        prop = by_name.get(name)
        if prop is None:
            prop = {"name": name}
            props.append(prop)
        prop.update(type="usd", usd_path=asset_base.rstrip("/") +
                    ("/player-red.usda" if name.startswith("red") else "/player-blue.usda"),
                    position=position, orientation_wxyz=orientation, world_state=False)
    attrs = service.setdefault("attributes", {})
    # The two baseline rigs face half-court and add read latency without
    # covering this near-basket possession. Keep their components intact.
    selected = [c for c in attrs.get("cameras", []) if c["camera"] in {"wrist-cam", "sky-cam"}]
    if len(selected) == 2:
        attrs["cameras"] = selected
    attrs["play"] = "three_on_three"
    attrs["max_window_s"] = 40
    attrs["hoop"] = list(hoop)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--asset-base", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "local/three-on-three")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_assets(args.output / "assets")
    config = prepare(json.loads(args.config.read_text()), args.asset_base)
    (args.output / "machine-config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Draft only, not deployed: {args.output / 'machine-config.json'}")


if __name__ == "__main__":
    main()
