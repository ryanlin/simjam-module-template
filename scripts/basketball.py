#!/usr/bin/env python3
"""Prepare/rehearse the basketball scene locally. Never connects to Viam."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.basketball_demo import rehearse
from models.basketball_scene import build_config, write_assets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="generate original USD assets, local configs and an offline browser preview")
    prepare.add_argument("--output", type=Path, default=ROOT / "local" / "basketball")
    prepare.add_argument("--asset-base", help="asset directory/URI readable by a FUTURE Isaac host; default is the local generated assets directory")
    demo = commands.add_parser("demo", help="run the mathematical camera rehearsal without Isaac or Viam")
    demo.add_argument("--no-track", action="store_true", help="hold camera still to demonstrate a failing run")
    args = parser.parse_args()

    if args.command == "demo":
        result = rehearse(track=not args.no_track)
        print(json.dumps({"mode": result["mode"], "track": result["track"], **result["result"]}, indent=2))
        return 0

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    assets = write_assets(output / "assets")
    base = args.asset_base or str(output / "assets")
    scene = build_config(base)
    (output / "machine-config.json").write_text(json.dumps(scene, indent=2) + "\n")
    # A registry service is deliberately omitted: this local prototype has not
    # been published, and its robot camera controller is not calibrated.
    traces = {"tracking": rehearse(track=True), "frozen": rehearse(track=False)}
    (output / "rehearsal.json").write_text(json.dumps(traces, indent=2) + "\n")
    template = (ROOT / "preview" / "basketball.html").read_text()
    (output / "preview.html").write_text(template.replace("/* REHEARSAL_DATA */ null", json.dumps(traces)))
    print(f"Generated {len(set(assets.values()))} original USDA assets: {output / 'assets'}")
    print(f"Isaac scene config (not deployed): {output / 'machine-config.json'}")
    print(f"Open the offline preview: {output / 'preview.html'}")
    print("No Viam connection, configuration change, upload, or release was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
