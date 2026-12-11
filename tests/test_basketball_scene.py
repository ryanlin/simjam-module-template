"""Local scene-assembly checks; these do not establish Isaac runtime support."""

import json
from pathlib import Path
import tempfile
import unittest

from models.basketball_play import OFFENSE, DEFENSE, frame_at
from models.basketball_scene import ASSET_FILES, build_config, write_assets


class BasketballSceneTests(unittest.TestCase):
    def test_write_self_contained_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_assets(Path(directory))
            self.assertEqual(set(paths), set(OFFENSE + DEFENSE) | {"court", "basketball"})
            for name, path in paths.items():
                self.assertEqual(path.name, ASSET_FILES[name])
                text = path.read_text()
                self.assertTrue(text.startswith("#usda 1.0"))
                self.assertIn('defaultPrim = "Asset"', text)
                self.assertIn('metersPerUnit = 1', text)
                self.assertIn('upAxis = "Z"', text)
                self.assertNotIn("references", text)
                self.assertNotIn("RigidBodyAPI", text)
            self.assertIn('def Sphere "Head"', paths["player-a"].read_text())
            self.assertIn('def Mesh "Rim"', paths["court"].read_text())

    def test_world_and_cameras(self):
        config = build_config("/tmp/basketball/assets")
        by_name = {item["name"]: item for item in config["components"]}
        self.assertEqual(len([c for c in config["components"] if c["model"].endswith(":world")]), 1)
        self.assertEqual(by_name["wrist-cam"]["frame"]["parent"], "camera-arm")
        self.assertEqual(by_name["wrist-cam"]["attributes"]["parent_prim"],
                         "/World/camera_arm/wrist_3_link")
        self.assertEqual(by_name["scene-cam"]["attributes"]["target"], [2.2, 0, 0.8])
        self.assertEqual(config["services"], [])
        self.assertEqual(len(config["modules"]), 1)
        json.dumps(config, allow_nan=False)

    def test_spawns_match_reset(self):
        config = build_config("/tmp/assets/")
        props = config["components"][0]["attributes"]["props"]
        by_name = {prop["name"]: prop for prop in props}
        self.assertEqual(set(by_name), set(OFFENSE + DEFENSE) | {"court", "basketball"})
        for name, pose in frame_at(0).poses.items():
            self.assertEqual(by_name[name]["position"], list(pose.position))
            self.assertEqual(by_name[name]["orientation_wxyz"], list(pose.orientation_wxyz))

    def test_hosted_paths_remain_scene_only(self):
        config = build_config("https://example.test/assets/")
        for prop in config["components"][0]["attributes"]["props"]:
            self.assertEqual(prop["usd_path"], "https://example.test/assets/" + ASSET_FILES[prop["name"]])
        self.assertEqual(len(config["modules"]), 1)
        self.assertEqual(config["modules"][0]["module_id"], "viam-labs:isaac-sim")
        self.assertEqual(config["services"], [])

    def test_team_jerseys_share_correct_assets(self):
        config = build_config("/tmp/assets")
        props = {p["name"]: p for p in config["components"][0]["attributes"]["props"]}
        for name in OFFENSE:
            self.assertTrue(props[name]["usd_path"].endswith("brunson-blue.usda" if name == "player-b" else "player-blue.usda"))
        for name in DEFENSE:
            self.assertTrue(props[name]["usd_path"].endswith("player-red.usda"))
        with tempfile.TemporaryDirectory() as directory:
            paths = write_assets(Path(directory))
            self.assertNotEqual(paths[OFFENSE[0]].read_text(), paths[DEFENSE[0]].read_text())

    def test_invalid_paths(self):
        for path in ("", "relative/assets"):
            with self.assertRaises(ValueError):
                build_config(path)


if __name__ == "__main__":
    unittest.main()
