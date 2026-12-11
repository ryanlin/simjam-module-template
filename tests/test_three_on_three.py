import asyncio
import copy
import importlib.util
from pathlib import Path
import unittest

from models.three_on_three import ThreeOnThree, positions_at
from models.basketball_play import DURATION_S, SHOT_END_S, SHOT_START_S

spec = importlib.util.spec_from_file_location("prepare_three", Path(__file__).resolve().parents[1] / "scripts/prepare_three_on_three.py")
prepare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_module)


class World:
    def __init__(self, times):
        self.times = iter(times)
        self.last = 0
        self.commands = []

    async def do_command(self, c):
        self.commands.append(c)
        if c["command"] == "status":
            self.last = next(self.times, self.last)
            return {"sim_time": self.last, "playing": True}
        return {}


async def yield_only(_):
    await asyncio.sleep(0)


class ProductionTests(unittest.IsolatedAsyncioTestCase):
    def test_live_rim_and_hand_alignment(self):
        for actual, expected in zip(positions_at(SHOT_END_S)["ball"][0], [2.2, 0, 3.05]):
            self.assertAlmostEqual(actual, expected)
        poses = positions_at(0)
        for actual, expected in zip(poses["ball"][0],
                                    [poses["blue-1"][0][0] - .22, poses["blue-1"][0][1] - .29, 1.05]):
            self.assertAlmostEqual(actual, expected)
        self.assertGreater(poses["blue-1"][0][0], 8.0)
        self.assertAlmostEqual(positions_at(DURATION_S)["ball"][0][2], .12)

    def test_live_config_preserves_other_resources(self):
        original = {"components": [{"name": "sim-world", "attributes": {"lighting": "unchanged", "props": [
            {"name": "court", "usd_path": "court-existing"},
            {"name": "brunson", "usd_path": "approved-brunson"},
            {"name": "ball", "usd_path": "approved-ball"}]}}, {"name": "sky-cam", "attributes": {"width": 1280}}],
            "services": [{"name": "simjam-test", "attributes": {"play": "fast_break", "cameras": [{"camera": "sky-cam"}]}}],
            "modules": [{"name": "keep"}], "packages": [{"name": "approved"}]}
        before = copy.deepcopy(original)
        result = prepare_module.prepare(original, "https://assets.test")
        self.assertEqual(original, before)
        self.assertEqual(result["components"][1], original["components"][1])
        self.assertEqual(result["modules"], original["modules"])
        self.assertEqual(result["packages"], original["packages"])
        props = {p["name"]: p for p in result["components"][0]["attributes"]["props"]}
        self.assertEqual(props["brunson"]["usd_path"], "approved-brunson")
        self.assertEqual(props["ball"]["usd_path"], "approved-ball")
        self.assertEqual(sum(p.get("usd_path", "").endswith("player-red.usda") for p in props.values()), 3)
        self.assertEqual(result["services"][0]["attributes"]["play"], "three_on_three")
        self.assertEqual(result["services"][0]["attributes"]["cameras"], before["services"][0]["attributes"]["cameras"])

    async def test_large_clock_jumps_still_apply_rim_and_reset(self):
        world = World([0, 100])
        play = ThreeOnThree(world, sleep=yield_only)
        result = await play.run()
        self.assertTrue(result["scored"])
        ball_commands = [c for c in world.commands if c.get("prop") == "ball"]
        self.assertIn(positions_at(SHOT_END_S)["ball"][0], [c["position"] for c in ball_commands])
        await play.hold()
        self.assertEqual(world.commands[-7:][0]["position"], positions_at(0)["blue-1"][0])

    async def test_backwards_clock_fails(self):
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            await ThreeOnThree(World([5, 4]), sleep=yield_only).run()

    async def test_pose_failure_cancels_and_joins_other_commands(self):
        active = set()
        class FailingWorld:
            async def do_command(self, c):
                name = c["prop"]
                if name == "blue-1":
                    raise RuntimeError("pose failed")
                active.add(name)
                try:
                    await asyncio.Event().wait()
                finally:
                    active.remove(name)
        with self.assertRaisesRegex(RuntimeError, "pose failed"):
            await ThreeOnThree(FailingWorld()).hold()
        self.assertEqual(active, set())

    async def test_cancellation_joins_in_flight_poses(self):
        entered = asyncio.Event()
        active = set()
        class WaitingWorld:
            async def do_command(self, c):
                active.add(c["prop"])
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    active.remove(c["prop"])
        task = asyncio.create_task(ThreeOnThree(WaitingWorld()).hold())
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(active, set())
