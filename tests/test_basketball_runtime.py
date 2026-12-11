"""Fake-world integration checks; no Viam connection or real wall sleeps."""

import asyncio
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.basketball_play import DURATION_S, frame_at
from models.basketball_runtime import play_scene, reset_scene


class FakeWorld:
    def __init__(self, times=(10, 11, 12, 13, 14, 15, 20), playing=None):
        self.times = iter(times)
        self.time = 0
        self.playing = playing
        self.commands = []

    async def do_command(self, command):
        self.commands.append(command)
        if command["command"] == "status":
            self.time = next(self.times, self.time)
            status = {"sim_time_s": self.time}
            if self.playing is not None:
                status["playing"] = self.playing
            return status
        return {}


async def yield_only(_delay):
    # Yielding lets wait_for's timer and cancellation run without a wall sleep.
    await asyncio.sleep(0)


class BasketballRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_reset_restores_all_props_repeatably(self):
        world = FakeWorld()
        await reset_scene(world)
        first = list(world.commands)
        await reset_scene(world)
        self.assertEqual(world.commands[len(first):], first)
        self.assertEqual(first[0], {"command": "reset"})
        self.assertEqual({c["prop"] for c in first[1:]}, set(frame_at(0).poses))
        for command in first[1:]:
            self.assertEqual(command["position"], list(frame_at(0).poses[command["prop"]].position))

    async def test_completes_using_simulator_time_and_clamps_final_frame(self):
        world = FakeWorld(times=(100, 101, 103, 130), playing=True)
        frames = []
        delays = []

        async def sleep(delay):
            delays.append(delay)
            await yield_only(delay)

        async def observe(t, frame):
            frames.append((t, frame))

        await play_scene(world, sleep=sleep, on_frame=observe)
        self.assertEqual([t for t, _ in frames], [0, 1, 3, DURATION_S])
        self.assertEqual(frames[-1][1], frame_at(DURATION_S))
        self.assertEqual(delays, [0.05] * 3)
        self.assertFalse(any(c["command"] in {"play", "pause"} for c in world.commands))
        for command in world.commands[-len(frame_at(0).poses):]:
            self.assertEqual(command["position"], list(frame_at(DURATION_S).poses[command["prop"]].position))

    async def test_same_time_is_not_applied_twice(self):
        world = FakeWorld(times=(0, 0, 1, 1, 11))
        frames = []

        async def observe(t, _frame):
            frames.append(t)

        await play_scene(world, sleep=yield_only, on_frame=observe)
        self.assertEqual(frames, [0, 1, DURATION_S])

    async def test_shorter_and_zero_duration(self):
        for duration in (0, 2.5):
            world = FakeWorld(times=(5, 20))
            await play_scene(world, sleep=yield_only, duration_s=duration)
            for command in world.commands[-len(frame_at(0).poses):]:
                self.assertEqual(command["position"], list(frame_at(duration).poses[command["prop"]].position))

    async def test_explicit_pause_fails_before_moving_props(self):
        world = FakeWorld(playing=False)
        with self.assertRaisesRegex(RuntimeError, "paused"):
            await play_scene(world, sleep=yield_only)
        self.assertEqual(world.commands, [{"command": "status"}])

    async def test_pause_during_playback_fails(self):
        world = FakeWorld()

        async def sleep(_delay):
            world.playing = False

        with self.assertRaisesRegex(RuntimeError, "paused"):
            await play_scene(world, sleep=sleep)

    async def test_backwards_clock_fails(self):
        world = FakeWorld(times=(100, 101, 99))
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            await play_scene(world, sleep=yield_only)

    async def test_nonfinite_and_invalid_clock_fail(self):
        for value in (float("nan"), float("inf"), None, True, "2.5"):
            with self.subTest(value=value):
                world = FakeWorld(times=(value,))
                with self.assertRaisesRegex(RuntimeError, "sim_time_s"):
                    await play_scene(world, sleep=yield_only)

    async def test_stalled_clock_is_bounded(self):
        world = FakeWorld(times=(0,))
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            await play_scene(world, sleep=yield_only, wall_timeout_s=0.005)

    async def test_hung_rpc_is_cancelled_on_timeout(self):
        cancelled = asyncio.Event()

        class HungWorld:
            async def do_command(self, command):
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            await play_scene(HungWorld(), wall_timeout_s=0.005)
        self.assertTrue(cancelled.is_set())

    async def test_callback_error_propagates_and_stops_playback(self):
        world = FakeWorld()

        async def observe(_t, _frame):
            raise ValueError("observer failed")

        with self.assertRaisesRegex(ValueError, "observer failed"):
            await play_scene(world, sleep=yield_only, on_frame=observe)
        self.assertEqual(len(world.commands), 1 + len(frame_at(0).poses))  # status plus one frame

    async def test_cancellation_propagates_and_leaves_no_running_loop(self):
        world = FakeWorld()
        entered_sleep = asyncio.Event()
        sleep_cancelled = asyncio.Event()

        async def sleep(_delay):
            entered_sleep.set()
            try:
                await asyncio.Event().wait()
            finally:
                sleep_cancelled.set()

        task = asyncio.create_task(play_scene(world, sleep=sleep))
        await entered_sleep.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(sleep_cancelled.is_set())
        count = len(world.commands)
        await asyncio.sleep(0)
        self.assertEqual(len(world.commands), count)

    async def test_invalid_options_fail_without_touching_world(self):
        for options in (
            {"rate_hz": 0}, {"rate_hz": float("nan")},
            {"duration_s": DURATION_S + 1}, {"duration_s": -1},
            {"wall_timeout_s": 0},
        ):
            world = FakeWorld()
            with self.assertRaises(ValueError):
                await play_scene(world, **options)
            self.assertEqual(world.commands, [])


if __name__ == "__main__":
    unittest.main()
