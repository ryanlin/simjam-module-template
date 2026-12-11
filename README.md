# Ball tracker: an arm that keeps a bouncing ball in view

A UR5e arm in Isaac Sim uses its wrist camera to follow an orange ball that bounces back and forth between two walls. The arm finds the ball in the camera image and turns to keep it centred. A run passes when the ball stays in the central part of the image for 5 seconds; the check uses the simulator's true ball position, so the arm cannot mark its own work.

- Simulator: Isaac Sim in the cloud
- Module: `hackathons:sim-lab-green`
- Team: Team Green ([@ryanlin](https://github.com/ryanlin), [@krizhan](https://github.com/krizhan))
- Video: none yet

## Run it

You need a Viam account and an organization you can create machines in. Nothing is installed on your computer. An Isaac Sim simulation runs on a Viam cloud GPU and is billed to your organization by the minute while it runs.

1. In the [Viam app](https://app.viam.com), create a machine. If a setup wizard opens, close it; don't start the simulation yet.
2. On the machine's CONFIGURE tab, switch to JSON mode, replace the contents with [`machine-configs/isaac.json`](machine-configs/isaac.json), and click Save.
3. In the "Set up your machine" banner, click Simulate, read the notes about usage, and click Start simulation. Most simulations are ready in a few minutes; when GPUs are busy it can take 10 to 20.
4. Open the LOGS tab and wait for Isaac Sim to boot. `Waiting for resource to complete (re)configuration` warnings for `sim-world` are normal while it does. The scene is ready when the `scene-cam` card on the CONTROL tab shows the arm, two white walls and a bouncing orange ball, on a basketball court. The first boot can take several minutes; later restarts take about 90 seconds.

The config loads the ball and the court from this repository by URL, so the machine needs no files from you.

Stop the simulation from the machine's page when you're done. It also stops by itself after 60 minutes without arm movement.

## Run the task

Send these to the `simjam-test` service: on the CONFIGURE or CONTROL tab, open its card and use the DoCommand box. Watch `scene-cam` and `wrist-cam` while it runs.

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true}` |
| `{"command": "run"}` | `{"passed": true or false, "summary": "...", "metrics": {...}}` |
| `{"command": "status"}` | The last `run` result |
| `{"command": "detect"}` | Where the ball is in the wrist camera image right now. Moves nothing. |

`reset` sends the arm to its home pose and the ball back to its start, launched the same way every time. Send it before each `run`.

`run` takes about 7 seconds and does this:

1. **Lock on.** The arm follows the ball until it has been in the central region of the wrist image for 3 checks in a row. It has 3 seconds of simulator time to do so.
2. **Score.** For the next 5 seconds of simulator time it keeps following. About 7 times a second it asks the simulator where the ball really is, and works out whether that point lands in the central 80% of the wrist image.
3. **Decide.** It passes if the ball was in that region for at least 90% of the checks and was never outside it for more than 0.5 seconds in a row.

A passing result from our machine, on version `0.0.1`:

```json
{
  "passed": true,
  "summary": "tracked ball for 5.0 s: 97% in frame, longest gap 0.0 s",
  "metrics": {
    "in_frame_pct": 97.2,
    "longest_gap_s": 0,
    "mean_pixel_error": 120.4,
    "samples": 36,
    "acquire_s": 0.8,
    "loop_hz": 7.1,
    "run_time_s": 6.25
  }
}
```

| Metric | Meaning |
| --- | --- |
| `in_frame_pct` | Share of checks with the ball in the central region |
| `longest_gap_s` | Longest stretch outside the region, in simulator seconds |
| `mean_pixel_error` | Average distance of the ball from the image centre, in pixels (the image is 640x480) |
| `samples` | Number of checks in the 5 seconds. Fewer than 25 fails. |
| `acquire_s` | Simulator seconds it took to lock on |
| `loop_hz` | Control loop rate |
| `run_time_s` | Wall-clock time of the whole run |

### See it fail

The ball's path is wider than the camera's view, so an arm that doesn't move loses it. In the `simjam-test` service's attributes, add `"track": false`, save, then send `reset` and `run`. The arm stays at home and the run fails with a summary such as `lost the ball: 62% in frame (need 90%)`. Remove the attribute to track again.

The other ways a run fails, each with its own summary:

| Summary starts with | Cause |
| --- | --- |
| `never found the ball within 3.0 s` | The camera never saw anything ball-coloured |
| `saw the ball but could not lock on within 3.0 s` | It was seen but never held in the central region |
| `lost the ball: N% in frame` | Under 90% of checks were in the region |
| `lost the ball for N s in a row` | One gap was longer than 0.5 s |
| `not enough samples` | The loop ran too slowly to judge |
| `run_task raised ...` | An error, for example a component that isn't ready |

### Service attributes

All are optional.

| Attribute | Default | Meaning |
| --- | --- | --- |
| `world` | `sim-world` | The Isaac world component |
| `arm` | `pick-arm` | The arm |
| `camera` | `wrist-cam` | The wrist camera |
| `ball` | `ball` | The ball prop's name in the world |
| `track` | `true` | `false` leaves the arm still |
| `region_fraction` | `0.8` | Central share of the image that counts as in frame |
| `min_fraction` | `0.9` | Share of checks that must be in it |
| `max_gap_s` | `0.5` | Longest allowed stretch outside it |
| `window_s` | `5.0` | Scored simulator seconds |
| `acquire_s` | `3.0` | Simulator seconds allowed to lock on |

### Cameras

The scene is a regulation NBA court with a regulation-size ball. The tracking arm stands behind the baseline like a baseline camera, the ball bounces in the paint in front of it, and the basket is overhead. Four more UR5e arms stand around the court, off the playing area, each carrying a wrist camera. Only `wrist-cam` is used by the task; the rest are for watching and for your own vision work.

| Camera | On | What it shows |
| --- | --- | --- |
| `wrist-cam` | `pick-arm` | The tracking arm's view. This is the one the task uses. |
| `scene-cam` | nothing: a fixed camera | From behind the tracking arm, over its shoulder |
| `sky-cam` | `sky-arm`, on a 4 m tower behind the baseline | Looking down on the ball's lane. Nothing ever hides the ball from it. |
| `broadcast-cam` | `broadcast-arm`, on a 4.5 m tower at the sideline | The whole scene from the side: arms, ball, figure and basket. Use this one for video. A wall hides the ball for part of each sweep. |
| `baseline-cam-left`, `baseline-cam-right` | `baseline-arm-left`, `baseline-arm-right`, on 1 m stands either side of the tracking arm | Looking down into the lane from each side. Between them they see all of the ball's path. |

The added cameras are colour only (no depth), and a camera that nobody has read for 2 seconds stops rendering (`camera_idle_sec` on `sim-world`). Together that keeps them from slowing the task: with all six streams open the simulator runs at about 0.4x real time and `run` still passes, because it is scored in simulator time.

## What can go wrong

- **`run` returns `run_task raised ...` right after starting the simulation.** Isaac Sim is still booting. Wait until `scene-cam` shows the scene, then `reset` and `run`.
- **`Component "sim-world" not found`, or cameras show nothing.** The Isaac module is restarting. It does that after any change to `sim-world`'s attributes, and it takes about 90 seconds.
- **You changed the ball or walls and nothing happened.** On the pinned Isaac module version (`0.0.7-rc6`), changes to `sim-world` apply only after restarting the module: `viam module restart --part-id <part-id> --id viam-labs:isaac-sim`.
- **A config save in the middle of a run.** Saving resets the scene and the run fails. Send `reset` and `run` again.
- **The machine went offline.** The simulation stopped after 60 idle minutes. Restart it from the machine's page.
- **`never found the ball`.** Check `wrist-cam`: if the ball isn't bouncing, send `reset`. If the ball's colour or the lighting was changed, `{"command": "detect"}` shows whether the detector still sees it.
- **Passes sometimes, fails sometimes.** The margin is a few checks. A slow simulator lowers the loop rate; `loop_hz` below about 5 is the sign.

## How it works

| File | What it does |
| --- | --- |
| [`src/models/simjam_test.py`](src/models/simjam_test.py) | The service: `reset`, `run_task`, and the commands above |
| [`src/models/detect.py`](src/models/detect.py) | Finds the ball in a camera image by colour |
| [`src/models/track.py`](src/models/track.py) | Turns ball sightings into joint targets. The arm acts as a pan-tilt head: the base joint pans, a wrist joint tilts. |
| [`src/models/camera_pose.py`](src/models/camera_pose.py) | Converts the ball's true position into the camera's frame, for scoring |
| [`src/models/scoring.py`](src/models/scoring.py) | Pass or fail and the metrics, from the list of checks |

To build on it: change what is tracked by swapping the detector, change how it is tracked in `track.py`, or change the pass rule with the service attributes. [`AGENTS.md`](AGENTS.md) has the scene's measurements and what we learned about the Isaac module.

## Assets

| Asset | Source | License |
| --- | --- | --- |
| [`assets/ball.usda`](assets/ball.usda) | Written by hand for this entry: a sphere the size and weight of a regulation basketball (radius 0.119 m, 0.62 kg) with a physics material (restitution 1.0, no friction) and a sideways launch velocity | Apache-2.0, with this repository |
| UR5e arm | Bundled with the `viam-labs:isaac-sim` module | See that module |
| [`assets/court.usda`](assets/court.usda) | Generated by [`scripts/make_court.py`](scripts/make_court.py) from the NBA's regulation dimensions: floor markings, two baskets and their supports. Scenery only: no colliders, so the ball bounces on the ground plane as before. | Apache-2.0, with this repository |
| Walls, figure, camera stands and towers | Cube props defined in the machine config | |

The machine config loads `ball.usda` and `court.usda` from this repository by URL, each pinned to a commit, so there is nothing to download. To change the court, edit the dimensions or colours in `scripts/make_court.py`, run it, commit, and point the `court` prop's `usd_path` at the new commit. Keep its colours away from orange: the ball is found by colour.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Set up | `./setup.sh`, then `venv/bin/pip install -r requirements-dev.txt` |
| Run the tests | `venv/bin/python -m pytest` |
| Regenerate the court | `venv/bin/python scripts/make_court.py` |
| Try the task from a laptop | `venv/bin/python scripts/track_live.py` (see the script for the environment variables it needs) |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Publish a version | `viam module build start --version <version> --from-source --wait` |
| Update registry metadata | `viam module update` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
