# Fast break: robot camera arms follow the ball to the basket

On a regulation basketball court in Isaac Sim, a blocky Jalen Brunson dribbles the ball from centre court to the basket, gathers it, jumps and puts it through the rim. Four UR5e arms carry cameras: one at court level behind the baseline, one on a tower above it, and one on a stand at each sideline, in front of the crowd. Each finds the ball in its own image and turns to follow it, and the "active" camera changes when the one in use loses the ball. A run passes when the active camera kept the ball in the central part of its image through the play and he scored. The check uses the simulator's true ball position, so the cameras cannot mark their own work.

- Simulator: Isaac Sim in the cloud
- Module: `hackathons:sim-lab-green` (version `0.0.6`; the dribble is on `main` and goes out with the next release, until then he carries the ball)
- Team: Team Green ([@ryanlin](https://github.com/ryanlin), [@krizhan](https://github.com/krizhan), [@RaufBairamov97](https://github.com/RaufBairamov97))
- Video: none yet

## Run it

You need a Viam account and an organization you can create machines in. Nothing is installed on your computer. An Isaac Sim simulation runs on a Viam cloud GPU and is billed to your organization by the minute while it runs.

1. In the [Viam app](https://app.viam.com), create a machine. If a setup wizard opens, close it; don't start the simulation yet.
2. On the machine's CONFIGURE tab, switch to JSON mode, replace the contents with [`machine-configs/isaac.json`](machine-configs/isaac.json), and click Save.
3. In the "Set up your machine" banner, click Simulate, read the notes about usage, and click Start simulation. Most simulations are ready in a few minutes; when GPUs are busy it can take 10 to 20.
4. Open the LOGS tab and wait for Isaac Sim to boot. `Waiting for resource to complete (re)configuration` warnings for `sim-world` are normal while it does. The scene is ready when the `broadcast-cam` card on the CONTROL tab shows the court, the basket, the stands with their crowd, and the figure standing at centre court with the ball. The first boot can take several minutes; later restarts take about a minute.

The config loads the court, the stands, the figure and the ball from this repository by URL, so the machine needs no files from you.

Stop the simulation from the machine's page when you're done. It also stops by itself after 60 minutes without arm movement.

## Run the task

Send these to the `simjam-test` service: on the CONFIGURE or CONTROL tab, open its card and use the DoCommand box. `reset` and `run` are all you need. Watch the `director-cam` card while it runs (see [Watch it](#watch-it-the-director-camera) below).

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true}` |
| `{"command": "run"}` | `{"passed": true or false, "summary": "...", "metrics": {...}}` |
| `{"command": "status"}` | The last `run` result |
| `{"command": "fast_break"}` | Runs the play alone, with no cameras following and no score |
| `{"command": "detect"}` | Where the ball is in the court-level camera's image right now. Moves nothing. |

`reset` puts the figure and the ball back at centre court and sends every arm home. Nothing moves until `run`. Send it before each `run`. After a `run` the figure and ball go back to centre court by themselves a moment later, but only `reset` sends the arms home.

### Watch it: the director camera

`director-cam` is one camera card that always shows the camera that has the ball. You don't pick a camera; it cuts between them by itself.

1. On the CONTROL tab, open the `director-cam` card and turn on its live view. Close the other camera cards: every open camera stream slows the run.
2. Send `reset` to `simjam-test`. The card shows the court-level camera, `wrist-cam`, looking up the court at the figure. The name of the camera being shown is written in the top-left corner of the picture.
3. Send `run`. The picture follows the ball down the court. When the camera being shown has not seen the ball for 0.4 seconds and another camera still sees it, the picture cuts to that camera and the name in the corner changes. That is the same switch the run reports as `switches` and `active_camera`.
4. After the run the card stays on the last camera until the next `reset`.

During a run the card updates about twice a second, because it shows the pictures the run itself is reading; watching it costs the run nothing. To ask which camera is on, send `{"command": "showing"}` to `director-cam`.

To watch the whole play from one fixed viewpoint instead, open `broadcast-cam` (from the side) or `scene-cam` (the whole court).

### What `run` does

`run` takes 10 to 15 seconds and does this:

1. **Launch.** The figure starts running toward the basket at 3 m/s with the ball by his hand.
2. **Lock on.** All four cameras look for the ball and turn toward it. Scoring starts once the active camera has had the ball in the central 80% of its image for 3 checks in a row. It has 8 seconds of simulator time to do so.
3. **Follow the play.** He stops 1.3 m short of the hoop, jumps 0.9 m, and the ball leaves his hand at the top, goes up over the rim, down through it, and drops to the floor. About twice a second the run asks the simulator where the ball really is and works out whether that point is in the central 80% of the active camera's image.
4. **Switch.** When the active camera has not seen the ball for 0.4 seconds, the active camera becomes another one that sees the ball now, the one in which the ball is largest. In practice the court-level camera loses the ball as it goes up to the rim, and the tower camera or a sideline camera takes over.
5. **Decide.** It passes if the ball was in the region for at least 70% of the checks, was never outside it for more than 1.2 seconds in a row, and he scored.

A passing result from our machine, on version `0.0.6`:

```json
{
  "passed": true,
  "summary": "tracked ball for 6.1 s: 95% in frame, longest gap 0.3 s, 1 camera switch(es), ended on sky-cam",
  "metrics": {
    "in_frame_pct": 95,
    "longest_gap_s": 0.27,
    "mean_pixel_error": 58.3,
    "samples": 20,
    "acquire_s": 0.93,
    "loop_hz": 2.1,
    "cameras": ["wrist-cam", "sky-cam", "baseline-cam-left", "baseline-cam-right"],
    "active_camera": "sky-cam",
    "switches": 1,
    "switch_times_s": [6.8],
    "time_on_camera_s": {"wrist-cam": 6.53, "sky-cam": 0.27, "baseline-cam-left": 0, "baseline-cam-right": 0},
    "longest_unseen_s": 0,
    "fast_break_scored": true,
    "fast_break_time_s": 9.4,
    "run_time_s": 12.02
  }
}
```

| Metric | Meaning |
| --- | --- |
| `in_frame_pct` | Share of checks with the ball in the central region of the active camera's image |
| `longest_gap_s` | Longest stretch outside the region, in simulator seconds |
| `mean_pixel_error` | Average distance of the ball from the image centre, in pixels |
| `samples` | Number of checks while scoring |
| `acquire_s` | Simulator seconds it took to lock on |
| `loop_hz` | Control loop rate. Below 1.5 fails as too slow to judge. |
| `active_camera`, `switches`, `switch_times_s`, `time_on_camera_s` | Which camera the run ended on, how often and when it changed, and how long each was active |
| `fast_break_scored`, `fast_break_time_s` | Whether the ball went through the rim, and how long the play took in wall-clock seconds |
| `run_time_s` | Wall-clock time of the whole run |

The simulator runs at about 0.7 times real time with this scene, so 6 simulator seconds take about 9 on the clock.

### See it fail

In the `simjam-test` service's attributes, add `"track": false`, save, then send `reset` and `run`. The arms stay at their home poses, the ball leaves the court-level camera's view when it goes up to the rim, and the run fails with a summary such as `lost the ball: 68% in frame (need 70%)`. Remove the attribute to track again. That figure was measured with two cameras taking part, before the sideline cameras were added; it has not been measured again with four.

`"switch": false` keeps the first camera active for the whole run. That failed one time in two on our machine (73% and 77% in frame).

The other ways a run fails, each with its own summary:

| Summary starts with | Cause |
| --- | --- |
| `no camera found the ball within 8.0 s` | No camera saw anything ball-coloured |
| `saw the ball but could not lock on within 8.0 s` | It was seen but never held in the central region |
| `lost the ball: N% in frame` | Under 70% of checks were in the region |
| `lost the ball for N s in a row` | One gap was longer than 1.2 s |
| `not enough samples` | The loop ran too slowly to judge |
| `the cameras kept the ball in frame, but the fast break did not finish` | The figure never reached the basket, for example because the scene was changed |
| `run_task raised ...` | An error, for example a component that isn't ready |

### Service attributes

These are the ones the config sets. All have defaults.

| Attribute | In the config | Meaning |
| --- | --- | --- |
| `world` | `sim-world` | The Isaac world component |
| `cameras` | `wrist-cam` on `pick-arm`, `sky-cam` on `sky-arm`, `baseline-cam-left` and `baseline-cam-right` on their arms | The cameras that take part. Each entry names a camera, its arm, and `base_m`: where that arm's base stands in the world, in metres. |
| `play` | `fast_break` | Launch the fast break at the start of `run` |
| `track` | not set (`true`) | `false` leaves the arms still |
| `switch` | not set (`true`) | `false` keeps the first active camera |
| `lose_after_s` | `0.4` | Simulator seconds without the ball before the active camera changes |
| `min_fraction` | `0.7` | Share of checks that must be in the region |
| `max_gap_s` | `1.2` | Longest allowed stretch outside it |
| `acquire_s` | `8` | Simulator seconds allowed to lock on |
| `window_s` | `6` | Shortest scored stretch; scoring also runs until the play ends |
| `min_loop_hz` | `1.5` | Slowest loop that still counts |
| `arm`, `camera` | `pick-arm`, `wrist-cam` | Used by `detect`, and by the single-arm task when `cameras` is not set |

### Cameras

| Camera | On | Part of `run`? | What it shows |
| --- | --- | --- | --- |
| `director-cam` | none: it shows another camera's picture | It follows the run | Whichever camera has the ball, with that camera's name in the corner. The one to watch. |
| `wrist-cam` | `pick-arm`, behind the baseline at court level | Yes | Looking up the court. It sees him coming the whole way. |
| `sky-cam` | `sky-arm`, on a 4 m tower behind the baseline | Yes | Looking down on the basket. It takes over for the shot. |
| `broadcast-cam` | `broadcast-arm`, on a 4.5 m tower at the sideline | No | The whole play from the side. Use this one to watch and for video. |
| `baseline-cam-left`, `baseline-cam-right` | `baseline-arm-left` and `baseline-arm-right`, on 2 m stands at the sidelines, 8.4 m up the court from the baseline | Yes | Facing half court at the start, each from its own side. They follow him down the court and can take over for the shot. |
| `scene-cam` | nothing: a fixed camera | No | The whole court from above and behind the near basket |

Each camera that takes part is read once per loop, which slows the loop: with these four it runs at about 2 Hz, and the run fails below 1.5 Hz. To add or remove one, edit the `cameras` list; each entry needs its arm's `base_m`. List the same cameras in `director-cam`'s `cameras` attribute so it can show them.

A camera that nobody has read for 2 seconds stops rendering (`camera_idle_sec` on `sim-world`), so the cameras you aren't watching cost nothing.

## What can go wrong

- **`run` returns `run_task raised ...` right after starting the simulation.** Isaac Sim is still booting. Wait until `broadcast-cam` shows the scene, then `reset` and `run`.
- **`Component "sim-world" not found`, or cameras show nothing.** The Isaac module is restarting. It does that after any change to `sim-world`'s attributes, and it takes about two minutes with this scene.
- **You changed a prop and nothing happened.** On the pinned Isaac module version (`0.0.7-rc6`), changes to `sim-world` apply only after restarting the module: `viam module restart --part-id <part-id> --id viam-labs:isaac-sim`.
- **The figure is not at centre court, or is gone.** Send `reset`. A world reset by itself (the `sim-world` card's own `reset`) launches him: he and the ball glide down the court and keep going. The service's `reset` pins them in place.
- **A config save in the middle of a run.** Saving resets the scene and the run fails. Send `reset` and `run` again.
- **The machine went offline.** The simulation stopped after 60 idle minutes. Restart it from the machine's page.
- **Passes most of the time, not every time.** The cameras get about two looks a second, and the shot is the hard part. On version `0.0.6` with four cameras it passed 10 times in 11 on our machine, between 85% and 100% in frame.
- **Watching many cameras at once slows everything.** Each open camera stream is rendered. With all six streams open in the app our loop dropped to between 1.1 and 1.9 Hz, and below 1.5 the run fails as `not enough samples`. Close the camera cards you don't need before sending `run`.

## How it works

| File | What it does |
| --- | --- |
| [`src/models/simjam_test.py`](src/models/simjam_test.py) | The service: `reset`, `run`, and the commands above |
| [`src/models/multirun.py`](src/models/multirun.py) | The run: launch the play, step every camera, pick the active one, score it |
| [`src/models/brunson.py`](src/models/brunson.py) | The play (`FastBreak`): wait for him to reach the take-off point, then the jump, the shot and the ball's fall |
| [`src/models/multicam.py`](src/models/multicam.py) | One tracker per camera arm, stepped together |
| [`src/models/director.py`](src/models/director.py) | Chooses the active camera and decides when to switch |
| [`src/models/director_cam.py`](src/models/director_cam.py) | The `director-cam` camera: shows the active camera's picture, labelled, at one fixed size |
| [`src/models/detect.py`](src/models/detect.py) | Finds the ball in a camera image by colour |
| [`src/models/track.py`](src/models/track.py) | Turns ball sightings into joint targets. Each arm acts as a pan-tilt head: the base joint pans, a wrist joint tilts. |
| [`src/models/camera_pose.py`](src/models/camera_pose.py) | Converts the ball's true position into a camera's frame, for scoring |
| [`src/models/scoring.py`](src/models/scoring.py) | Pass or fail and the metrics, from the list of checks |

**How the figure runs.** Moving a prop takes one command per simulator loop, about 0.12 seconds each here, so a figure made of six cubes could be updated only twice a second. Instead the figure is one rigid body with no gravity and no colliders, and both it and the ball are authored with a launch velocity of 3 m/s toward the basket. The launch starts through physics; the run then takes over both props on one simulator-time animation timeline, with a bounce every 1.2 seconds. Moving both prevents the ball trailing a gliding figure during network calls. A world reset restores that velocity, which is how `run` starts the play; `reset` then pins them in place with `park_props`. At take-off he stops, raises the ball into his hand in three updates, then jumps and shoots. The ball's fall is scripted too. Each running update places the one-piece figure and ball together.

To build on it: change the play in `brunson.py`, add cameras in the `cameras` attribute, change how a camera follows in `track.py`, or swap the detector to follow something else. [`AGENTS.md`](AGENTS.md) has the scene's measurements and what we learned about the Isaac module.

An earlier version of this entry had the ball bouncing between two walls and a single arm tracking it. That code, its ball and its scene are still here, unused: [`assets/ball.usda`](assets/ball.usda), [`machine-configs/isaac-bounce.json`](machine-configs/isaac-bounce.json), and the single-arm task that runs when the service has no `cameras` attribute.

## Assets

All written by hand or generated by a script in this repository; Apache-2.0, with the repository. The machine config loads each by URL, pinned to a commit, so there is nothing to download.

| Asset | What it is |
| --- | --- |
| [`assets/brunson.usda`](assets/brunson.usda) | The figure: six boxes in one rigid body, 1.88 m tall, with the launch velocity |
| [`assets/fastbreak_ball.usda`](assets/fastbreak_ball.usda) | A regulation basketball (radius 0.119 m) with no gravity and the same launch velocity |
| [`assets/court.usda`](assets/court.usda) | The court, baskets and backboards, generated by [`scripts/make_court.py`](scripts/make_court.py) |
| [`assets/stadium.usda`](assets/stadium.usda) | Stands behind the baseline and along both sidelines, with 267 seated fans, generated by [`scripts/make_stadium.py`](scripts/make_stadium.py). Scenery only: no colliders. |
| UR5e arms | Bundled with the `viam-labs:isaac-sim` module |
| Camera stands and towers | Cube props defined in the machine config |
| Lighting | A dome light and four floodlights, set in `sim-world`'s attributes in the machine config |

## Develop

| Do | Command, from this directory |
| --- | --- |
| Set up | `./setup.sh`, then `venv/bin/pip install -r requirements-dev.txt` |
| Run the tests | `venv/bin/python -m pytest` |
| Regenerate the court | `venv/bin/python scripts/make_court.py` |
| Regenerate the stands | `venv/bin/python scripts/make_stadium.py` |
| Try the play alone from a laptop | `venv/bin/python scripts/fastbreak_live.py` (see the script for the environment variables it needs) |
| Try the whole run from a laptop | `venv/bin/python scripts/multi_live.py` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Publish a version | `viam module build start --version <version> --from-source --wait` |
| Update registry metadata | `viam module update` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).

## Scripted three-on-three possession (opt-in)

The [basketball guide](docs/basketball.md) describes a local preview and the
`play: "three_on_three"` live integration: two blue teammates feed Brunson #11,
who drives past a red opponent and finishes a layup against three red defenders.
The deployment preparation preserves the approved Brunson and ball assets,
existing court, camera rigs, director, lighting, and package references.
