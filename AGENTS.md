# Agent guide: sim-lab-green

Context for coding agents (and people) working in this repo. Read this first, then the issue you are picking up.

## What this is

Our team's entry for Viam's Sim Jam hackathon (Friday, December 11, 2026). Submissions close at **4:30 PM New York time**; after that, judges run our simulation on our machine. Prefer the simplest thing that works over the best thing.

We are building a robot simulation in which **camera arms around a basketball court follow the ball through a fast break, and the active camera switches when one loses it**. The first version, one arm tracking a bouncing ball, is still in the repo but is not what runs. The entry is a Viam module written in Python:

| | |
| --- | --- |
| Module | `hackathons:sim-lab-green` (already registered in the Viam registry) |
| Models it provides | `hackathons:sim-lab-green:simjam-test`, a generic service, and `hackathons:sim-lab-green:director-cam`, a camera that shows whichever camera the run has as active (`src/models/director_cam.py`, state in `src/models/live_view.py`) |
| Simulator | Isaac Sim on a Viam cloud GPU, through the `viam-labs:isaac-sim` module |
| Machine | `team-green`, in the `hackathons` org, location "Sim Jam" |
| Repo | a fork of `viam-devrel/simjam-module-template`; work lands on `main` here |

## The task

**What is judged is the fast break with four cameras: see "The fast break" below.** The rest of this section describes the first version (one arm, a bouncing ball), which the service still runs when it has no `cameras` attribute. Nothing on `team-green` uses it.

- **Scene:** the UR5e arm `pick-arm` with its wrist camera `wrist-cam`, and a ball that bounces along a path wider than the wrist camera's view. The ball and whatever it bounces on are props of the world component `sim-world`. The fixed `scene-cam` is only for watching.
- **`run`:** the arm moves to keep the ball centred in the wrist camera image. It finds the ball from the camera image, not from simulator ground truth.
- **Lock on:** the run first waits, for up to 3 s of simulator time, until the ball has been in the central region for 3 checks in a row.
- **Scoring:** from then, sample as fast as the loop runs (about 10 Hz) for 5 s of simulator time. For each sample, use the ball's true pose (the world's `get_prop_pose`) to check whether it projects inside the central 80% of the wrist image.
- **Pass:** in that region for at least 90% of samples, and never outside it for more than 0.5 s in a row.
- **Fail**, each with its own one-line summary: ball never found, or never locked on, within 3 s; under 90% in region; a gap over 0.5 s; too few samples; an error or timeout.
- **`reset`:** arm goes home, ball returns to its start, and the bounce restarts the same way every time.
- **It must be able to fail:** with the arm held still (`"track": false` on the service), `run` returns `passed: false`.

The thresholds are starting values. Keep them as named constants or service attributes.

### The multi-camera run (#26 to #29)

Opt-in: it replaces the task above only when the `simjam-test` service has a `cameras` attribute. Without it, `run` is the single-arm task exactly as released. The numbers below are the code's defaults; `team-green` overrides them (see "Service attributes on the machine" below), and with `"play": "fast_break"` the run is scored until the play ends.

- **Every listed camera tracks.** Each camera's arm turns to follow the ball from its own image (`src/models/multicam.py`), all in one concurrent loop.
- **One camera is active.** When the active camera has not seen the ball for more than 2 s of simulator time, the active camera becomes one that sees it now, the largest ball first; `last_resort` cameras are only taken when no other sees it (`src/models/director.py`).
- **Scoring** is against the active camera: the ball's true position projected into its image, central 80%.
- **Pass:** in the region for at least 75% of checks and never out of it for more than 3 s in a row, over at least 12 s. With `"layup": true` the figure's layup starts at lock-on and the run is scored until it ends, 40 s at most; it is off by default.
- **It can fail:** `"switch": false` keeps the first camera for the whole run; `"track": false` holds the arms still.
- **Extra metrics:** `active_camera`, `switches`, `switch_times_s`, `time_on_camera_s`, `longest_unseen_s`, `layup_grabbed`, `layup_scored`.
- The orchestration is `src/models/multirun.py`; it has no Viam imports and is tested with fakes in `tests/test_multirun.py`.

### DoCommand contract (set by the event; do not change it)

Judges send these to the `simjam-test` service:

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true}` |
| `{"command": "run"}` | `{"passed": bool, "summary": "<one line>", "metrics": {...}}` |
| `{"command": "status"}` | the last `run` result |

`run` in `src/models/simjam_test.py` already times the task, catches exceptions and stores the result. Our code goes in `reset` and `run_task`.

### How judges score (100 points)

| Question | Points |
| --- | --- |
| Can a developer who hasn't seen it run it from the README? | 35 |
| Is it useful to other robotics developers, and can they build on it? | 20 |
| Is the task a real test that resets and can fail? | 20 |
| Is it fun or interesting? | 15 |
| Does it run efficiently? | 10 |

## The fast break (#36): what `team-green` runs now

This replaces the bouncing ball as the judged scene. The bouncing-ball code, asset and config are still in the repo, unused: `assets/ball.usda`, the `brunson` and `layup` shows in `src/models/brunson.py`, and `machine-configs/isaac-bounce.json` (the old scene, which the older tests still check).

**The play.** The Brunson figure starts at centre court with the ball by his hand, runs to the near basket, jumps, and puts the ball through the rim. It then drops to the floor.

**How it moves.** A full update of the old six-cube figure takes about 0.5 s on the machine (one `set_prop_pose` per simulator loop, and the court scene runs at about 0.6x real time), so nothing can be animated by moving cubes. Instead:

- The figure is one `usd` prop, `brunson` (`assets/brunson.usda`): six boxes in a single rigid body with no gravity and no colliders.
- The ball is `assets/fastbreak_ball.usda`: the regulation ball with no gravity.
- Both are authored with the same launch velocity, 3 m/s toward the basket. Physics carries them down the court with no commands.
- **A world `reset` is what starts the run**, because it restores launch velocities. `park_props` pins both at their spawn poses with zero velocity; with no gravity they stay there.
- Only the stop at the take-off point, the jump, the shot arc and the ball's fall are `set_prop_pose` moves: about 20 commands in all (`FastBreak` in `src/models/brunson.py`).

**The commands.**

| Command | What it does |
| --- | --- |
| `reset` | World reset, then pins the figure and ball at centre court (when the service has `"play": "fast_break"`) |
| `run` | Launches the play, then every camera in `cameras` follows the ball. Scoring starts when the active camera locks on and lasts until the play ends. Passes only if the ball stayed in frame **and** he scored. |
| `fast_break` | The play alone, with no cameras or scoring |

**Service attributes on the machine:** `"play": "fast_break"`, `cameras` (wrist-cam on pick-arm, sky-cam on sky-arm, baseline-cam-left and baseline-cam-right on their arms, each with `base_m`), `acquire_s` 8, `window_s` 6, `lose_after_s` 0.4, `min_fraction` 0.7, `max_gap_s` 1.2, `min_loop_hz` 1.5.

**Measured on the machine, release `0.0.6`, four cameras** (`reset` then `run`, 19:56 to 20:08 UTC):

| | Runs | In frame | Longest gap | Loop |
| --- | --- | --- | --- | --- |
| No camera streams open in the app | 5 of 5 passed | 85 to 95% | 0.3 to 0.5 s | 1.9 to 2.2 Hz |
| All six camera streams open | 5 of 6 passed (the one failure: the figure did not launch) | 95 to 100% | | 1.1 to 1.9 Hz |

The floor is `min_loop_hz` 1.5, so open camera streams can fail a run as "not enough samples". The stadium (#41) made no measurable difference to the loop.

**Measured earlier with two cameras** (`wrist-cam` and `sky-cam`), and not repeated with four:

| | In frame | Longest gap | Result |
| --- | --- | --- | --- |
| `"track": false` | 68% | 2.1 s | fails |
| `"switch": false` | 77%, 73% | 0.7, 1.7 s | one pass, one fail |

**Things that were wrong and are fixed here:**

- An arm reports its end pose from its own base, not the world. Scoring a camera on any arm but `pick-arm` needs the arm's base position: the `base_m` key of each `cameras` entry.
- A colour-only camera names its image after itself, not `color`. `detect.read_rgb_image` now reads either.
- The wrist camera could tilt only 25 degrees; the shot needs about 50. `TILT_RANGE_DEG` is 60 and `TILT_GAIN` 0.8.

## Where things are

| Path | What it is | Issue |
| --- | --- | --- |
| `src/main.py` | Module entry point. Leave it alone. | |
| `src/models/simjam_test.py` | The service: `reset`, `run_task`, DoCommand handling | #7 |
| `src/models/scoring.py` | Pass/fail and metrics from samples. Pure Python. | #4 |
| `src/models/detect.py` | Find the ball in a camera image | #5 |
| `scripts/fastbreak_live.py`, `scripts/multi_live.py` | Run the fast break, or the whole multi-camera run, against the live machine from a laptop | #36 |
| `assets/brunson.usda`, `assets/fastbreak_ball.usda` | The one-piece figure and the no-gravity ball the fast break uses | #36 |
| `machine-configs/isaac-bounce.json` | The bouncing-ball scene, kept but not on the machine | #36 |
| `src/models/track.py` | Turns ball sightings into joint targets for the arm | #6 |
| `src/models/camera_pose.py` | Converts the ball's world position into the wrist camera's frame, for scoring | #7 |
| `scripts/track_live.py` | Runs the service's code against the live machine from a laptop, for tuning | #6 |
| `tests/` | pytest tests; `src` is on the import path, so `from models.scoring import ...` | |
| `machine-configs/isaac.json` | Copy of the machine config. Must match what `team-green` runs by the end. | #2, #3 |
| `assets/ball.usda` | The bouncing ball of the first version. Not in the scene now. | #3 |
| `assets/court.usda` | The basketball court. Generated: change `scripts/make_court.py` and run it, don't edit the file. | #24 |
| `assets/stadium.usda`, `scripts/make_stadium.py` | The stands and crowd, generated the same way | #39 |
| `src/models/multirun.py`, `src/models/multicam.py`, `src/models/director.py` | The multi-camera run: the loop and scoring, one tracker per camera arm, and the choice of active camera | #26, #27, #29 |
| `src/models/brunson.py` | The fast break (`FastBreak`), and the older `brunson` and `layup` shows | #21, #28, #36 |
| `scripts/make_court.py` | Writes `assets/court.usda` from the NBA's regulation dimensions | #24 |
| `machine-configs/mujoco.json` | From the template; unused, we are on Isaac | |
| `meta.json` | Module manifest for the registry | #8 |
| `README.md` | What judges follow to run the entry | #8 |
| `setup.sh`, `build.sh` | Used by Viam's cloud build. Change only if the build needs it. | |
| `scripts/rename.py` | Already run once. Do not run it again. | |

One file per issue, so parallel work doesn't collide. If you need to change a file another issue owns, say so in that issue first.

## Tasks, owners and status

Tasks are GitHub issues in this repo. **Issue #1 has the full spec and the task board.**

- **Owner = assignee.** Claim an issue before starting: `gh issue edit <N> --add-assignee @me`. Don't start one that already has an assignee. Unassign yourself if you stop.
- **Status = one label:** `blocked`, `ready`, `in progress` (has an assignee) or `in review` (an open pull request closes it). Closed means done.
- Branch from `main`, open a pull request against `main` of **this fork** (not the upstream template), and put `Closes #<N>` in the description.
- For work with no pull request (machine config, the submission), close the issue yourself when its checklist is done.
- **Don't merge a pull request without a review.** It can be basic, but it must happen.
  - **Tests are not required.** A pull request does not need new tests, and missing tests are not a reason to hold a merge. Say in the pull request what you checked and what you didn't, especially anything run on the machine.
  - **Review:** someone other than the author reads the diff and leaves a review or comment before the merge. Another agent session counts; the session that wrote the code does not. Don't merge your own pull request unreviewed, even when it is small or the deadline is close. Ask for a review in the pull request and move on to other work while you wait.
- Post what the next person needs as a comment on your issue: home joint positions, ball colour and size, measured loop rates, anything you decided.

What waits on what:

| Issue | Waits on |
| --- | --- |
| #2 Scene, #3 Ball (to test), #4 Scoring, #5 Detection | nothing |
| #6 Tracking | #2, #5 |
| #7 Wiring | #3, #4, #6 |
| #8 README | #2, #3, #7 |
| #9 Release | #7 |
| #10 Submit | #8, #9 |

## Setup and commands

```sh
./setup.sh                              # creates venv/ and installs requirements.txt (viam-sdk==0.86.0)
venv/bin/pip install -r requirements-dev.txt
venv/bin/python -m pytest               # run the tests
venv/bin/python scripts/track_live.py   # reset and run against the live machine (needs VIAM_ADDRESS, VIAM_API_KEY_ID, VIAM_API_KEY)
viam module lint-manifest               # check meta.json offline
cd src && ../venv/bin/python -c "import main"   # the module imports
```

- Python 3.10 or newer. Don't use syntax or standard-library features newer than 3.10.
- Everything in `requirements.txt` is bundled into the module by PyInstaller in the cloud build. Add runtime dependencies sparingly; put test-only ones in `requirements-dev.txt`.
- Tests are optional. The existing ones in `tests/` are still a quick check that nothing broke: `venv/bin/python -m pytest`.

### Working with the machine

Needs the Viam CLI and `viam login` with an account in the `hackathons` org.

```sh
viam machines list --organization hackathons --all        # find team-green and its IDs
viam machines part list --machine=<machine-id>            # get the part ID
viam machines part config --part <part-id>                # print the live config
viam machines part logs --part <part-id>                  # module and server logs
viam module reload --part-id <part-id>                    # build this checkout in the cloud and run it on the machine
```

The Viam MCP server at `https://app.viam.com/mcp` can also read and edit machine config and call component APIs, if your agent has it connected.

Scripts that connect to the machine take the address and API key from environment variables. Never hard-code them.

## The machine today

Read from the live config at 20:18 UTC, Dec 11. `team-green` runs the fast-break scene on release `0.0.7` (module entry on `latest`; `0.0.7` adds the dribble, #53, and the `director-cam` camera, #55, which is in the config since 20:40 UTC). `machine-configs/isaac.json` matches it except for the figure and ball models, described after the table.

| Name | What it is |
| --- | --- |
| `sim-world` | `viam-labs:isaac-sim:world`, with `real_time: true`, `camera_idle_sec: 2` (a camera unread for 2 s stops rendering), `dome_light: true` and four directional floodlights in `lighting` (#47) |
| `court` | `usd` prop from `assets/court.usda` (tag `court-asset-2`): a regulation NBA court with no physics, at x = 14.9256 m. The near baseline is at x = 0.6 and the near hoop over (2.2, 0), 3.05 m up. |
| `stadium` | `usd` prop from `assets/stadium.usda` (tag `stadium-asset-1`): stands behind the baseline (front row at x = -3.8) and along both sidelines (front rows at y = +10.6 and -10.6), 267 seated fans, no physics (#41) |
| `brunson` | The figure: one rigid body with no gravity and no colliders, spawned at centre court (14.9256, 0, 0) |
| `ball` | The fast-break ball: regulation size (radius 0.119 m), no gravity, spawned by his hand at (14.7056, -0.29, 1.05) |
| `pick-arm`, `wrist-cam` | UR5e at the origin, 0.6 m behind the baseline. Home joints `[180, -90, 90, -173, -90, 0]`. Camera 640x480 with depth. |
| `sky_tower`, `sky-arm`, `sky-cam` | 4 m tower at (-1.2, 0.9). Home joints `[177, -90, 90, -168, -90, 0]`: faces half court, but the near backboard hides the ball from it until the ball is about 5 m from the baseline. Camera 1280x720, colour only. |
| `stand_left`, `stand_right`, `baseline-arm-left`, `baseline-arm-right`, `baseline-cam-left`, `baseline-cam-right` | 2 m stands at the sidelines, (9, +9) and (9, -9). Home joints `[123, -90, 90, -173, -90, 0]` and `[237, -90, 90, -173, -90, 0]`: both face half court. Cameras 640x480, colour only. The names are from when they stood by the baseline (#47 moved them). |
| `broadcast_tower`, `broadcast-arm`, `broadcast-cam` | 4.5 m tower at (6.0, -8.3), just outside the sideline. Home joints `[297, -90, 90, -158, -90, 0]`. Camera 1280x720, colour only. Not in the service's `cameras`: it is for watching and for video. |
| `scene-cam` | 1280x720, fixed at (-12, 0, 13) m looking at (12, 0, 0): the whole court |
| `world-state` | world state store service |
| `simjam-test` | Our service, with the attributes listed under "The fast break" above |

On every arm, pan (joint 0) 180 faces +x and increasing it turns toward +y; tilt (joint 3) -180 is level and increasing it tilts down.

**Where the machine differs from `machine-configs/isaac.json`** (since 20:09 UTC): the `brunson` and `ball` props load a detailed figure and a textured ball from a registry package, `brunson-ball-visuals` version `0.1.0`, listed under `packages` in the live config. `main` still points both at `assets/brunson.usda` and `assets/fastbreak_ball.usda`. The package is built by scripts under `scripts/` into the ignored `local/` directory (`docs/visual-upgrade.md`).

**That change made the judged run worse, and it is not settled.** The released detector takes the new figure's skin and the ball as one blob, so `wrist-cam` never counts as having lost the ball and no camera switch happens. On `0.0.6`, `reset` then `run` at 20:13 UTC: 2 of 3 passed, 79 to 81% in frame, longest gap 0.9 to 1.3 s (limit 1.2), no switches. Either the old asset paths go back, or the detector in #51 is released with the new assets. See #9 and #51 before touching the machine.

Still true from earlier scenes:

- **Don't give an added camera depth.** With `depth: true` on them, streaming one during a run dropped the loop far enough to fail the run for too few samples.
- A colour-only camera's image source is named after the camera, not `color`. `detect.read_rgb_image` reads either (#35, #42).
- Not rerun with four cameras: `"track": false` failing.

Numbers the code needs. The `pick-arm` and wrist camera rows hold for every scene; the two ball rows and the notes after the table are for the bouncing-ball scene (`machine-configs/isaac-bounce.json`), not the fast break:

| | |
| --- | --- |
| Home joints (deg) | `[180, -90, 90, -173, -90, 0]`: camera faces +x, tilted 7 degrees down, which centres the ball's bounce in the image |
| Pan joint | index 0. Increasing it turns the camera toward +y, which is the left of the image. |
| Tilt joint | index 3 (wrist 1). -180 is level; increasing it (toward -173) tilts down. |
| Wrist camera intrinsics | fx = fy = 457.0 px, cx = 320, cy = 240 (about 70 x 55 degrees) |
| Ball in `wrist-cam` | About 58 px in radius |
| Wrist camera images | About 0.1 s old by the time a client has them |
| Wrist camera pose | Same axes as the arm's end-effector pose (X right, Y down, Z forward), offset 150 mm along Y and 30 mm along Z from it. The forward axis is the `o_x, o_y, o_z` of `arm.get_end_position()`. |
| Ball start | (1.5, -0.9, 0.6) m, launched at 0.6 m/s toward +y |
| Ball path | x stays at 1.5; y sweeps -0.97 to +0.97; z bounces 0.12 to 0.60. It does not decay, and a world `reset` replays the same path. (Period and crossing time were measured with the earlier 0.06 m ball: 0.66 s and 3.4 s. The bigger ball falls 0.48 m instead of 0.54 m, so expect slightly shorter.) |

With the arm still at home, the ball leaves the wrist camera's view at both ends of its sweep, so an untracked run fails (measured with the earlier 0.06 m ball: about 60% in frame, with gaps over 1 s).

At 0.9 m/s the arm could not keep the ball in frame from a laptop-speed loop, which is why the launch speed is 0.6 m/s.

## Rules that prevent lost work

1. **One person edits the `team-green` config at a time.** Saving any config change resets the whole cell: the arm goes home, the gripper reopens, and a move in flight fails. Announce it in your issue before editing, and never edit while someone is running the task.
2. **Only the owner of #9 publishes.** Do not run `viam module build start`, `viam module create` or `viam module upload`. Each version number can be used once, and the judged machine runs the latest full release.
3. **There is one machine.** `viam module reload` replaces the running module for everyone. Tell the team before you use it.
4. **No secrets in Git or issues.** The repo and its issues are public. No API keys, key IDs or passwords. `.gitignore` blocks `.env*` and `viam.json`.
5. **No meshes or large USD files in Git.** `.gitignore` blocks them; the event asks for heavy assets to be uploaded to the Viam registry instead. The one exception is small hand-written `.usda` files in `assets/`, which the scene loads by URL.
6. **Don't stop the simulation to save money** while others are working. Restarting takes minutes. It stops by itself after 60 minutes with no movement.
7. **Don't run `scripts/rename.py`**, and don't change the module ID or model name.

## Isaac Sim facts we have checked

From the module's source and README (https://github.com/viam-modules/viam-isaac-sim). The machine pins the module to `0.0.7-rc6`, while that README describes the main branch, so confirm an attribute exists on the pinned version before relying on it.

- Configure exactly one world; every simulated component points at it with `"world": "sim-world"`.
- Props are `cube` or `usd` only. There is no sphere primitive.
- Cubes and obstacles get `restitution = 0.0`, hard-coded. A bouncing ball therefore has to be a `usd` prop that carries its own physics material (`physics:restitution`, with `physxMaterial:restitutionCombineMode = "max"` so its value wins over the surface it hits).
- A `usd` prop with no `PhysicsRigidBodyAPI` or `PhysicsCollisionAPI` is scenery: it renders, and nothing collides with it. That is how the court is added without touching the ball's bounce.
- A `usd` prop's `usd_path` must be readable from the cloud GPU machine. An `https://raw.githubusercontent.com/...` URL works. The config pins the ball to a commit (tagged `ball-asset-2`), so editing `assets/ball.usda` has no effect until the URL in the config is changed too.
- World DoCommands: `reset` (arms home, props to spawn), `status` (includes `sim_time`, in seconds, and performance), `play`, `pause`, `get_prop_pose`, `set_prop_pose`, `park_props`, `add_usd`.
- `set_prop_pose` and `park_props` zero the prop's linear and angular velocity.
- `get_prop_pose` returns the true world pose in metres. Machine config frames use millimetres.
- **On the pinned version, any change to `sim-world`'s attributes (including `props`) needs a restart of the Isaac module**: `viam module restart --part-id <part-id> --id viam-labs:isaac-sim`, then about 90 s until the world answers again. Arm and camera changes apply on save.
- `get_prop_pose` only knows props listed in the config, not ones added at runtime with `add_usd`. It returns `{"pose": {"position": [x, y, z], "orientation_wxyz": [...]}, "prop": name}`.
- A world `reset` restores a `usd` prop's authored start velocity (`physics:velocity`), so the ball relaunches by itself.
- Viam camera axes: X right, Y down, Z out of the lens.
- The simulator can run faster or slower than real time (it ran at 1.5 to 1.9x before `real_time` was set). Measure durations with `sim_time` from the world's `status`, not the wall clock.
- Creating a machine API key (`viam machines api-key create`) restarts every module on the machine, Isaac included.
- The arm takes streamed joint targets without blocking through its DoCommand `{"command": "set_joint_targets_radians", "values": [...]}`.
- Props are invisible to the motion planner. Direct joint moves (`MoveToJointPositions`) ignore obstacles entirely, so clamp joint targets yourself.
- The first start, and the first run after some scene changes, can take several minutes while shaders build. Watch the machine's LOGS tab.

## References

- Isaac module (attributes, DoCommands, examples): https://github.com/viam-modules/viam-isaac-sim
- Isaac example cells: https://github.com/viam-labs/example-isaac-simulations
- Example Sim Jam submission: https://github.com/viam-devrel/robot-arm-clock-simjam-module
- Viam Python SDK: https://python.viam.dev
- Viam docs: https://docs.viam.com
- Submission form (issue #10): https://github.com/viamrobotics/sim-jam/issues/new?template=submission.yml
