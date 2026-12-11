# Local basketball camera prototype

This is a local scene and modular starting point for Team Green. It has not
been deployed, uploaded, released, or applied to `team-green`. The cloud
machine's existing blocks-and-bins scene is unchanged.

## What you can try now

From the repository directory:

```sh
python3 scripts/basketball.py prepare
open local/basketball/preview.html
```

The preview opens without a server or network connection. Use Play, Reset,
the timeline, and the camera selector. “Tracking on” and “Frozen” use exactly
the same player and ball positions. Metrics describe the complete rehearsal,
not just the part of the animation you have watched.

The scripted ten-second possession has three blue attackers (B1–B3) and three
red opponents (R1–R3). B1 dribbles while B3 cuts along the weak-side wing;
B1 passes to Jalen Brunson (B2, #11), who changes direction, drives past R2,
gathers the ball, jumps, and finishes with a soft layup. R2 reacts late and
trails him. The ball reaches the rim at 7.2 seconds,
falls to the floor, and the play ends at ten seconds. Reset restores all six
players and the ball. Ball ownership is explicit during dribbling and empty
during passes and shots.

The players are stylized figures with fixed limbs. This is kinematic
choreography, without independent player AI, ball contacts, or basketball rules.

The browser draws its own simplified court and figures from the shared play
data. It is not a rendering of the generated USD assets. Its camera view shows
the ideal projected ball centre, without image detection, occlusion, or sensor
noise. The ideal pan/tilt camera is separate from the draft UR5e wrist camera.
Its passing score is useful for checking the choreography/controller/scoring
connections, and does not prove that the UR5e can perform the tracking task.

Run the same rehearsal in the terminal:

```sh
python3 scripts/basketball.py demo
python3 scripts/basketball.py demo --no-track
```

With the defaults, tracking passes and the frozen camera fails. The first
second is acquisition; the remaining nine seconds are scored. Ball centre
must be inside the central 80% of the image dimensions for at least 90% of
samples, with no absence over 0.5 seconds.
These are point-framing checks, not a test that the entire player/ball fits.
Thresholds can be passed to `basketball_scoring.score`.

## Code layout

| File | Responsibility |
| --- | --- |
| `src/models/basketball_scene.py` | Original procedural USDA assets and a scene-only Isaac machine config. |
| `src/models/basketball_play.py` | `frame_at(sim_time)` → deterministic player and ball poses. |
| `src/models/basketball_camera.py` | Offline camera projection and bounded image-error feedback. Not robot joint mapping. |
| `src/models/basketball_scoring.py` | Pure pass/fail evaluation and metrics. |
| `src/models/basketball_demo.py` | Connect the play, ideal camera, controller, and scoring offline. |
| `src/models/basketball_runtime.py` | Async world playback/reset adapter; accepts a world handle and optional frame callback. No camera/arm control or scoring built in. |
| `scripts/basketball.py` | Local-only preparation and rehearsal commands. |
| `preview/basketball.html` | Self-contained browser preview template, populated by preparation. |
| `src/models/simjam_test.py` | Original generic-service stub. Not wired to this prototype yet. |

Keep the existing team's planned `detect.py`, `track.py`, and `scoring.py`
separate until the team agrees how basketball replaces the bouncing-ball spec.
The basketball-prefixed modules avoid occupying those files.

## Generated assets and config

Preparation writes the ignored `local/basketball/` directory:

```text
assets/
  court.usda         court lines, hoop and backboard
  player-blue.usda   All three blue attackers
  brunson-blue.usda  Jalen Brunson #11
  player-red.usda    All three red defenders
  basketball.usda    orange ball with dark seams
machine-config.json scene-only Isaac draft
preview.html        offline preview with embedded animation data
rehearsal.json      the two camera rehearsals and their results
```

All five assets are original procedural geometry under this repository's
Apache-2.0 license; no external model downloads are required. They contain no
physics bodies: the runtime moves them explicitly with `set_prop_pose`.
Regenerate them rather than committing large assets, consistent with the
event's Registry requirement.

The draft config includes one `sim-world`, a UR5e `camera-arm`, `wrist-cam`,
and `scene-cam`. It uses Isaac module `0.0.7-rc6`, matching the version observed
on `team-green`. It intentionally contains **no task module or service**:
the existing service is still a stub, and no basketball release exists.
Neither of the original `machine-configs/*.json` files is replaced.

Default USD paths are absolute paths on this laptop. They will not exist on a
cloud GPU. For a later deployment, upload the assets through the team's agreed
Registry workflow, make their paths reachable by the Isaac host, and generate
a separate config with that asset base:

```sh
python3 scripts/basketball.py prepare --asset-base /absolute/path/on/the/isaac/host
```

Do not paste the laptop-path config into a cloud machine. Resolving Registry
files to simulator-readable paths is a deployment step still to verify.

## Scene playback adapter

`reset_scene(world)` resets the world and restores the three moving props.
`play_scene(world, on_frame=...)` polls simulator `status.sim_time_s` and moves
props through the six-second play. It never changes configuration or starts a
simulation. It checks for pauses/backwards clocks and has a wall-clock timeout.
Cancellation or a callback error ends playback without detached background
loops. The world must already be playing. These are library functions; the
local CLI does not obtain a machine handle or invoke them on Viam.

For later service integration, `reset` should call `reset_scene`, and `run_task`
should call `play_scene` with a callback that reads the real wrist-camera image,
detects the ball, commands bounded arm movement, and collects framing samples.
Reset, playback, and robot movement must be serialized. Score samples must
cover the full five-second scoring window with timestamps relative to zero.

## Validation and remaining work

Local logic tests use only the standard library:

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_basketball*.py' -v
```

They cover choreography continuity, repeatability, projection, feedback,
passing/failing scores, gap timing, config paths, and async playback cancellation
and timeout behaviour. The generated USDA files can also be opened with
OpenUSD's `pxr.Usd.Stage.Open` for syntax/topology checks.

Before deploying to a separate test machine, agree on the basketball task with
the team, resolve asset paths, and verify Isaac's actual render and prop motion.
Then calibrate the wrist-camera mount/home pose, implement image-based ball
detection and the arm's joint mapping, and wire the generic service. Robot
tracking, real image occlusion, physics, and Isaac startup have not been tested
by the offline rehearsal. Only after that should the team coordinate a change
to the shared `team-green` machine and publish through its release owner.

## Live three-on-three integration

The opt-in service attribute `play: "three_on_three"` uses
`models/three_on_three.py` with the existing multi-camera tracker and director.
`reset`, `run`, and `status` keep their existing contracts. The additional
`three_on_three` command shows the possession without tracking or scoring.
The scorer requires the scripted play to finish as well as the camera checks;
this is a scripted basket, not a physical contact or shot-success measurement.

The production adapter keeps the approved live `brunson` and `ball` USD assets,
adds two blue teammates and three red opponents, and places the play at the
near regulation basket. It stretches the ten-second choreography to thirty
simulator seconds for the simulator's pose command latency. All phase endpoints
are applied even if the simulator clock jumps. Playback has a 120-second wall
timeout and reset restores all seven moving props. The default rim is
`[2.2, 0, 3.05]`; the service's `hoop` attribute can override it.

Before deployment, capture the latest live config, then generate a draft:

```sh
python3 scripts/prepare_three_on_three.py --config /path/to/live-config.json \
  --asset-base https://host.example/three-on-three-assets
```

This writes `local/three-on-three/machine-config.json` and assets without
contacting the machine. Publish only `player-blue.usda` and `player-red.usda`
from that asset directory for the added players. Keep the approved package
references, other props, cameras, lighting, modules, and director camera.
Review the diff against a fresh live config before applying it. Deploy the
new module code before selecting the new play. Follow AGENTS.md's independent
review, release ownership, and shared-machine coordination requirements.

The live adapter expands horizontal spacing by 2.2 to fit full-size players
on the regulation court. The 3-on-3 tracker uses the approved ball's red-orange
hue so the six figures' skin does not pull its centroid. Other play modes keep
the original detector defaults. Preparation selects wrist-cam and sky-cam when
both are available, keeping the other camera/arm components configured while
avoiding the read latency of baseline rigs aimed toward half court.
