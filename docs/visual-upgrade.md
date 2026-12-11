# Brunson and basketball visual preview

This draft generates the reviewed stylized Brunson model and leather basketball
for local visual review. Brunson has a warm tan face, longer cornrows and side
braids, a single-shade closed smile, a royal blue New York number 11 jersey,
shorts, socks, hands, and sneakers. The basketball adds curved dark seams,
leather grain, and albedo, normal, and roughness maps.

The model uses six parts with the original cube pivots and hidden box colliders.
The ball retains the bouncing scene's 0.119 m radius, 0.62 kg mass, launch
velocity, and restitution. Generated assets stay under ignored `local/` and
are packaged for a later registry upload; they are not committed to Git.

## Current scene compatibility

Current `main` uses the one-piece `brunson` rigid body and no-gravity
`fastbreak_ball.usda`. Use `prepare_fastbreak_visuals.py` for that scene. It
assembles the six source parts into one self-contained Brunson USD, preserving
the current body root's physics and omitting the old part colliders. It copies
the basketball's visual mesh and material into the current fast-break ball
template, preserving its sphere collider, no-gravity setting, and launch
velocity. Both still launch at (-3, 0, 0) m/s. The preview uses the runtime
`FB_HAND_OFFSET_M`; the right forearm and palm reach toward that anchor.

The older `prepare_visual_upgrade.py` remains an archived bouncing-scene
preview tool. Its config starts from `machine-configs/isaac-bounce.json` and
must not be applied to the judged machine. None of these scripts connect to
Viam, publish assets, or apply a machine config.

## Generate and preview locally

Install the project dependencies with `./setup.sh`. Blender 5.2.2 LTS is the
version used for asset generation and rendering. Its bundled Python must
provide `bpy` and `pxr`. The macOS system Arial Bold font is used when present;
otherwise Blender's bundled font is used for jersey lettering.

Run from the repository root, replacing `blender` with your Blender executable:

```sh
venv/bin/python scripts/make_ball.py
blender --background --factory-startup --python scripts/make_brunson.py
venv/bin/python scripts/prepare_fastbreak_visuals.py
blender --background --factory-startup --python scripts/preview_visual_upgrade.py -- \
  --config local/visual-upgrade/fastbreak/machine-config.json \
  --output local/visual-upgrade/fastbreak/previews \
  --samples 48 --views brunson-full,brunson-face,brunson-hair,basketball-detail
```

Outputs under `local/visual-upgrade/`:

| Path | Contents |
| --- | --- |
| `assets/` | Six body USD files, the ball USD, three material maps, and body metadata |
| `fastbreak/bundle/`, `fastbreak/visual-assets.tar.gz` | One figure USD, one fast-break ball USD, and relative texture maps |
| `fastbreak/machine-config.json` | Local draft based on the current scene; only the two asset paths change |
| `fastbreak/manifest.json` | Bundle hashes, previous asset paths, and physics metadata |
| `fastbreak/previews/` | PNG views, camera metadata, and an inspectable Blender scene |

Pass `--config <fresh-machine-config.json>` to prepare from the current live
config, including newer camera and lighting settings. Use a fresh `--output`
directory on each preparation; existing output directories are rejected. All
required textures must exist and resolve before an archive is produced.

For deployment, upload `visual-assets.tar.gz` as an archive package. Once the
package is ready, patch only the `brunson` and `ball` USD paths to
`${packages.archive.<package-name>}/brunson.usda` and
`${packages.archive.<package-name>}/fastbreak_ball.usda`, preserving every
other live setting. Changes to the world need the coordinated Isaac module
restart described in `AGENTS.md`. Save the old paths for rollback.

The previews import the actual generated USD geometry and materials. Lighting
and tone mapping are Blender Cycles settings, so these are not Isaac Sim
screenshots. On the original Mac, Blender background rendering required access
outside the coding sandbox to initialize its graphics libraries; rendering
itself used Cycles on the CPU.

## Detector and rollout

The textured ball uses a narrower red-orange hue band: RGB (250, 75, 14),
tolerance 7 degrees, saturation at least 0.4. The detector closes small leather
seams, removes isolated highlights, then selects a compact connected region
instead of averaging all orange pixels. This excludes the approved face in
the local preview while retaining the ball's highlights. The API still returns
`(u, v, radius_px)` or `None`.

Ship this detector with the asset update. The old detector includes skin in
its centroid, while the narrower new profile is intended for the new leather
material. Publication belongs to the release owner under `AGENTS.md`.

## Checks performed

The four scripts were reviewed for Python 3.10 syntax. Local USD inspection
confirmed the body roots and collider dimensions, the ball's original collider,
mass, and launch velocity, and resolved texture references. Actual generated
USD assets were rendered and the face, hair, smile, jersey, and basketball were
reviewed locally. Automated tests and benchmarks were not run, as requested.
Local integrated renders place the ball within a few pixels of its projected
center and return no detection for the face-only view. Live Isaac validation
is still required after the coordinated update.
