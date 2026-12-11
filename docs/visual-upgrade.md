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
`fastbreak_ball.usda`. This draft's six-part model is not integrated with that
scene. The local bundle builder deliberately starts from the archived
`machine-configs/isaac-bounce.json`. Do not apply its generated config to the
judged machine. None of these scripts connect to Viam, publish assets, or apply
a machine config.

## Generate and preview locally

Install the project dependencies with `./setup.sh`. Blender 5.2.2 LTS is the
version used for asset generation and rendering. Its bundled Python must
provide `bpy` and `pxr`. The macOS system Arial Bold font is used when present;
otherwise Blender's bundled font is used for jersey lettering.

Run from the repository root, replacing `blender` with your Blender executable:

```sh
venv/bin/python scripts/make_ball.py
blender --background --factory-startup --python scripts/make_brunson.py
venv/bin/python scripts/prepare_visual_upgrade.py
blender --background --factory-startup --python scripts/preview_visual_upgrade.py -- \
  --samples 48 --views brunson-full,brunson-face,brunson-hair,basketball-detail
```

Outputs under `local/visual-upgrade/`:

| Path | Contents |
| --- | --- |
| `assets/` | Six body USD files, the ball USD, three material maps, and body metadata |
| `bundle/`, `visual-assets.zip` | Portable generated asset bundle with relative texture references |
| `machine-config.json` | Local draft with absolute laptop paths, based on the archived scene |
| `manifest.json` | Bundle hashes and preserved body transforms |
| `previews/` | PNG views, camera metadata, and an inspectable Blender scene |

The previews import the actual generated USD geometry and materials. Lighting
and tone mapping are Blender Cycles settings, so these are not Isaac Sim
screenshots. On the original Mac, Blender background rendering required access
outside the coding sandbox to initialize its graphics libraries; rendering
itself used Cycles on the CPU.

## Review findings still open

- The current color detector identifies the warmer skin as ball-colored
  pixels. The face-only preview produced a false ball detection. Ball tracking
  needs to distinguish the skin from the ball before these visuals are used
  in a task scene.
- The bundle builder does not yet reject missing material maps, and it reuses
  an existing bundle directory. Missing maps can produce an incomplete bundle
  or retain stale maps from an earlier generation.
- Integrate the approved visual geometry with the current one-piece
  fast-break figure and preserve that scene's physics before deployment.

## Checks performed

The four scripts were reviewed for Python 3.10 syntax. Local USD inspection
confirmed the body roots and collider dimensions, the ball's original collider,
mass, and launch velocity, and resolved texture references. Actual generated
USD assets were rendered and the face, hair, smile, jersey, and basketball were
reviewed locally. Automated tests and benchmarks were not run, as requested.
No VM deployment or live Isaac validation was performed.
