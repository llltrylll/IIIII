# Handoff: bake (Claude, 2026-12-29)

Branch: `claude/restore-shadow-bake`. Not merged into `master`.
Note: this branch was created before the no-new-branch rule was read.

## Current state
- The bake code (bake.rs, bvh.rs, cage.rs, shaders) is identical to `6d4a3a0`, the build the
  owner confirmed as good (run 52249266029).
- Still on top of it: "Recalculate shadows" covers every visible baked set (`813ab94`) and the
  eraser removes every painted channel (`563efd3`). The owner has not validated these since the
  rollback.

## Rolled back
The owner reported that shadow calculation regressed.
- `7c4d433` (bake triangle layout and BVH padding, meant as a speed-up). Same output on the
  software drivers used for testing, no speed gain on the owner's machine (Vega 8, OpenGL), and
  the first polygonal shadow artifact was reported on the first build that had it. Likely cause,
  not proven.
- `f8aca75`, `ceff939` (one UV island wins each overlap). A misdiagnosis of that artifact; the
  owner then saw banded shadows inside the anubis head.
The builds of `7c4d433` and `ceff939` were deleted at the owner's request.

## Unresolved
- Bake speed: the original goal. Nothing tried so far made it faster on the owner's machine.

## Next task
- Do not change bake output without the owner's mesh and a check on his OpenGL driver: matching
  maps on Mesa were not enough.
