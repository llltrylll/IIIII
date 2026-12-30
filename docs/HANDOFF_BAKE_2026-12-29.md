# Handoff: bake (Claude, 2026-12-30)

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

## Faster ray loop (2026-12-30, awaiting the owner's numbers)
- `cs_occlusion_stream` in bake.wgsl: the rays of `cs_occlusion`, one stream per texel. A lane
  starts its next ray as soon as one ends, and lanes gather at BVH leaves before triangles are
  tested, so a 64-wide wave waits far less.
- On by default. Bake window > Quality > "Faster shadow calculation (new)"; unchecked runs
  `cs_occlusion`, which is unchanged.
- Maps are byte-identical to the plain loops on llvmpipe, OpenGL and Vulkan
  (`bake_stream_rays_match_the_plain_loops`).
- Speed is not proven. On llvmpipe (8 lanes, CPU) it is about 10-15% slower. A wave64 cost model
  gave about 1.6-2x on ray traversal; the model is an estimate, not a measurement.

## Next task
- Compare the owner's bake times with the option on and off (Vega 8, OpenGL). If it is not
  faster there, remove `cs_occlusion_stream` and the option. If it is, keep one of the two.
- Keep `cs_occlusion`, `intersect`, `buried` and the stream in step while both exist.
- Do not change bake output without the owner's mesh and a check on his OpenGL driver: matching
  maps on Mesa were not enough.
