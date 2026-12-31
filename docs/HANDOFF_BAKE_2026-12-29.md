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

## Faster ray loop (2026-12-30)
- `cs_occlusion_stream` in bake.wgsl: the rays of `cs_occlusion`, one stream per texel. A lane
  starts its next ray as soon as one ends, and lanes gather at BVH leaves before triangles are
  tested, so a 64-wide wave waits far less.
- On by default. Bake window > Quality > "Faster shadow calculation (new)"; unchecked runs
  `cs_occlusion`, which is unchanged.
- Maps are byte-identical to the plain loops on llvmpipe, OpenGL and Vulkan
  (`bake_stream_rays_match_the_plain_loops`).
- The owner reports about 30-40% faster on Vega 8 (OpenGL). His snapshot of that build showed
  23.9 s for one 2K set.

## Keeping the GPU busy (2026-12-30, awaiting the owner's numbers)
- The owner saw low GPU usage. On OpenGL, side-by-side occlusion tiles of a frame now go out as
  one dispatch, so the GPU drains once per batch instead of once per 64x64 tile.
- `gl_tile_budget` aims at 56-66 ms frames instead of 36-40 ms. An earlier, stronger pacing
  change (945cda0, 70-100 ms) was reverted: he saw lag and no gain. Revert if he reports lag.
- Diagnostics > BAKE REPORT now shows surface_done_seconds, ray_tracing_done_seconds,
  ray_tracing_ui_frames and ray_tracing_dispatches. Use them before tuning further.
- Not measured on his GPU. llvmpipe shows no change in time; maps are unchanged.
- The `--ignored` GPU bake tests fail on llvmpipe OpenGL for their own device setup
  (Rgba32Float not renderable); run them with WGPU_BACKEND=vulkan.

## Next task
- Read the four timing lines from his next snapshot. Hybrid CPU tracing is not worth it before
  that: the Vega 8 shares memory and power with the CPU.
- Keep `cs_occlusion`, `intersect`, `buried` and the stream in step while both exist.
- Do not change bake output without the owner's mesh and a check on his OpenGL driver: matching
  maps on Mesa were not enough.

## File > Update model (2026-12-30, src/app/model_update.rs)
- Re-reads an FBX/OBJ: layers stay with their texture set name, camera, hidden parts and ID
  sources stay, all mesh maps are baked again.
- Refuses when an old set name is missing (`Import mesh` still drops it silently), and lists the
  sets whose old UV triangles are gone.
- Keeps the old normalization when the two files share geometry, so 3D projections don't shift.
- Paint is not reprojected: after a UV change it stays where it was in UV space.
- Part ID colors follow part order, so ID masks on mesh parts can move after adding parts. Vertex
  color IDs don't.
- Tests: `model_update` unit tests and `update_model_keeps_the_layers` (ignored, app harness).
  Not tried by the owner yet.

## Finer ray tree (2026-12-30, evening)

Changed: the bake uploads `Bvh::build_for_bake` (leaves of up to 2 triangles,
was 4). Shader unchanged. Picking and cage trees unchanged. The UV draw order
of stacked faces still comes from `Bvh::build_ordered`, so the same face wins
each texel as before. The report gains `ray_tracing_tiles`.

Checked here (llvmpipe): 512px maps byte-identical to f5816e5 on Vulkan and
OpenGL, on the synthetic mesh and on a stacked-UV variant; unit and GPU bake
tests pass. Ray time on llvmpipe did not change. A count of node and triangle
tests says about 40% fewer triangle tests for 8% more nodes; a 64-lane wave
model says 5-25% less ray time, depending on the cost of a triangle test.

Not measured on the owner's GPU. Compare with his f5816e5 report: anubis,
31,633 triangles, 2048, ray_tracing_done_seconds 18.88, elapsed 19.78. If it is
not faster, set BAKE_MAX_LEAF to 4. Coincident triangles may resolve ties
differently than before.

Next: read `ray_tracing_tiles` against `ray_tracing_ui_frames`; a few tiles per
frame means the pacing budget is stuck low.

### Owner result for the finer tree (2026-12-30 23:42, Vega 8, OpenGL)

anubis, 31,633 triangles, 2048: elapsed 17.81 s (was 19.78), ray part
17.44 s (was 18.12, about 4% less: below the estimate). 998 ray tiles over 347
frames, about 3 per frame. The owner's goal is 10 s with no quality loss.

Next: he runs the same bake with "Material Painter (Vulkan).exe" (already in
the package). The disk cache key does not include the backend, so he clears
the bake cache first.

## Ray stack in groupshared memory (2026-12-31)

The owner rejected Vulkan (very laggy on his machine for everything), so the
Vulkan test above is dropped: OpenGL stays the target.

Found by compiling `cs_occlusion_stream` for gfx9/raven with RADV (null
winsys, `RADV_FORCE_FAMILY=raven`, pipeline statistics): 148 VGPRs, so one
wave per SIMD, with 64 of them being the private stack. Changed: the stack is
now `var<workgroup>` (32 levels, two 16-bit node indices per word, 4 KB):
84 VGPRs, three waves, 1665 instructions against 2308. Trees over 65536 nodes
use one index per word (8 KB); trees deeper than 32, or a card that refuses
the shader, use the plain loops. The report prints `ray_stack=`.

Checked here (llvmpipe): 512px maps byte-identical to the previous build on
Vulkan and OpenGL (plain and stacked-UV meshes); packed, wide and plain agree;
unit and GPU bake tests pass.

Not measured on the owner's GPU, and his driver's compiler is not RADV.
Compare with his last report: ray part 17.44 s, elapsed 17.81 s (goal 10 s).
If there is no gain or an artifact appears, unticking "Faster shadow
calculation (new)" returns to the plain loops. Not expected to gain much on
NVIDIA, Intel or RDNA; untested there.
