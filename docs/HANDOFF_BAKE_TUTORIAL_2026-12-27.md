# Handoff — tutorial and AO bake (2026-12-27, Claude → GPT)

Branch: `gpt/fix-bake-tutorial-responsive-20261225`

## Owner requests
- Fix the first-run tutorial and the bake ("looks terrible").
- AO produces artifacts depending on the object.
- Latest: "the best bake so far was from this branch, but the shadow recalculation did not have my bake" (wording unclear — see Open).

## Changed
- Tutorial: card was laid out horizontally (Frame inherited the parent layout), was dimmed by its own overlay, and clipped long steps. It now stacks vertically, paints above the dim layer and grows with its text. Checked on offscreen screenshots of all 7 steps.
- Prefs: `tutorial_version` was clamped to 10 on load while the current version is 11, so the tutorial reopened every launch.
- AO (low-poly self-bake): with stacked UVs the last rasterized triangle owns the texel, so a face buried inside the model could paint black/white shards over the visible one. Stacked faces are now drawn from buried to exposed (`uv_draw_order_cancellable`). Unit test: `stacked_uvs_draw_the_visible_face_last`. Verified visually on a private test model with stacked UVs.

## Tests
- Passed: the new unit test; tutorial screenshot run (temporary test, not committed).
- Added prep cost measured in the dev profile: 0.5 s for a 15k-triangle model, 0.8 s for a 101k worst case with every face stacked.
- Not done at commit time: full `cargo test`, `-D warnings` build, ignored GPU bake tests, anything on Windows/OpenGL.

## Open
- **Ask the owner what "shadow recalculation did not have my bake" means.** Facts: on this branch `Recalculate shadows` (Project panel) rebakes only AO, using the current bake settings and visible geometry, and only when the set already has a bake (otherwise it runs a full bake). Project files do not store baked maps; they are re-baked or loaded from cache on open only if `bake_on_load` is on. Another branch has a different button that only refreshes the viewport's directional shadow (see `BAKE_SHADOW_DIAGNOSTIC_2026-12-25.md`).
- Not yet compared: AO from a full bake vs AO-only recalculation (should match; unverified).
- The bake cache key includes bake source code, so a new build re-bakes instead of reusing old maps.
- Some flat grey patches on the test model come from zero-area UV faces in the model itself (fix in Blender's UV Editing).
- Bake speed on the owner's machine was not investigated.

## Follow-up: "bake is slow and stutters, the best version was smooth"

Owner-confirmed: the AO artifacts are gone. New complaint: speed and stutter.

- The two diagnostics they compared are not like for like. New build: `from_cache=false` (fresh bake, 15.9 s for the active set, frame callbacks about 13 fps). Earlier build: `from_cache=true` ("Loaded 13 cached mesh maps"), so it did not bake; the 13.2 s it reports is the time of its original bake.
- The cache key includes the baker source, so every build that changes it re-bakes each model once.
- A/B of the draw-order change on a private test model (software GPU): no difference on sets without stacked UVs; +4% and +9% on the two heavily stacked sets (visible faces trace longer rays than buried ones); about +3% over all five sets, plus under 0.5 s of prep.
- OpenGL scheduling is unchanged since the earlier build (`GL_MAX_TILES_PER_PUMP = 2`; one tile was tried and reverted in `0f5a7ee`).
- Next: have the owner load the same model a second time in the new build. It should say "Loaded ... cached mesh maps" and be smooth. If it bakes again, the cache is the bug. If only fresh bakes stutter, that is the existing OpenGL pacing and needs its own task, measured on the owner's GPU.

## Follow-up: FPS drops during bake, "could be faster"

- Ray traversal (`intersect` in `bake.wgsl`) now descends straight into the near child instead of pushing it and testing its box a second time. All five packed maps of a private 15k-triangle model are byte-identical; total bake time went from 168 s to 141 s on a software Vulkan GPU (16% less). Not measured on real hardware.
- OpenGL pacing: tiles are now 64² and the number per frame follows the frame time (`gl_tile_budget`, 2 to 32, aiming near 30 fps) instead of a fixed two 128² tiles. It starts at half the old work per frame. Unit-tested and the GL adapter bake tests pass; the actual fps on the owner's GPU is unverified. Smoother frames can cost some total time.
- Passed locally: 335 tests, 10 ignored Vulkan bake tests, 2 ignored OpenGL adapter tests.
