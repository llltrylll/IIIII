# Handoff: bake fixes (Claude, 2026-12-29)

Branch: `claude/restore-shadow-bake`. Code head: `ceff939`. Not merged into `master`.
Note: this branch was created before the no-new-branch rule was read.

## Changed behavior
- Restored the full-density shadow bake of 2026-12-25; projects saved by the "Fast" build use it too.
- "Recalculate shadows" updates every visible Texture Set that has a full bake.
- The eraser removes every painted channel, not only the ones enabled on the brush.
- Overlapping UVs: one whole UV island wins the shared texels. Mirrored halves joined at the
  seam count as two islands.
- Bake triangles keep their corners next to each other (same output, little or no speed gain).

## Tests
- Unit suite: 340 passed, 92 ignored (GPU).
- GPU bake tests on Vulkan (software driver): 14 passed.
- CI and Portable Windows RAR passed for `ceff939`.

## Unresolved
- Bake speed on the owner's machine (Vega 8, OpenGL) has not noticeably improved.
- The UV overlap fix has not been verified on the owner's mesh (the polygonal shadow artifact).
- Objects hidden inside a visible set get white AO after "Recalculate shadows"; recalculate
  again after showing them.

## Next task
- Owner validates the artifact with a full bake. If it remains, get the .fbx/.obj.
- Speed idea not yet tried: compact the ray work list to reduce idle SIMD lanes.
