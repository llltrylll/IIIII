# Handoff: bake fixes (Claude, 2026-12-29)

Branch: `claude/restore-shadow-bake`. Code equals `7c4d433`. Not merged into `master`.
Note: this branch was created before the no-new-branch rule was read.

## Changed behavior
- Restored the full-density shadow bake of 2026-12-25; projects saved by the "Fast" build use it too.
- "Recalculate shadows" updates every visible Texture Set that has a full bake.
- The eraser removes every painted channel, not only the ones enabled on the brush.
- Reverted: the "one UV island wins each overlap" change (`f8aca75`, `ceff939`). After it the
  owner saw banded shadows inside the anubis head (screenshot, 2026-12-29). Cause not confirmed
  on his mesh; do not reapply without that mesh.
- Bake triangles keep their corners next to each other (same output, little or no speed gain).

## Tests
- After the revert the code is identical to `7c4d433`, whose CI and Portable Windows RAR passed
  (run 52438901928).

## Unresolved
- Bake speed on the owner's machine (Vega 8, OpenGL) has not noticeably improved.
- The polygonal shadow artifact on overlapped UVs (box face) is open again.
- Whether the banded shadows are gone without the reverted change is waiting for the owner.
- Objects hidden inside a visible set get white AO after "Recalculate shadows"; recalculate
  again after showing them.

## Next task
- Owner checks the anubis head on the `7c4d433` build. Get the anubis .fbx/.obj before any
  further change to bake output.
