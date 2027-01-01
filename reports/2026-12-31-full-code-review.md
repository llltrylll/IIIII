# Full code review (started 2026-12-31)

Reviewer: Claude. Code reviewed: branch `claude/restore-shadow-bake` at `451bf0a`.
This file is updated as the review advances.

## Resumo (PT-BR)

Revisão do programa inteiro, área por área. Cada achado fica registrado aqui. Um achado só
vira correção depois de conferido no código.

A partir de F6 o pedido do dono foi **só procurar e anotar**; as correções ficam para depois.

Até agora:
- **Corrigido:** duplicar uma pasta criava uma pasta vazia (F1).
- **Corrigido:** cada Ctrl+C numa camada pintada deixava uma textura presa na memória de vídeo (F2).
- **Corrigido:** o controle "Blend sharpness" (Tri-planar) não fazia nada (F4).
- **Corrigido:** no OpenGL, um texture set não selecionado podia recompor com a imagem do Fill errada (F5).
- **Por corrigir, mais importante:** o trabalho recuperado depois de um travamento fica sem cópia
  em disco até 10 edições (F6).
- **Por corrigir:** o autosave roda travando a janela a cada 10 edições (F7).
- **Anotado:** os demais (F3, F8 a F15) estão abaixo.

## Progress

| Area | Main files | Lines (approx.) | Status |
|---|---|---|---|
| A. Painting, layers, masks, compositing | `engine.rs`, `engine/thumbs.rs`, painting shaders, `brushes.rs` | 11k | done |
| B. Saving, loading, undo, data safety | `undo.rs`, `app/project_io.rs`, `app/texture_sets.rs`, `spp/`, `library.rs` | 11k | done (`spp/jp2.rs` and the test fixture are not reachable from the app and were not read) |
| C. UI shell, input, masks UI, selection | `app.rs`, `app/*` panels, `polyfill.rs`, `select.rs` | 11k | pending |
| D. Viewport, post, path tracer, textures | `viewport.rs`, `post.rs`, `raytrace.rs`, `gpu.rs`, `textures.rs` | 9k | pending |
| E. Material graph and presets | `graph/`, `presets.rs`, graph and shader UI | 11k | pending |
| F. Import, export, MCP, startup, other UI | `import.rs`, `mesh.rs`, `export.rs`, `mcp*.rs`, `main.rs` | 12k | pending |
| G. Baking | `bake.rs`, `bake.wgsl`, `bvh.rs`, `bake_cache.rs`, `cage.rs` | 12k | pending |

Test-only files (`preview_test.rs` and the other `*_test.rs` files) are not reviewed line by line.

## How findings are marked

- Severity: **critical** (data loss or crash), **high** (wrong result), **medium** (performance or
  memory), **low** (minor).
- Status: `reported` (found by a reading pass, not yet double-checked), `confirmed`,
  `fixed <commit>`, `rejected` (checked and not a bug).

## Findings

### F1 · high · `fixed 22aa740` · Duplicating a folder produced an empty folder
`Engine::duplicate_layer` pointed each copy at its new parent while walking the block from the
bottom. A folder sits above its contents, so its copy did not exist yet: the copied layers stayed
in the original folder and the "copy" came out empty. Covered by
`duplicate_folder_keeps_the_copies_inside_the_copy`. Projects already saved with this keep the
layers in the original folder; they can be dragged where wanted.

### F2 · medium · `fixed b093481` · Layer copies leaked GPU textures
`copy_layer` registered an egui thumbnail for every copy, including the clipboard's. Replacing the
clipboard dropped the layers without freeing the registration, so each Ctrl+C on a painted layer
kept one color channel alive (16 MiB at 2048). A paste into a set of another size also showed the
thumbnail of the texture from before the resample. Covered by
`copied_layers_get_thumbnails_only_in_the_stack`.

### F3 · medium · `confirmed`, not changed · Mesh maps stay on the GPU for parked texture sets
The five packed map textures (`MAP_FORMATS`: RGBA8, RGBA16F, RGBA8, RGBA16F, RGBA8) take 112 MiB
per set at 2048. `release_inactive_working_set` does not release them, so a baked six-set document
holds 672 MiB of maps, about half of the app's own GPU estimate (1.35 GB). On an integrated GPU
this is system RAM. A fix needs a CPU-side copy (or the bake cache) to restore them on a set
switch, so it is a design change, not a patch.

### F4 · medium · `fixed 7500d2c` · "Blend sharpness" had no effect
`Engine::layer_uniform` wrote the fill's tri-planar sharpness into `gx[2]` and then assigned the
whole `gx` vector, so the shader always got 0 and used exponent 1. Saved fills now render with
their stored value (default 4): axis seams look sharper than before; setting 1 gives the old look.
Covered by `triplanar_blend_sharpness_changes_the_fill`.

### F5 · high · `fixed 5351597` · Parked texture sets composited wrong on OpenGL
`fs_layer_gl_core` and `fs_layer_gl_extra` derived the output UV from the position map, which is
1x1 for a parked set that samples no surface data. UV-projected fill images (and per-part
variation) were then read at the wrong place: 48,858 of 65,536 bytes differed in the test
`parked_sets_composite_uv_fills_like_active_ones` (run it with `WGPU_BACKEND=gl`). Export
composites a parked set only when it is dirty, so by reading the code a wrong result could also
reach exported files (not tested).

### F6 · high · `confirmed` by reading · Recovered work has no disk copy for 10 edits
`open_project_prepared` deletes the recovery file as soon as it is opened. The autosave marker
stays equal to the undo serial, so `autosave_if_due` writes nothing until `autosave_every`
(default 10) new edits. A second crash before that loses the recovered work. Possible fix: delete
the old recovery file only after this session has written its own autosave or a real save.

### F7 · medium · `confirmed` by reading, not timed · Autosave blocks the window
`autosave_if_due` calls `write_project` on the UI thread: every painted texture of every set is
read back from the GPU, compressed and written, by default every 10 edits, right after a stroke is
released. Expect a periodic freeze that grows with texture sets and layers. Workaround for the
owner: Edit > Preferences…, raise "Every" or turn autosave off (then there is no crash recovery).

### F8 · low · `confirmed` by reading · History limit drops the wrong redo step
`UndoStack::enforce_limits` uses `redo.pop()`, which removes the step that would be redone next,
not the farthest one; later redo steps then apply without it. Needs pending redo steps and a
lowered history budget.

### F9 · low · `confirmed` by reading · "Black mask" is forgotten on reopen
`Mask::black_base` is not saved. After reopening a project, a mask layer added to an untouched
black mask starts as Multiply instead of Add, so it appears to do nothing.

### F10 · low · `confirmed` by reading · A new project starts as "modified"
`NewProject` records the saved marker before `load_mesh` bumps the settings serial, so the title
shows `*` and closing asks to save an untouched project.

### F11 · low · `reported` · Save is not flushed to disk
`write_project` renames the temporary file over the project without `sync_all`. A power cut just
after saving could leave a damaged file.

### F12 · low · `reported` · A load that fails halfway keeps the old file path
If `open_project_prepared` fails after the mesh was replaced, `project_path` still names the
previous project, so Ctrl+S would overwrite it with a partial document. Payloads are validated
first, so this needs a disk read error.

### F13 · low · `reported`, not tested · Smart-mask thumbnails of hidden layers
`fs_mask_source` sizes its UV from the mesh maps while the thumbnail renders at 512, so a mask
that is not cached (hidden layer) would show a crop.

### F14 · low · `confirmed` by reading · Large mask blur differs at 4096
The blur kernel is capped at 64 texels each side. At 4096 (scale 2) a radius above 32 is cut
short, so the mask does not match the 2048 look.

### F15 · low · `reported` · Recovery files accumulate
Every launch leaves an `autosave-<pid>.lock`, and only the newest stale autosave is ever offered;
older ones stay in the data folder.

### F16 · low · `reported` · No fallback where float render targets are missing
The fill-variation noise cache (`R32Float`) and the bake UV pass (`Rgba32Float`) are created as
render targets without a fallback. On an OpenGL driver where wgpu does not report them as
renderable, both are validation errors, which wgpu turns into a panic. Seen in the test
environment (software OpenGL); the likely cause is a driver that does not list the float
color-buffer extension. The owner's machine bakes, so it is not affected today; it matters for a
hardware change.

### F17 · high · `confirmed` by reading · A smart material with a black mask comes back fully white
A black mask is a black paint base; generators and mask layers added to it use **Add**. Saving a
smart material drops the paint, and applying it always creates a **white** base
(`app/smart_io.rs`, `apply_smart`). White plus Add is white everywhere, so the whole mask is lost
and the layer covers the entire model. Where: right-click a layer or folder in Layers → Save as
smart material; apply from the shelf's Smart materials.

### F18 · low · `confirmed` by reading · Deleting from the shelf has no confirmation
"Delete" on a saved smart material and "Delete download" on a library material (shelf right-click)
remove the files at once, with no undo.

### F19 · low · `confirmed` by reading · `.spp` import can discard edits
Opening a `.mpaint` checks that the document did not change while it loaded; the Substance
Painter import (`app/spp_open.rs`) does not, so edits made while it reads are replaced.

### F20 · low · `reported` · `.spp` import ignores per-mesh layer limits silently
Layers limited to some meshes (geometry mask) are rebuilt without the limit, and the import report
does not say so.

### F21 · low · `reported` · A damaged `.spp` can abort the app
`spp/assbin.rs` allocates from the face count read from the file before checking it.

### F22 · low · `confirmed` by reading · Library thumbnails are never released
Every thumbnail scrolled past in File > Asset library stays as a 256 px GPU texture until the app
closes (about 256 KB each; the catalogs hold thousands).

### F23 · low · `confirmed` by reading · A switched-off channel can come back through undo
"Channels" switches (Project panel) are stored per layer. Undoing an older layer action restores a
layer with its old flags, so that layer writes the channel again although it shows as off.

## GPU tests on OpenGL (software renderer)

The full `--ignored` suite was **not** completed on OpenGL (it stalled in a live bake preview test
and was stopped), so OpenGL results here are partial. Three failures were examined:

- `emission_paints_glows_and_exports`: test mistake, not an app bug. The test fills the brush
  uniform with the `NEAR`/`FAR` constants while the camera projection uses `OrbitCam::clip_planes()`.
  OpenGL compares linear depth, so the Screen brush paints nothing in the test. With the camera's
  planes (what the app passes) it passes. It fails the same way before this review's fixes. Other
  GPU tests that build the uniform by hand have the same mistake.
- `layer_thumbnails` and `fill_variation_noise_cache_matches_inline_and_invalidates_on_change`:
  the F16 validation errors, in code the fixes did not touch.

## Automated pass

`cargo clippy` with the `correctness`, `suspicious` and `perf` groups over the whole program and
tests: style and micro-performance warnings only, no defect.
