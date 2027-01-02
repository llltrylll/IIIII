# Full code review (started 2026-12-31)

Reviewer: Claude. Code reviewed: branch `claude/restore-shadow-bake` at `451bf0a`.
F24 onwards: same branch at `5351597`.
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
- **Por corrigir, crítico:** ligar o "Ray traced preview" (F10) fecha o programa em OpenGL, o modo
  padrão no Windows (F42).
- **Por corrigir, crítico:** mudar o tamanho da textura faz o app fechar ou abrir outro projeto
  sem pedir para salvar (F24).
- **Por corrigir, crítico:** "Import mesh" e "Swap preview mesh" (menu File) apagam camadas sem
  perguntar (F25).
- **Por corrigir, crítico:** Backspace enquanto arrasta um ponto do Path fecha o programa (F26).
- **Por corrigir, importante:** Ctrl+Z num campo de texto desfaz a pintura (F27); depois de "Update
  model" dá para pintar em partes escondidas (F28); pontos do Path não arrastam com 3D e 2D abertos
  (F29); preenchimento por polígono no 2D falha em outros texture sets (F30); Smear com simetria
  borra para o lado errado (F31).
- **Anotado:** os demais (F3, F8 a F23, F32 a F41, F43 a F51) estão abaixo.

## Progress

| Area | Main files | Lines (approx.) | Status |
|---|---|---|---|
| A. Painting, layers, masks, compositing | `engine.rs`, `engine/thumbs.rs`, painting shaders, `brushes.rs` | 11k | done |
| B. Saving, loading, undo, data safety | `undo.rs`, `app/project_io.rs`, `app/texture_sets.rs`, `spp/`, `library.rs` | 11k | done (`spp/jp2.rs` and the test fixture are not reachable from the app and were not read) |
| C. UI shell, input, masks UI, selection | `app.rs`, `app/*` panels, `polyfill.rs`, `select.rs` | 11k | done |
| D. Viewport, post, path tracer, textures | `viewport.rs`, `post.rs`, `raytrace.rs`, `gpu.rs`, `textures.rs` | 9k | done (GPU pipeline setup in `viewport.rs` only skimmed) |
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

### F24 · critical · `confirmed` by GPU test · Changing the texture size makes the project look saved
`Engine::set_resolution` ends with `undo.clear()`. `UndoStack::state_serial()` is then 0, which is
also the saved serial of a freshly opened project, so `is_modified()` turns false. Open a project,
add or paint something, change **Texture Set tab (upper right) > Size**, then New, Open or Exit:
nothing asks to save, the work is discarded, and autosave writes no recovery copy. The test added a
layer, resized 2048 to 1024 and started a new project with no dialog. `rebuild_sets` clears the
history the same way. (On a never-saved new project F10 hides this.) Lowering the size also throws
away detail and the history of every set, with no confirmation and no undo.

### F25 · critical · `confirmed` by GPU test · "Import mesh" and "Swap preview mesh" delete layers silently
**File > Import mesh (FBX, OBJ)…** and **File > Swap preview mesh (keep layers)** (top left) are not
in the list of actions that ask for confirmation. `rebuild_sets` keeps only the texture sets it can
match by name or position; the layers of the other sets are dropped and the undo history is cleared.
Test: two sets with 3 layers each, swap to Rounded Cube: one set and 3 layers left, no dialog,
nothing to undo. "Update model (keep work)" does refuse in this case; these two entries do not.

### F26 · critical · `confirmed` by GPU test · Backspace while dragging a path point crashes
Path tool, single view (3D only or 2D only): hold the last point with the mouse and press Backspace.
`path_keys` removes the point while `path.drag` still holds its index, and the next frame panics
(`path_tool.rs:213`, index out of bounds). Unsaved work is lost.

### F27 · high · `confirmed` by GPU test · Ctrl+Z in a text field undoes the painting
`shortcuts` consumes Ctrl+Z, Ctrl+Y and Ctrl+Shift+Z before the `egui_wants_keyboard_input` guard
and before any widget runs. With a text field focused (layer name, search box, shader code), Ctrl+Z
removed a layer instead of undoing the typing. By reading, same cause: **Ctrl+S** in the Shader
Maker code editor (Shader Maker workspace, top of the window) saves the project, not the shader,
although the editor's Save button advertises Ctrl+S.

### F28 · high · `confirmed` by GPU test · "Update model" leaves hidden parts pickable and paintable
`update_model` builds the full BVH and then restores the hidden objects and sets without calling
`rebuild_visible_bvh()`. The parts stay invisible but rays still hit them. Test: hide an object,
**File > Update model (keep work)…**, paint over it: 460,444 texels went to the hidden object and
138,500 to the visible one. Without the update the hidden object got 0. Hiding and showing any part
again rebuilds the BVH and works around it.

### F29 · high · `confirmed` by GPU test · Path points cannot be dragged with 3D and 2D both open
`view_input` calls `path_input` for both views every frame. The view without the pointer passes
`cursor = None`, which sets `path.drag = None`. With the default side-by-side layout the dragged
point never moves; in a single view it moves.

### F30 · high · `confirmed` by GPU test · Polygon fill in the 2D view fails on later texture sets
`pick_triangle` uses `Topology::pick_uv` over the triangles of **all** sets and returns the first
hit, then `poly_fill` keeps only triangles of the active set. Where a later set's UVs overlap an
earlier set's (the usual case), hover and click do nothing. Test with two materials: set 1 filled,
set 2 did not. Box select in the 2D view may seed from the wrong set the same way.

### F31 · high · `confirmed` by reading · Smear with symmetry smears the wrong way
With UV or Screen projection (Screen is the default), `smear_mode` takes the last stamp of the
batch, which is the mirrored one, and applies its offset to the whole batch. The side under the
cursor smears in the mirrored direction.

### F32 · medium · `reported`, not tested · Preferences offer unsupported texture sizes
**Edit > Preferences > General > Resolution** offers 256 and 8192; the editor offers only 512 to
4096. The value is used at startup, for new projects and for new sets. 8192 needs far more memory
than the editor is designed for and may fail at every startup until the preference file is removed.

### F33 · low · `confirmed` by reading · Shortcuts act behind the confirmation dialogs
Delete, Ctrl+Z and others still change the document while "Save changes?" or "Recover unsaved
work?" is open.

### F34 · low · `confirmed` by reading · Point lights are not saved
The project stores the environment and the directional light but not the point lights
(Lighting panel). They are gone after a restart, and they carry over to the next project opened in
the same session.

### F35 · low · `confirmed` by reading · The HEX field in the color popup cannot be typed in
`color_button` rebuilds the text from the color every frame and only accepts 6 digits, so any edit
in progress is reverted. Only pasting over a full selection works.

### F36 · low · `confirmed` by reading · Diagnostic report includes the full project path
Ctrl+F1 / Ctrl+F2 reports and the technical panel's "Copy complete report" include the full path,
which usually contains the user's name. Worth knowing before attaching one to a public issue.

### F37 · low · `confirmed` by reading · Diagnostic report prints literal `\n`
Several strings use `\\n\` instead of `\n\`, so the file shows backslash-n and stray backslashes.

### F38 · low · `reported` · Path points survive loading another mesh or project
`self.path` is not cleared on load.

### F39 · low · `reported` · A path can paint through to the front of the mesh
Every point of the curve is projected to the screen, including points on the far side; the stamps
then land on whatever faces the camera there.

### F40 · low · `reported` · An MCP bake request can be left unanswered
Replacing the mesh during a bake drops the job without failing the waiting MCP request.

### F41 · low · `confirmed` by reading · The Controls help lists shortcuts that do not work
**Help > Controls** (top bar) says **X** toggles X symmetry: no such binding exists. It says
**Ctrl + RMB** changes size (horizontal) and hardness (vertical): it only changes hardness, with
horizontal movement. The working gestures, **X + RMB** for size and **Z + RMB** for stroke opacity,
are not listed.

### F42 · critical · `confirmed` by GPU test · Ray traced preview crashes on OpenGL
Turning on the ray traced preview (**F10**, or **View > Ray traced preview** in the top bar) panics:
`create_view` asks for an `Rgba8UnormSrgb` view of the color texture (`raytrace.rs`,
`RayTracer::render`). The OpenGL backend has no alternate view formats, so the engine creates its
textures without that view. OpenGL is the default backend on Windows. Unsaved work is lost.
By reading, the same panic happens on **every** backend with two or more texture sets: the copies
in `update_copies` are created with `view_formats: &[]` and then viewed as sRGB.

### F43 · low · `confirmed` by GPU test · Emission strength does not restart the ray traced preview
`view.emission` is sent to the shader but is not part of the accumulation key, so moving
**Preview > Emission** leaves the finished image as it was (or blends old and new samples).

### F44 · low · `confirmed` by GPU test · Ray traced image does not come back after hiding everything
`set_mesh` with nothing visible forgets `egui_id` but keeps the render target, and `ensure_target`
only registers an image when it makes a new target. Hide every part, show them again: the tracer
runs but the view stays rasterized until the viewport is resized.

(F43 and F44 were tested with a local workaround for F42.)

### F45 · low · `reported`, not timed · Visible bounds are recomputed on every 3D redraw
`render_3d_internal` walks every shown triangle for the light bounds each time the camera moves,
also with the key light off.

### F46 · low · `reported` · See-through areas still cast solid shadows
Neither shadow path looks at opacity. The raster shadow pass has no alpha test (`viewport.rs`,
"key shadow" pipeline; `fs_shadow_gl` in `view.wgsl`), and the ray tracer's shadow rays stop at the
first triangle whatever its alpha (`intersect(.., true)` in `pathtrace.wgsl`). A fully transparent
cut-out still blocks the light behind it.

### F47 · low · `reported` · Ray traced preview stays off while any point light is on
`view_ui.rs` only runs the tracer when no point light is enabled. The menu box stays checked and
nothing says why the view does not change. The code comment says it resumes "on release" of a
light, which is not what the condition does.

### F48 · low · `reported` · Ray traced preview ignores the "Transparent" background
`background()` in `pathtrace.wgsl` handles the solid color and otherwise shows the environment.

### F49 · low · `reported` · OpenGL: custom preview shaders get no key light shadow
The packed `key_shadow` returns 1.0 for a custom shader (`view_shader_source`, deliberate: the
texture slot holds world position). Nothing tells the user, and other backends do show the shadow.

### F50 · low · `reported` · A very small HDRI crashes the app
`EnvBaker::upload` always creates 6 radiance mips. An image under 32 pixels wide cannot have that
many, so **Load HDRI file** with such a file fails GPU validation and panics. Not a normal file size.

### F51 · low · `reported` · Channel views are a little brighter than the stored values
`view.wgsl` shows a value `v` as `v * v` and lets the sRGB target encode it, which only approximates
the curve: 0.50 appears as gray 137 instead of 128, 0.80 as 209 instead of 204.

### Checked and not a bug
- Painting with the brush does **not** reach hidden objects or sets in normal use: the stamp
  triangles come from the visible BVH (GPU test: 0 texels on the hidden object). Only F28 breaks it.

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

## UI probes (F24 to F30)

Throwaway tests that drive the real app headless (egui_kittest, OpenGL on llvmpipe). Software
evidence only, not run on the owner's machine. The tests are not committed.

## Automated pass

`cargo clippy` with the `correctness`, `suspicious` and `perf` groups over the whole program and
tests: style and micro-performance warnings only, no defect.
