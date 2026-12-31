# Full code review (started 2026-12-31)

Reviewer: Claude. Code reviewed: branch `claude/restore-shadow-bake` at `451bf0a`.
This file is updated as the review advances.

## Resumo (PT-BR)

Revisão do programa inteiro, área por área. Cada achado fica registrado aqui. Um achado só
vira correção depois de conferido no código.

Até agora:
- **Corrigido:** duplicar uma pasta criava uma pasta vazia (as cópias ficavam na original).
- **Corrigido:** cada Ctrl+C numa camada pintada deixava uma textura presa na memória de vídeo.
- **Anotado, não mexido:** os mapas de bake ocupam 112 MiB de vídeo por texture set, mesmo
  nos que não estão abertos.

## Progress

| Area | Main files | Lines (approx.) | Status |
|---|---|---|---|
| A. Painting, layers, masks, compositing | `engine.rs`, `engine/thumbs.rs`, painting shaders, `brushes.rs` | 11k | in progress: `engine.rs` read |
| B. Saving, loading, undo, data safety | `undo.rs`, `app/project_io.rs`, `app/texture_sets.rs`, `spp/`, `library.rs` | 11k | pending |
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

## Automated pass

`cargo clippy` with the `correctness`, `suspicious` and `perf` groups over the whole program and
tests: style and micro-performance warnings only, no defect.
