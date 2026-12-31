# Full code review (started 2026-12-31)

Reviewer: Claude. Code reviewed: branch `claude/restore-shadow-bake` at `451bf0a`.
This file is updated as the review advances.

## Resumo (PT-BR)

Revisão do programa inteiro, área por área. Cada achado fica registrado aqui. Um achado só
vira correção depois de conferido no código.

## Progress

| Area | Main files | Lines (approx.) | Status |
|---|---|---|---|
| A. Painting, layers, masks, compositing | `engine.rs`, `engine/thumbs.rs`, painting shaders, `brushes.rs` | 11k | pending |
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

None recorded yet.
