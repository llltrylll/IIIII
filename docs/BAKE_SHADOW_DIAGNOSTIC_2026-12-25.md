# Bake and directional-shadow diagnostic — 2026-12-25

Branch: `gpt/mt-current-brush-model-lighting-20261223`

## Directional shadow button

The Project Settings action previously changed the 3D viewport to `ViewMode::ShadowVisibility` before requesting a shadow-map rebuild. That made the control behave like a diagnostic-view switch rather than a simple refresh action.

Commit `98edea1aab3999afd817d34afe0afa2013970ddf` changes it to:
- keep the current viewport mode (normally Material);
- call `ViewRenderer::request_shadow_recalculation()`;
- show queued/completed feedback after the viewport submits the directional shadow pass.

The separate `View > Shadow Visibility` diagnostic mode remains available.

**Important architecture distinction:** this operation redraws the real-time directional shadow map used by the 3D viewport. It does not invoke `PainterApp::start_bake` or `GpuBaker`, and it does not rebake AO, cavity, thickness, sky exposure, or other mesh maps. The current mesh-map bake pipeline does not contain a baked directional-key shadow map.

Relevant implementation:
- `src/app/project_settings_ui.rs`: user action and feedback.
- `src/viewport.rs`: `request_shadow_recalculation`, shadow cache invalidation, and the `key shadow` render pass.
- `src/app/view_ui.rs`: feedback after the renderer consumes the request.

## User diagnostic snapshot

- Adapter: AMD Radeon Vega 8, OpenGL 4.6 Compatibility.
- Mesh: Rounded Cube, 8,112 triangles, 1 part.
- Resolution: 2048².
- Quality: Standard.
- Rays per texel: 138 (worst-case budget).
- Bake elapsed: 6.237411 s.
- Baked maps: 13 (`0x1fff`).
- Persistent application-side allocation estimate for the active set: 403,128,846 bytes.
- UI CPU EMA: 3.307 ms; frame callback interval: 53.301 ms (18.76 callbacks/s).

For low-poly baking, the Standard preset currently uses AO 64, thickness 32, and sky 32 rays. The total budget is 1 projection ray + 64 AO/cavity rays + 9 possible buried-probe rays + 32 thickness rays + 32 sky rays = 138.

The existing Draft preset uses AO 16, thickness 8, and sky 8, giving a 42-ray worst-case budget. This is about 69.6% fewer ray samples than Standard. This is a useful A/B test before changing Standard defaults; it is not proof that wall time will scale linearly.

## Memory caution

`src/bake.rs` documents a working-texture budget of about 240 bytes per texel at the maximum working resolution. That corresponds to roughly 1 GiB at 2048² and 4 GiB at 4096². This is a code-side working-set estimate, not measured peak telemetry. The 403 MB figure in the user's snapshot is an application-side texture-set estimate and does not establish the complete transient bake peak.

## Validation status

- Source inspection completed.
- Project Settings action changed and committed.
- No CI run or combined status was returned for commit `98edea1aab3999afd817d34afe0afa2013970ddf`.
- Local build/test was not run in this environment; the container could not resolve `github.com`.
- The new button behavior therefore remains unverified on Windows/Vega 8.
- Bake performance has not yet been changed. The next useful measurement is an A/B bake of the same mesh and resolution using Draft and Standard, followed by a pass-level timing/temporary-memory profile before changing map quality or GPU scheduling.
