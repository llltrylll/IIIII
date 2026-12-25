# First-run Bastion tutorial — continuity notes

Branch: `gpt/mt-current-brush-model-lighting-20261223`

## Current implementation

The permanent viewport shortcut card and its F4 toggle have been removed. The replacement is a small, four-panel, skippable comic tutorial shown on the first launch in the Paint workspace.

The tutorial content covers:
1. Short introduction from Bastion.
2. Paint and Eraser tools: `1` and `2`.
3. Brush size and stroke opacity: `X + RMB` and `Z + RMB`.
4. Paint on the 3D model or UV view, with basic navigation reminders.

Each panel has a Bastion pose, a short speech bubble, a direct UI target, a pulsing highlight, and navigation controls. “Pular tutorial” and the final “Começar a pintar” action both finish the tutorial.

## Persistence

`src/app/prefs.rs` adds `tutorial_seen` to `preferences.json`, defaults it to false for older preference files, and serializes/deserializes it. Closing or skipping the tutorial updates both the live and applied preference snapshots and saves immediately. This is independent of the current project.

## Bastion source and pose pipeline

Source model:
- `assets/tutorial/bastion/bastion_v13.bbmodel`
- one embedded 1024×1024 atlas
- 560 cuboids, 142 groups, 14 Blockbench clips (including idle and several expression/eye clips)

Build-time renderer:
- `scripts/render_bastion_tutorial.py`
- evaluates authored Blockbench keyframes and the outliner hierarchy;
- keeps the model's zero-thickness facial detail planes (eyes, mouth, muzzle plates);
- maps the embedded atlas onto the rendered faces;
- adds modest tutorial-specific acting rotations on top of the source animations;
- emits `assets/tutorial/generated/bastion_idle.png`, `bastion_happy.png`, `bastion_surprised.png`, and `bastion_annoyed.png`;
- refuses to continue if the four PNGs are byte-identical.

The application only loads the four final PNGs as static egui textures. It does not run Blockbench animation or add continuous 3D character rendering to the viewport.

## Relevant source files

- `src/app/tutorial.rs`: panel content, comic layout, target cut-outs, step navigation, skip/completion persistence.
- `src/app.rs`: tutorial state, per-frame target capture reset, startup gate, toolbar target capture, and tutorial invocation.
- `src/app/view_ui.rs`: 3D viewport target capture; legacy shortcut overlay removed.
- `src/app/prefs.rs`: persistent `tutorial_seen` preference.
- `.github/workflows/portable-windows.yml`: Python/Pillow pose generation, temporary preview artifact, generated PNG commit, shader validation, optimized Windows build, RAR creation and integrity test.
- `.github/workflows/ci.yml`: generate PNGs before compilation so `include_bytes!` sources exist.

## Recorded implementation commits

- `d1e7e429e42c5740bed471b13e7db389be4675c8` — initial Bastion pose renderer.
- `c92dfb873f4571af81c6961f6cbea767297df642` — persistent first-run preference.
- `1fe5691a411fb6c85eb78dee673f903b57f205b7` — tutorial state and UI target capture.
- `d34b8fea3b32bafa23ec842bd1087ec22dbc355c` — remove permanent viewport shortcut overlay.
- `bb520748f270cd463c15ae38e1649168b67b18d2` and `b61f405f8759756cf9ab9aa525a57d6d500f0711` — comic tutorial UI and import cleanup.
- `87d5697745656c455d9ec6c95c74690c04c0b480` — initial Windows pose generation workflow.
- `e0c60fe8e7b1a618b314af86f951f98a73756983` — upload pose preview and rebase generated asset commit.
- `373728eb9998268edf6de5949342e33d9cb195c2` — fix missing closing brace after legacy overlay removal.
- `4bbb68964b211e6a06a00dad3cc359d7d7f1e05b` and `3424aa001ceb6864bd3b0d8709cde9430b40d1da` — texture-aware renderer and camera initialization.
- `ba08d167632c3d0f5f9cea07229d001b5905444f` — keep valid zero-thickness head/detail planes.
- `fcf75469a06264d9f554dd4a6e9932823db1f54d` — ensure changes to the renderer trigger a Windows package rebuild.

Generated pose commit is created by the Windows workflow after rendering. Verify the latest branch tree rather than assuming its generated-asset commit SHA.

## Validation status

- The renderer successfully generated four distinct textured images in the Windows workflow; preview artifact ID `17865270169` from an earlier run was superseded by artifact `17865270169`? Check the latest run artifacts before using a preview.
- Current portable Windows workflow run: `51827016702` (head `ba08d167632c3d0f5f9cea07229d001b5905444f`). At last update, pose generation and upload completed; generated PNGs were committed; Rust dependency cache was restored and shader validation was underway.
- Current CI workflow run: `51827016817`. Pose generation passed; the Windows Rust build was running.
- No new RAR is considered delivered until the optimized build, package audit, WinRAR archive test, and upload artifact all succeed.
- The four preview images were inspected: textured, visibly non-identical, model's head and facial planes present. The camera is a three-quarter angle; a more frontal angle may be considered later, but do not delay the first test package for cosmetic changes.

## Remaining checks

1. Confirm shader validation and both Rust compile paths.
2. Confirm all tests pass.
3. Confirm optimized build succeeds.
4. Confirm portable folder contains exactly the OpenGL and Vulkan executables.
5. Confirm WinRAR's RAR integrity test passes and the artifact uploads.
6. Download and verify the exact RAR artifact before sharing a sandbox link.
7. On the app, test first launch, skip, completion, app restart, and an old preference file without `tutorial_seen`.
