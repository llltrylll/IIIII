# First-run tutorial — continuity notes

Branch: \`gpt/mt-current-brush-model-lighting-20261223\`

## Implementation

A small, skippable, three-step comic tutorial appears on the first launch in the Paint workspace.

- Bastion is one static transparent PNG portrait: \`assets/tutorial/bastion/bastion_portrait.png\`.
- No 3D model, rig, animation playback, or renderer is included in the application.
- Step 1 introduces Bastion.
- Step 2 points to the left toolbar and explains \`1\` (Pincel) and \`2\` (Borracha).
- Step 3 points to the top brush controls and explains \`X + botão direito\` (tamanho) and \`Z + botão direito\` (opacidade), then tells the user to drag on the model or UV.
- Each step uses the same static character image, one short speech bubble, and a simple highlight of the relevant control.
- “Pular tutorial” and “Começar a pintar” both save completion.

## Persistence

\`src/app/prefs.rs\` stores \`tutorial_seen\` in \`preferences.json\`. Old preference files default to false, so the tutorial appears once after updating. Skipping or completing writes the preference immediately.

## Source character file

The uploaded Blockbench source is retained for reference at \`docs/reference/bastion_v13.bbmodel\`. It is outside the packaged \`assets\` directory and is not loaded by the application.

## Files

- \`src/app/tutorial.rs\`: the three simple tutorial panels and preference save.
- \`src/app.rs\`: first-run state and toolbar target capture.
- \`src/app/view_ui.rs\`: viewport no longer captures tutorial-specific targets.
- \`src/app/prefs.rs\`: persistent \`tutorial_seen\`.
- \`assets/tutorial/bastion/bastion_portrait.png\`: the only Bastion image used at runtime.
- \`.github/workflows/portable-windows.yml\`: normal Rust build, shader check and RAR package; no Python or model rendering.
- \`.github/workflows/ci.yml\`: normal build and tests; no Python or model rendering.

## Validation still required

- Compile and unit tests after the simplification.
- Portable Windows release build.
- RAR integrity test and upload.
- In-app check: first launch, skip, restart; then repeat with a fresh preferences file.
