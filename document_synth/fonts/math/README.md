# Math & Handwriting Font Pack (SIL OFL 1.1)

Curated **SIL Open Font License 1.1** fonts used by `document_synth/math_render.py` to render
realistic handwritten math notebooks (English & Hebrew+Math) and typeset/scanned
mathematics proofs without requiring TeXLive or external rendering binaries.

## Contents (`manifest.json`)

- **Handwritten student notebook fonts (`style="hand"` / `"hand_greek"`)**:
  - `Kalam-Regular.ttf`, `PatrickHand-Regular.ttf`, `ArchitectsDaughter-Regular.ttf`,
    `Caveat-Variable.ttf`, `IndieFlower-Regular.ttf`, `ShadowsIntoLightTwo-Regular.ttf`
  - `Mynerve-Regular.ttf`, `PlaypenSans-Variable.ttf` (full Greek + handwritten math operator support)
- **Typeset / scanned proof fonts (`style="typeset_*"`)**:
  - `STIXTwoText-Variable.ttf`, `STIXTwoText-Italic-Variable.ttf`, `STIXTwoMath-Regular.ttf`
  - `EBGaramond-Variable.ttf`, `EBGaramond-Italic-Variable.ttf`

Every file's `source_url`, `license`, `license_url`, and `sha256` hash are recorded in `manifest.json`.
Because all fonts are SIL OFL 1.1, this folder can be provisioned on a training machine after verifying the manifest hashes.
