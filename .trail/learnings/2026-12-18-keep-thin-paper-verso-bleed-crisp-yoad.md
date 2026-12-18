---
title: Keep thin-paper verso bleed crisp on dark-ink pages while diffusing pure-negative and faint-ink bleed
author: Yoad
date: 2026-12-18
branch: main
id: l-b93e5e86
scope: repo
status: active
src: agent
touches:
  - document_synth/synth.py
  - orli_ft/README.md
  - orli_ft/data.py
  - orli_ft/package.py
  - orli_ft/pipeline.py
  - orli_ft/server.py
  - orli_ft/test_orli_ft.py
---

## Decided
- Use regime-dependent bleed physics in `document_synth/synth.py` (`_render_heavy_bleed_layer` and light/strong bleed): on dark-ink pages (`fg_contrast >= 0.34`, not `pure_negative`, not `next_sheet_unmirrored`), render 72% crisp uniform spiral-notebook verso bleed (`sigma_b 0.35-0.90`, `nonunif 0.0-0.22`, 24-44% of `fg_contrast`, 68% same-grid verso) and 28% diffused soak. Keep v6's diffused/blotchy physics (`sigma_b 1.15-2.65`, `nonunif 0.45-0.80`) strictly for `pure_negative`, `faint_pencil` (`fg_contrast < 0.34`), and `next_sheet_unmirrored` pages where no dark foreground anchor exists.
- Partition faint-ink and heavy-bleed sampling cleanly in `orli_ft/data.py` (`sample_orli_synth_config`) so `faint_ink_ratio` does not silently cut `heavy_bleed_ratio` below its requested fraction.
- Include `bleed_crisp_list_gaps` (`seed=7308`, `layout="prose_list"`, `ruling="ruled"`, `bleed="heavy"`) in `VAL_ORLI_BLEED_SPECS` to catch crisp verso bleed false positives and horizontal baseline bleed-flow during training.
- Warm-start ORLI v7 from v6 `latest.safetensors` with `--no-detach-mask-neck` so dense pixel-level `distractor_mask` supervision sharpens `OrliHybridNeck` for both baselines and cutout masks.

## Tried and ruled out
- Applying v6's pure-negative/faint-ink heavy diffusion (`sigma_b 1.15-2.25` at 512px + 45-78% blotchiness) to all dark-ink pages: left 0% crisp verso bleed in training, causing v6 to learn a blur/blotch shortcut and triple bleed FPs on real donated spiral-notebook pages (`v2` +1 -> `v5` +4 -> `v6` +13 extra lines across 45 donated samples, e.g. `65206a2b` 13/9, `323c3d96` 12-18/10, `7938aced` 14/9).
- Cutting `heavy_bleed_ratio` to 0.18 while overwriting it with `faint_ink_ratio=0.18` (dropping effective heavy bleed to 14.8%) and training from `orli_base` with `--detach-mask-neck`: left baselines starved of crisp bleed supervision relative to positive faint-pencil pages.

## Watch out
- Real thin-paper spiral-notebook verso bleed at ORLI's `1920x1440` input has sharpness `grad/contrast = 0.52-0.55` (nearly as sharp as foreground `0.61-0.63`) and 34-39% relative contrast (`0.16` vs `0.45`); never evaluate bleed immunity solely on over-blurred synthetic pages.

In the code: `document_synth/synth.py`, `orli_ft/data.py`, `orli_ft/test_orli_ft.py`.
