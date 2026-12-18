---
title: ORLI v5 EOS collapse causes and human-calibrated bleed thresholds
author: Yoad
date: 2026-12-18
branch: main
id: l-6c8b4b3e
scope: repo
status: active
src: agent
touches:
  - document_synth/synth.py
  - orli_ft/model.py
  - orli_ft/test_orli_ft.py
---

## Decided
- Floor empty-page (pure-negative, 0-line) `cls_loss` denominator in `orli_ft/model.py` (`compute_orli_loss`) to `16 * batch_size`. At `batch_size=1`, normalizing by `num_token_targets=1` amplified `BOS->EOS` gradients ~16–26x relative to multi-line pages and pulled the entire positive distribution's step-0 margin down by -2.0 logits (`+4.70` base -> `+2.70` v5).
- Always clear a clean center gutter in `document_synth/synth.py` (`_apply_center_spread_spine`) for `two_page_spread` instead of the 60/40 `clear_visual_gutter` coin flip, eliminating the direct label contradiction between split+RTL (Right->Left) and unsplit spine-crossing+Left->Right.
- Calibrated `_render_heavy_bleed_layer` and light/strong bleed in `document_synth/synth.py` using a 22-sample blind human calibration study:
  - Always apply multi-scale spatial non-uniform paper soak (`_make_bleed_nonuniform_field`, `strength 0.45–0.78`, `0.55–0.80` on pure-negative/unmirrored) — strongest human cue (`r = -0.723`, 8/9 easy vs 1/7 uniform).
  - Raise diffusion blur `sigma_b` to `1.15–2.25` (mirrored verso), `1.75–2.65` (unmirrored next-sheet), `1.45–2.45` (pure-negative) (`r = -0.680`).
  - Scale bleed contrast strictly relative to `fg_contrast` (`ratio = bleed_c / fg_c`, `r = +0.584` vs absolute bleed contrast `r = +0.025`), removing the `max(0.32, fg_contrast)` floor; cap faint foreground (`fg_contrast < 0.25`) to `ratio 0.18–0.42`, unmirrored to `0.18–0.36`, and `pure_negative` heavy bleed to `target_c 0.06–0.14` (mirrored only).

## Tried and ruled out
- Uniform crisp heavy bleed (`sigma_b 0.55–1.35`, `nonuniformity = 0`, `pure_negative target_c 0.10–0.21`) and unmirrored bleed-only pages: directly failed human blind separability (`c04`, `n06` rated cannot separate) and poisoned `BOS->EOS` on faint-ink blank-top-right RTL spreads.
- Spine-crossing continuous baselines on 40% of crease-only `two_page_spread` pages: caused 26/21, 18/9, and 34/17 over-splitting and flipped `heb_spread_rtl` GT reading order 180°.

## Watch out
- Do not reintroduce unfloored `num_token_targets` normalization on empty-page micro-batches when training with `batch_size=1` + `grad_accum`.
