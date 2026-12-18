---
title: Use split RlumStem and shallow encoder unfreeze for ORLI v4 warm-start
author: Yoad
date: 2026-12-17
branch: main
id: l-d5763577
scope: repo
status: active
src: agent
touches:
  - document_synth/README.md
  - document_synth/synth.py
  - ink_sep/test_synth.py
  - orli_ft/README.md
  - orli_ft/data.py
  - orli_ft/donated_align.py
  - orli_ft/model.py
  - orli_ft/test_orli_ft.py
  - orli_ft/train.py
  - workbench/viewer.html
---

## Decided
- Feed 9-channel [norm_RGB, Delta_I, centered R_lum] before ORLI's ConvNeXtV2 encoder via OrliEncoderInputPrep + RlumStem (rgb_conv + zero-init extra_conv). Using a split stem instead of a single Conv2d(9, 96) gives bit-for-bit Step-0 parity from 3-ch orli_base weights and lets AdamW assign independent LR/moments (3.0x on extra_conv vs 0.25x on pretrained stem/stages_0).
- Freeze stages_1..3 (99.1% of encoder) in eval mode while unfreezing stem_0, stem_1, stages_0 (<1% of encoder) and detaching neck_pyramid entering ink_mask_head so pixel-level ink supervision trains R_lum via stage0 without distorting OrliHybridNeck.
- In the code: orli_ft/model.py (OrliEncoderInputPrep, RlumStem, set_encoder_freeze_mode, detach_mask_neck), orli_ft/train.py (--encoder-input-mode rlum9ch --encoder-freeze deep), scripts/train_orli_v4_rocm.cmd. Verified 6.8 GB peak VRAM on Snapir Radeon 780M (1920x1440 bf16).
