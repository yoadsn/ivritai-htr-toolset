---
title: Keep detach_mask_neck enabled even when warm-starting ORLI joint training
author: Yoad
date: 2026-12-18
branch: main
id: l-86871453
scope: repo
status: active
src: agent
touches:
  - orli_ft/model.py
  - orli/gcp-train/entrypoint_config.py
---

## Decided
- Always pass `--detach-mask-neck` (`detach_mask_neck=True`) when jointly training ORLI baselines + `InkMaskFPNHead`, even when warm-starting from an already-converged checkpoint (`orli-v6-calibrated-1500/checkpoints/latest.safetensors`). Keep `stages_0` and `stem_0` attached so the mask head supervises `RlumStem` without corrupting `OrliHybridNeck` cross-attention memory.

## Tried and ruled out
- `--no-detach-mask-neck` during ORLI v7 warm-start (`orli-v7-crisp-bleed-1000`): within 100 steps, dense pixel-level `mask_loss` gradients overwrote `OrliHybridNeck`'s baseline cross-attention memory, spiking `val_loss` from `0.1798 -> 0.2792`, `val_curve_loss` from `0.167 -> 0.250`, `val_anchor_loss` from `0.0115 -> 0.0212`, collapsing `heb_spread_rtl` from `27/27 -> 0/27` across 4 consecutive evals (`s100..s400`), and monotonically degrading `mask_iou` from `0.8398 -> 0.8148`.

In the code: `orli_ft/model.py` (`forward_encoder_and_mask`), `orli/gcp-train/entrypoint_config.py`, `orli/gcp-train/runspecs/orli-v7b-crisp-bleed-1000.json`.
