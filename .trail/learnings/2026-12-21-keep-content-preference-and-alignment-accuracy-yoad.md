---
title: Keep content preference and alignment accuracy as separate transfer checks
author: Yoad
date: 2026-12-21
branch: main
id: l-2697e226
scope: repo
status: active
src: agent
touches:
  - ".dockerignore"
  - ARTIFACTS.md
  - document_synth/synth.py
  - ink_sep/test_synth.py
  - ink_sep/train_stage1.py
  - ink_sep/web_demo/serve.py
  - inksep/gcp-train/Dockerfile
  - inksep/gcp-train/deploy.sh
  - orient_heb/gcp-train/Dockerfile
  - orient_heb/gcp-train/Dockerfile.dockerignore
---

## Decided
- In `alignheb/transfer.py`, keep `style_probe` and `localization` alongside exact spans. Clean same-font and cross-font DTW both saturated at 179/179 while raw nearest-line hits fell from 56% to 33%; exact spans alone hide residual style sensitivity.
## Watch out
- In `alignheb/approach.md`, the Sinai reference sweep reuses three pages. It tests sensitivity to rendering style, not generalization to more manuscripts. All eight default errors cluster near page ends or starts; investigate missing edge content and short-line scaling before enlarging the encoder.
