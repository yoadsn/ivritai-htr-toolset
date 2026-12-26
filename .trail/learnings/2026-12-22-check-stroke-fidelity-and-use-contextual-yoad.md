---
title: Check stroke fidelity and use contextual teacher targets before scaling
author: Yoad
date: 2026-12-22
branch: main
id: l-f7e113b6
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
- The user flagged blurry ink and isolated targets in the first canary. Compare raw PAGE crops with training pixels at native scale before further training. In alignheb/jepa_data.py the writing body was only ~14px high; enlarging the gallery cannot recover fine strokes.
- For an I-JEPA experiment in alignheb/jepa.py, contextualize all teacher patches before selecting masked outputs. Merely feeding all patches to the independent tile CNN changes nothing. Keep student inputs isolated. Evaluate spherical regularization separately from EMA to avoid confounding the teacher architecture with the collapse control.
