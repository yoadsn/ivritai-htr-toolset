---
title: Separate stroke continuation from missing-letter prediction
author: Yoad
date: 2026-12-22
branch: main
id: l-42550faf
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
- In `alignheb/jepa.py`, use real PAGE polygon ink from scratch and 8–32px holes including spaces. The user wants local Hebrew shaping without language or text supervision; do not silently substitute multi-word masks or supervised paired weights.
## Watch out
- In `alignheb/jepa_eval.py` preserve `probe` interior-only and seam baselines. Four-way accuracy reached 86% on 8px holes, but excluding the outer tiles on wider holes lost to interpolation. Full-window retrieval can reward matching stroke ends rather than learning interior shapes.
