---
title: Label control close-ups as projection diagnostics
author: Yoad
date: 2026-12-24
branch: main
id: l-e57d5220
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
- In alignheb/visual.py _solve, provide control methods equal_words, characters and rendered_width with close-up neighborhoods from the projection DTW local-cost matrix, cropped to each control's own predicted spans and using the projection seams.
- In alignheb/experiments.html renderZoom, identify these costs as a diagnostic rather than a visual signal used by the control. The controls do not perform visual matching, so showing the cost without this distinction misrepresents their behavior.
## In the code
- alignheb/test_visual.py checks control-specific crops and unchanged predictions; alignheb/test_experiments_zoom.js checks the diagnostic label.
