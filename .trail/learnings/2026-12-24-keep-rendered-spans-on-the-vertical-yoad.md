---
title: Keep rendered spans on the vertical axis in JEPA close-ups
author: Yoad
date: 2026-12-24
branch: main
id: l-986bd8ae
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
- In alignheb/experiments.html renderZoom, transpose the solver matrix so selected source runs horizontally and neighboring rendered spans run vertically, rotated 90 degrees counterclockwise. Both axes then follow RTL reading order as screen coordinates increase; keep hover indexing in the original source-by-reference matrix.
## In the code
- alignheb/test_experiments_zoom.js checks orientation, hover indexing, and delayed reference image loading.
