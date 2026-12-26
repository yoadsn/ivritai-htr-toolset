---
title: Keep source cutouts upright in alignment close-ups
author: Yoad
date: 2026-12-24
branch: main
id: l-398a02f4
scope: repo
status: active
replaces: l-986bd8ae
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
- In alignheb/experiments.html renderZoom, show source cutouts upright and reverse the displayed source matrix axis instead of rotating source pixels 180 degrees. Matching uses unflipped glyphs; source frames run right-to-left while reference frames run top-to-bottom.
- In alignheb/visual.py _solve, identify JEPA local scores as cosine similarity and handcrafted and paired descriptor costs as mean squared feature distance; these scores are not interchangeable.
## In the code
- alignheb/test_experiments_zoom.js checks axis transforms; alignheb/test_visual.py verifies serialized costs and unchanged predictions.
