---
title: Check only selected run for active inference guard and do not ask ORLI for direction
author: Yoad
date: 2026-12-12
branch: main
id: l-e4f04875
scope: repo
status: active
replaces: l-d1a1e3ec
src: agent
touches:
  - experiments/orli/README.md
  - experiments/orli/evaluate.py
  - experiments/orli/server.py
  - ink_sep/viewer.html
  - ink_sep/viewer.py
---

## Decided
- Keep ORLI published-weight inference isolated with bf16-mixed and preserve unsorted, undeduplicated baselines. Offer raw-only catalog/upload inference, with InkSep comparison optional, because denoising can worsen duplicates.
- Block InkSep inference only when a selected run is recently active or its local training command is verified. A stale unrelated cloud status must not block inference.
- Do not ask for page direction in ORLI's viewer: ORLI's model predicts line order independently; its `text_direction` config only populates returned segmentation metadata.
## Tried and ruled out
- A global scan of every run folder falsely blocked the finished v14b checkpoint because v14-stage2-scratch had stale `initializing`, PID 1 status. `os.kill(1, 0)` checks the host's init, not the Cloud Run container, so it cannot establish training activity. The status was last updated 2026-12-11T11:45:29Z.
- Default SciPy 1.15.3 macOS arm64 wheel failed to import `_spropack`; SciPy >=1.16 works. Passing `device='cpu'` to ORLI/kraken fails in Lightning; use `accelerator='cpu', device=1`.
## Watch out
- A running viewer process must be restarted to pick up new Python API routes; HTML alone is reread on each request.
In the code: ink_sep/viewer.py, ink_sep/viewer.html, ink_sep/test_orli_viewer.py, experiments/orli/server.py, experiments/orli/README.md.
