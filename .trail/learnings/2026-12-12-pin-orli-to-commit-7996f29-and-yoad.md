---
title: Pin ORLI to commit 7996f29 and bf16-true for published Zenodo weights
author: Yoad
date: 2026-12-12
branch: main
id: l-625f7909
scope: repo
status: active
replaces: l-e4f04875
src: agent
touches:
  - experiments/orli/README.md
  - experiments/orli/evaluate.py
  - experiments/orli/server.py
  - ink_sep/viewer.html
  - ink_sep/viewer.py
---

## Decided
- Pin ORLI to commit `7996f29edeee95aa9279136d204655fde3816ba1` and run inference with `precision="bf16-true"` (auto-selecting Apple Silicon MPS when available, falling back to CPU) for the published June 2026 Zenodo `orli_base.safetensors` weights.
- Keep raw ORLI predictions unsorted and undeduplicated, offer raw-only + optional InkSep comparison, and do not ask for page direction in the viewer (`text_direction` only populates metadata).
- Block InkSep inference only when a selected run is recently active or its local training command is verified; ignore stale Cloud Run container PID 1 statuses.
## Tried and ruled out
- Running `orli` at `main` (`f495aee`) or with `precision="bf16-mixed"` against published Zenodo `orli_base.safetensors`: commit `7bf383e` switched `CurveRegressionHead`'s `inverse_sigmoid` epsilon to fp32 (`1e-5`) ahead of new weights (upstream `mittagessen/orli#11`), and `bf16-mixed` never enters autocast in `predict()`, causing truncated/shifted baselines and runaway repetition until `max_predicted_lines`.
- Default SciPy 1.15.3 macOS arm64 wheel failed to import `_spropack`; SciPy >=1.16 works. Passing `device='cpu'` to ORLI/kraken fails in Lightning; use `accelerator=resolved_device, device=1`.
- Global scan of all run folders blocked finished checkpoints when an unrelated Cloud Run folder had stale `initializing` + PID 1.
## Watch out
- A running viewer or ORLI server process must be restarted to pick up Python route/model changes; HTML alone reloads on refresh.
In the code: experiments/orli/server.py, experiments/orli/evaluate.py, experiments/orli/README.md, ink_sep/viewer.py, ink_sep/viewer.html.
