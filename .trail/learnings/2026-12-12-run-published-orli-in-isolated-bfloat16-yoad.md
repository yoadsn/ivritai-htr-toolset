---
title: Run published ORLI in isolated bfloat16 environment and inspect unfiltered lines
author: Yoad
date: 2026-12-12
branch: exp/orli-inksep-baseline
id: l-d1a1e3ec
scope: repo
status: active
src: agent
touches:
  - ink_sep/viewer.html
---

## Decided
- Keep ORLI published-weight inference in a Python 3.12 environment separate from InkSep, and preserve every generated baseline in model order rather than sorting or deduplicating. ORLI requires kraken 7 and bf16-mixed; denoising may induce repeated baselines, so postprocessing would hide the baseline failure under investigation.
- Compare each original image with the exact InkSep clean-ink output on the same model. Flag the maximum-line cap rather than treating it as a valid count.
## Tried and ruled out
- Default SciPy 1.15.3 on macOS arm64 failed to import `_spropack` with a malformed `__thread_bss` section. SciPy >=1.16 resolved import in this environment.
- Passing `device='cpu'` to ORLI/kraken config failed because Lightning interprets it as device count when accelerator auto-selects MPS. Use `accelerator='cpu', device=1`.
## Watch out
- A synchronized unrelated Cloud Run folder can report active training and block the viewer's global inference guard. The batch preparation scopes the runs directory to selected completed checkpoints without modifying global status.
In the code: experiments/orli/server.py, experiments/orli/prepare.py, experiments/orli/README.md, ink_sep/viewer.html.
