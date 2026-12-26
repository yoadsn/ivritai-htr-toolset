---
title: Price two-sided skips above a typical match to prevent whole-page drift
author: Yoad
date: 2026-12-22
branch: main
id: l-3e87136a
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
- In `alignheb/matching.py` keep the extension penalty above half the median descriptor cost. With opening 1.25 and extension 0.35 medians, a difficult reference could skip both sequences instead of matching and scored 4/63 on Sinai. At 0.55 the worst of the same 20 fonts scored 58/63 with the weighted stretch matcher. Test a weak constant matrix as well as clean pairs.
## Watch out
- `alignheb/benchmark_matching.py` sweeps the same three development pages, not independent manuscripts. A single font hid the collapse. Space capping helped the original path but not the gap variant, so keep the original source spacing.
