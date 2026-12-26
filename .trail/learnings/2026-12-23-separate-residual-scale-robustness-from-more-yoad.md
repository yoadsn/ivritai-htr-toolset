---
title: Separate residual scale robustness from more JEPA training
author: Yoad
date: 2026-12-23
branch: main
id: l-a49f30c0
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
- In `alignheb/jepa_long_train.py`, apply the same independent horizontal and vertical warp to both JEPA views after body normalization and before sampling masks because normalizing after jitter can erase it, and unrelated view geometry would move the masked targets.
- In `alignheb/approach.md`, compare equal-step continuations from the same weights using `alignheb/benchmark_jepa_pool.py` geometry because extra training can help on its own and patch retrieval mostly tests local continuation.
