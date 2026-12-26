---
title: Allow late stroke learning and check boundary shortcuts
author: Yoad
date: 2026-12-22
branch: main
id: l-23ff1fc8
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
- In `alignheb/jepa_long_train.py`, use 25k updates for a positive mixed-data 28px control. All three seeds had weak retrieval at 5k and one remained near chance at 10k, yet all exceeded 85% on both Sinai panels at 25k with spherical JEPA. Effective rank alone misses this transition.
## Watch out
- In `alignheb/jepa_long_eval.py`, four-way ink-matched retrieval can be solved largely from candidate borders: retaining only their outer 4px kept accuracy near 88–89% in `alignheb/jepa-long-boundary.json`. Require harder boundary-matched choices or downstream alignment before inferring letter knowledge.
