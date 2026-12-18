---
title: Validate short continuations on original notebook photos as well as synthetic layouts
author: Yoad
date: 2026-12-16
branch: main
id: l-7a4c82a4
scope: repo
status: active
src: agent
touches:
  - document_synth/synth.py
  - orli_ft/README.md
  - orli_ft/data.py
  - orli_ft/test_orli_ft.py
  - orli_ft/train.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- Keep original-resolution photos as optional evaluation probes alongside layout validation. The v2 cutout model missed the short seventh line in the 3000x4000 original w_n3.jpeg (10 lines) but detected all 11 on its 768x1024 catalog copy. The first six synthetic layouts also returned all 51 lines before tuning. Line counts on these synthetic pages alone cannot confirm the real case is fixed.
- In the code: orli_ft/train.py --layout-probe, orli_ft/data.py build_real_orli_probes, document_synth/layouts.py. The donate-htr generator merges complete A4 rows and same-side cells; alternating blocks are uncommon enough to sample separately.
