---
title: Use alternate forms for half of overwritten letters
author: Yoad
date: 2026-12-28
branch: main
id: l-df7acafe
scope: repo
status: active
replaces: l-f28f7ee4
src: agent
touches:
  - document_synth/README.md
  - document_synth/gcp_gen/entrypoint.py
  - document_synth/htr_lines.py
  - document_synth/page3d.py
  - document_synth/synth.py
  - document_synth/test_htr_lines.py
  - workbench/test_boundaries.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- Sample a different handwriting face with 50% probability for each replacement letter. The user approved the alternate-form experiment because a letter written over a mistake can plausibly depart from the writer's usual form. Keep forced same-face and alternate-face choices in the Lab for comparison.
- Keep correction intent in logical Hebrew order, independent of the ink backend. Earlier ink belongs in the raster and the final transcript keeps the intended text once; a future pen-trajectory renderer can consume the same plan.

## In the code
- `document_synth/synth.py` chooses a different handwriting face for the page and samples it per replaced letter. `document_synth/disfluencies.py` draws the forms, and `workbench/viewer.py` saves their logical positions in review metadata.
