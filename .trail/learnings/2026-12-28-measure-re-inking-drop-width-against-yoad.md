---
title: Measure re-inking drop width against visible letter height
author: Yoad
date: 2026-12-28
branch: main
id: l-a8e5042d
scope: repo
status: active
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
- Scale the opacity transition by the visible letter height rather than the padded tile size or the projection along the fade direction. Height makes fade lengths comparable between letters and directions.
- Include an abrupt stop among gradual fades. Use a one-fifth chance of a hard edge and otherwise sample uniformly up to half a letter height so the overall average is one fifth of the letter height.

## In the code
- `document_synth/disfluencies.py`: `_partial_reink` samples the drop width and `_directional_fade` handles a zero-width transition explicitly.
