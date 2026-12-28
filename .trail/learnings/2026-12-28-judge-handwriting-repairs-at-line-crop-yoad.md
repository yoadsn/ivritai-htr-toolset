---
title: Judge handwriting repairs at line-crop scale
author: Yoad
date: 2026-12-28
branch: main
id: l-d94a510a
scope: repo
status: active
src: agent
touches:
  - document_synth/README.md
  - document_synth/gcp_gen/entrypoint.py
  - document_synth/htr_lines.py
  - document_synth/synth.py
  - document_synth/test_htr_lines.py
  - workbench/test_boundaries.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- Measure squeeze clearance from adjacent visible glyph bounds: nominal font advances can leave too much white space around an inserted letter. Limit overlap so narrow glyphs remain identifiable.
- Thicken the edge of a short stroke patch for retouching: an additional pass inside dark ink does not stand out at review scale.
- Keep subtle and firm local re-inking passes. Keep moderate whole-word ink weight and vary the redraw independently for each letter, because heavier ink would lose the whole-word appearance that reviewed well and perfectly aligned strokes look mechanical.

## In the code
- `document_synth/disfluencies.py`: `_squeezed_layout`, `_retouch`, and the re-inking branch implement these decisions.
