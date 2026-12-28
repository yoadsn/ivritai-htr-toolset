---
title: Fade a subtly transformed second impression for retouches
author: Yoad
date: 2026-12-28
branch: main
id: l-16ebc2f3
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
- Use the same letter and face for a retouch, rendered slightly heavier with tiny independent translation, rotation and stretch. Keep the original impression visible, because retouch is an imperfect second pass over existing ink.
- Apply a directional opacity ramp to the padded second impression with an anchor sampled on the glyph. Direction and position should vary freely so different strokes can be revisited rather than always producing a circular dark patch.

## In the code
- `document_synth/disfluencies.py`: `_retouch` renders and transforms the second glyph, and `_directional_fade` controls its opacity.
