---
title: Keep insertion marks close to the gap even for long phrases
author: Yoad
date: 2026-12-28
branch: main
id: l-c9a06f8a
scope: repo
status: active
src: agent
touches:
  - document_synth/crossouts.py
  - document_synth/synth.py
  - document_synth/test_htr_lines.py
  - workbench/test_boundaries.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- A writer trying to add something inline puts the point of a caret at the local letter bodies and tucks the added text just above the mark. The tallest adjacent glyph can be an ascender; using its box top makes both the mark and added text float too high, as seen in reviewed crops.
- Usually insert one to four words, with occasional runs around half a line. A mark is a local gesture near the insertion point, so bound it by about one or two words of ink rather than the full width of the added run.

## In the code
- `document_synth/second_baseline.py` samples run length and uses nearby ink shoulders and compact marks. `document_synth/synth.py` checks strokes against the parent row and tries the closest pose first. `workbench/viewer.py` exposes forced lengths for review.
