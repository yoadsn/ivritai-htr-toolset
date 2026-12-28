---
title: Protect Hebrew letter gaps before adding handwriting repairs
author: Yoad
date: 2026-12-28
branch: main
id: l-1b006b11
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
- Set a floor on ordinary Hebrew letter-body height, because a probe containing lamed can meet the nominal height while the rest of the letters are too small to read. Give thick writing more inter-word space and use a soft fringe in the HTR path, because hard pen dilation closes narrow gaps even on untouched words.
- Limit camera tilt and defocus for text-supervised 3D pages. A legible flat raster can lose the same stroke gaps during projection; this is a shared renderer concern rather than a reason to skip only the reviewed repair.
- Let squeezed insertions range from narrow to nearly full-width, with more overlap in the latter case. For retouch previews prefer a letter with room for a perceptible short stroke; re-inking a tiny yod was indistinguishable from ordinary pressure in review.

## In the code
- `document_synth/synth.py` controls body height, spacing, pen fringe, and foreground contrast. `document_synth/page3d.py` limits camera effects for exact-text pages. `document_synth/disfluencies.py` controls the local repair.
