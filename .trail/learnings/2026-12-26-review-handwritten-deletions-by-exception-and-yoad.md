---
title: Review handwritten deletions by exception and aim strikes through the ink
author: Yoad
date: 2026-12-26
branch: main
id: l-c5d900b0
scope: repo
status: active
src: agent
touches:
  - alignheb/gcp-train/Dockerfile
  - alignheb/gcp-train/Dockerfile.dockerignore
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
- Capture correction notes by exception because an unremarked sample already means it looked realistic, and requiring approval adds a click without adding information.
- Use regular OH handwriting faces for deletion samples because a broad archive name match also selects printed variants within a handwriting family, as seen with Stam Kav.
- Use the center of the actual ink, including short corrective sweeps over missed sections, because a single span midpoint can leave a staggered word readable and make the intended deletion ambiguous.
- Favor a longer horizontal sweep over heavy ink because dense or low strokes merge into the existing glyphs instead of signaling a deletion.

## Tried and ruled out
- Avoid looped scribbles because they can read as a writer modifying a glyph, which is a different artifact from deleting it.

## In the code
- `workbench/viewer.html` and `workbench/viewer.py` capture exception notes.
- `document_synth/crossouts.py` uses word masks for coverage. `document_synth/synth.py` and `document_synth/htr_lines.py` share the regular handwriting face filter.
