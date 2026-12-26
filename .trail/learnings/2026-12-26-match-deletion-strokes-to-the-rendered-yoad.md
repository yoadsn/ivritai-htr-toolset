---
title: Match deletion strokes to the rendered handwriting weight
author: Yoad
date: 2026-12-26
branch: main
id: l-e30d981d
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
- Estimate strike width from the rendered glyph masks because a nominal pen setting can disagree with the weight of a handwriting font, leaving a deletion thinner than the words it cancels.
- Give a false start more clearance before the rewritten word in dense or blurred ink because an otherwise realistic tiny gap can disappear into the glyphs after degradation.
- Extend a corrective sweep into adjacent letter bodies because a short mark touching only an ascender or descender looks like a letter stroke, not another pass at cancelling text.

## Tried and ruled out
- Avoid a fixed width cap based on the visual height of the whole deleted span because it made some font and pen combinations read as a faint hairline even when the glyphs were bold.

## In the code
- `document_synth/crossouts.py` measures ink width from distance-transform ridges, targets letter bodies, and lengthens follow-up sweeps.
- `document_synth/synth.py` passes heavy-ink and degradation settings into the edit planner.
