---
title: Keep up-and-down deletion scribbles distinct from shallow wavy strikes
author: Yoad
date: 2026-12-26
branch: main
id: l-6d4d3bb9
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
- Include an up-and-down deletion style that reverses horizontal direction locally because real handwritten examples contain tall, overlapping pen motions even while the mark advances across a word or phrase.
- Keep the shallow wavy strike as its own option because smooth left-to-right motion with a low amplitude does not represent the same gesture.
- Measure whether all passes touch the letter body because a backtracking path crosses a column repeatedly and checking only one crossing can trigger needless added strokes.

## In the code
- `document_synth/crossouts.py` renders `wavy_scribble` and checks crossings in both directions; `document_synth/synth.py` samples it in the automatic mix.
- `workbench/viewer.html` exposes the new style for review.
