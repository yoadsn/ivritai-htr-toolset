---
title: Clip Hebrew HTR line crops without dropping a terminal character
author: Yoad
date: 2026-12-26
branch: main
id: l-025dba06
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
- Apply overcropping only when extracting Hebrew training line images, keeping the complete transcript and holding validation and page pixels fixed. The default training target is about five percent.
- Check both line ink and sampled ink in individual rendered glyphs. A side crop can look nearly complete but lose an entire terminal letter that the reader has no way to know is missing.
- Sample vertical and horizontal cuts separately. The text-only calibration contained an unreadable corner crop at 75% total ink retention, above the 72% line-wide gate. Its weakest glyph and a still-readable crop were only two percentage points apart, so the review did not establish a reliable threshold for corner crops.
- Show exact Hebrew text next to the clipped preview; the text lets the reviewer identify missing strokes without exposing a second, uncropped line image alongside the crop.

## In the code
- `document_synth/overcrops.py` checks the crop against foreground ink and per-glyph samples; `document_synth/synth.py` carries those samples through the page warp when needed.
- `document_synth/htr_lines.py` shares the policy between loose and sharded training export. `workbench/viewer.py` forces eligible examples for inspection in Synth Lab.
