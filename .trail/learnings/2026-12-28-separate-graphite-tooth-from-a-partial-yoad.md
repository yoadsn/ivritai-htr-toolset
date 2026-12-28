---
title: Separate graphite tooth from a partial re-inking fade
author: Yoad
date: 2026-12-28
branch: main
id: l-01dd5a52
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
- The reported line-wide striping was graphite tooth. On the same seed it survived removing the correction, and disappeared when the graphite texture was disabled. Attenuate the tooth for exact-text HTR instead of changing the correction mask or removing graphite altogether.
- The reviewed sample was in multi-letter re-inking, which previously used full impressions and never evaluated the retouch gradient. Fade a single overlay across the selected range so the opacity does not reset at each glyph and look like additional striping.

## In the code
- `document_synth/synth.py` reduces graphite variation for exact-text HTR without changing alpha ground truth. `document_synth/disfluencies.py` shares `_partial_reink` between retouch and multi-letter re-inking.
