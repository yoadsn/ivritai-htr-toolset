---
title: Sample a new opacity ramp for each re-inked letter
author: Yoad
date: 2026-12-28
branch: main
id: l-7ca5c541
scope: repo
status: active
replaces: l-01dd5a52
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
- Sample each letter's fade direction, anchor, length, and tiny geometric changes independently. The pen can lift and reapply between letters, so a shared ramp across the run would incorrectly correlate their fading.
- Keep graphite tooth subdued for exact-text crops. The original line-wide blotches survived disabling the correction and disappeared when graphite texture was disabled; graphite tooth and re-inking fades are different effects.

## In the code
- `document_synth/disfluencies.py` applies `_partial_reink` to one padded glyph at a time for both retouch and multi-letter re-inking. `document_synth/synth.py` controls the graphite texture separately.
