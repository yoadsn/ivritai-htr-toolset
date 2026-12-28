---
title: Request a verified page transcript for plain Hebrew workbench previews
author: Yoad
date: 2026-12-26
branch: main
id: l-b5e7d50d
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
- The workbench shows the complete page transcript only when every rendered row was verified. Plain external-text renders were returning verified line records without a page transcript because the renderer had only emitted it implicitly for artifact modes. Request it explicitly for text-source previews rather than joining the surviving line crops in the UI, which could silently omit rows.
- Preserve periods between digits when preparing period-delimited source text. The default protocol contains decimals; splitting or reversing them would change the natural text even if the glyphs in the crop still looked plausible.

## In the code
- `workbench/viewer.py` requests `include_transcript` in its text-source render spec. `document_synth/synth.py` uses the existing whole-page verification guard and treats decimal numbers as a single left-to-right run.
