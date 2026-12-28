---
title: Choose external Hebrew passages once per page and wrap fitted words
author: Yoad
date: 2026-12-26
branch: main
id: l-9f3c3f09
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
- Choose the file and starting sentence once per page. A fresh choice on each rendered line created unrelated rows even though words within each row came from a contiguous excerpt.
- Wrap using the renderer's measured font width, and keep words that do not fit for the next row. Only consume source words after their ink is placed, so a failed row or the extra ink from a false start cannot silently skip words.

## In the code
- `document_synth/htr_lines.py` exposes the page word stream for both exporters and `workbench/viewer.py`. `document_synth/synth.py` retains the unplaced words in a small lookahead buffer across rows.
