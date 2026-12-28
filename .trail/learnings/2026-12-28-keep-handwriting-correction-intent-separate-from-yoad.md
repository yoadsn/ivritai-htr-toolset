---
title: Keep handwriting correction intent separate from ink rendering
author: Yoad
date: 2026-12-28
branch: main
id: l-f28f7ee4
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
- Store the intended range in logical Hebrew order, independently of the ink backend. The same correction can then be rendered with font masks or a future pen-trajectory backend without changing the transcript or feedback semantics.
- Keep the corrected word once in the label, even when earlier ink is visible underneath it. Reusing the deleted-span behavior of crossouts would drop the intended letter.
- Keep alternate handwriting fonts selectable for review: a distinct form can help show interrupted flow, but may also look like a different writer.

## In the code
- `document_synth/disfluencies.py`: `Correction` and `plan_correction` record the intended edit; `render_font_correction` produces the ink. `document_synth/synth.py` applies the edit before page warps so the line geometry includes the repair.
