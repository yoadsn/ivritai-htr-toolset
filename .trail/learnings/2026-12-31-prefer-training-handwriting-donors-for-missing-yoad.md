---
title: Prefer training handwriting donors for missing HTR glyphs
author: Yoad
date: 2026-12-31
branch: main
id: l-344fd95c
scope: repo
status: active
src: agent
touches:
  - document_synth/README.md
  - document_synth/crossouts.py
  - document_synth/disfluencies.py
  - document_synth/gcp_gen/entrypoint.py
  - document_synth/gcp_gen/finalize.py
  - document_synth/htr_lines.py
  - document_synth/layouts.py
  - document_synth/overcrops.py
  - document_synth/second_baseline.py
  - document_synth/synth.py
---

## Decided
- Assign a stable handwriting donor per expected character across a writer split. Search training writers first; the user permits a held-out writer only when no training writer can supply that character. This preserves handwriting style and avoids held-out glyph reuse whenever possible.
- In the code: document_synth/htr_lines.py builds the mapping, and document_synth/htr_font.py uses it for both measuring and drawing. Samplers must allow the same mapped characters so a glyph does not disappear before the renderer can substitute it.
