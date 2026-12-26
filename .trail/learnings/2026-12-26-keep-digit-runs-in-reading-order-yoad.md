---
title: Keep digit runs in reading order inside Hebrew handwriting tokens
author: Yoad
date: 2026-12-26
branch: main
id: l-f47be551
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
- Supply scarce Hebrew section labels, units and IDs explicitly rather than relaxing the Hebrew prose sanitizer. The generated forms can use a geresh or hyphen when the chosen handwriting font actually supports the glyph.
- Keep the exact Unicode token in the transcript. The HTR renderer lays out Hebrew words manually with BASIC Pillow, so it must keep the digits within each numeric run left-to-right even while placing those runs and Hebrew letters in RTL visual order.
- Limit the training selection to 0.3% of lines, keep it out of held-out data, and use a forced preview for review so rare examples don't require searching training shards.

## In the code
- `document_synth/synth.py` samples Hebrew mixed tokens and preserves numeric runs in `_htr_word_to_visual`.
- `document_synth/htr_lines.py` checks font coverage and carries exact token metadata through both exporters. `workbench/viewer.py` previews the same renderer.
