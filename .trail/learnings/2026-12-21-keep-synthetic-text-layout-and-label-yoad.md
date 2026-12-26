---
title: Keep synthetic text layout and label geometry in the same shaping context
author: Yoad
date: 2026-12-21
branch: main
id: l-cfb83dd7
scope: repo
status: active
src: agent
touches:
  - ".dockerignore"
  - ARTIFACTS.md
  - document_synth/synth.py
  - ink_sep/test_synth.py
  - ink_sep/train_stage1.py
  - ink_sep/web_demo/serve.py
  - inksep/gcp-train/Dockerfile
  - inksep/gcp-train/deploy.sh
  - orient_heb/gcp-train/Dockerfile
  - orient_heb/gcp-train/Dockerfile.dockerignore
---

## Decided
- In `alignheb/synthetic.html`, use browser Canvas text shaping together with DOM Range geometry for the paired synthetic strips, and apply the same spatial warp to their word and grapheme ranges. This preserves browser bidi ordering and avoids placing labels by reversing Hebrew strings.
- Keep the font archive path and SHA-256, UTF-16 offsets, seed and rendering parameters in exported metadata. Browser font fallback is surfaced when the selected archive font lacks a character.
## Tried and ruled out
- Pillow-only RTL text layout in the root virtual environment: its Pillow build has no RAQM complex-text support, so it cannot reliably supply mixed-direction shaping and corresponding logical geometry.
## Watch out
- DOM ranges are layout advances, not glyph outlines; reproducibility is scoped to the same browser and installed font fallback environment.

In the code: `alignheb/synthetic.html`, `alignheb/fonts.py`.
