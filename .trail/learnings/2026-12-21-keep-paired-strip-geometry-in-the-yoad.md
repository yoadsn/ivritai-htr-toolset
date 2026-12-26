---
title: Keep paired strip geometry in the text shaping context
author: Yoad
date: 2026-12-21
branch: main
id: l-7ad8362d
scope: repo
status: active
replaces: l-cfb83dd7
src: agent
---

## Decided
- In `alignheb/synthetic.html`, use browser Canvas text shaping with DOM Range geometry for paired strips and apply the same spatial warp to word and grapheme ranges. This preserves bidi ordering without reversing Hebrew strings.
- Export the font archive path and SHA-256, UTF-16 offsets, seed and rendering parameters. Surface fallback where the selected font lacks a character.
## Tried and ruled out
- Pillow-only RTL text layout in the root environment: its Pillow build lacks RAQM support, so mixed-direction shaping and logical geometry are unreliable.
## Watch out
- DOM ranges are layout advances, not glyph outlines. Reproducibility is scoped to the same browser and font fallback environment.
- This replaces the earlier note because its auto-detected touches incorrectly included unrelated files.

In the code: `alignheb/synthetic.html`, `alignheb/fonts.py`.
