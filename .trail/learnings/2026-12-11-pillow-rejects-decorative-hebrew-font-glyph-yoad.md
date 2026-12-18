---
title: Pillow rejects decorative Hebrew font glyph masks
author: Yoad
date: 2026-12-11
branch: exp/strategy2-page-and-local-ink
id: l-77b4cb44
scope: repo
status: active
src: agent
touches:
  - "ink_sep/synth.py#_printed_hebrew_fonts"
  - "ink_sep/synth.py#_hebrew_font_catalog"
---

A 400-step Linux L4 canary crashed at step 20 in _apply_printed_furniture when Pillow raised OSError array allocation size too large. A render sweep over all 86 preferred printed Hebrew fonts and 14 headers found Rubik80sFade, RubikGlitchPop and RubikPixels failing repeatedly at 26 and 68px; a hand-font sweep found Oh_AlemnewEmanuelFeleke at 52px. Filter these decorative faces from the pools rather than reducing worker memory; even short smoke runs can miss the low-probability font selection. The failed run had no immutable checkpoint because the first validation was step 50.
