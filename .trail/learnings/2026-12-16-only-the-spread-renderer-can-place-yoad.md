---
title: Only the spread renderer can place a center binding
author: Yoad
date: 2026-12-16
branch: main
id: l-14055a6a
scope: repo
status: active
src: agent
touches:
  - document_synth/synth.py
  - orli_ft/README.md
  - orli_ft/data.py
  - orli_ft/test_orli_ft.py
  - orli_ft/train.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- A writer can cross a soft fold, never a spiral binder. The independent edge clutter pass used to add center wire after layout even on a single sheet (edge RNG seed 3). Reserve center bindings for _apply_center_spread_spine with a blank gutter covering both rows of punch holes, and use the same visual clearing for InkSep and ORLI. Seed 103 checks split pages; 91425 checks continuous writing over a plain crease.
