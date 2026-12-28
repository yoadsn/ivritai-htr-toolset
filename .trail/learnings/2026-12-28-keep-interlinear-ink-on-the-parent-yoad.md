---
title: Keep interlinear ink on the parent line
author: Yoad
date: 2026-12-28
branch: main
id: l-9e275f10
scope: repo
status: active
src: agent
touches:
  - document_synth/crossouts.py
  - document_synth/synth.py
  - workbench/test_boundaries.py
  - workbench/viewer.html
  - workbench/viewer.py
---

## Decided
- A between-line insertion or margin spillover is one logical line written on two physical baselines. The extra words belong in the parent target in reading order; a caret or arrow is ink only. A normal wrap avoids training on illegible tails when the spillover cannot fit.
- Extend the crop contour around the additional ink before page projection. A full-width taller crop can include unrelated words from a neighboring row on densely written pages.

## In the code
- `document_synth/second_baseline.py` fits the additional phrase and marker; `document_synth/synth.py` maintains source order and includes the extra ink in the parent contour. The forced cases in `workbench/viewer.py` are for visual calibration.
