---
title: Render ORLI overlays on Canvas instead of Alpine SVG templates
author: Yoad
date: 2026-12-12
branch: main
id: l-1405e71c
scope: repo
status: active
src: agent
touches:
  - experiments/orli/server.py
  - ink_sep/viewer.html
---

## Decided
- Render ORLI baseline overlays via an offscreen HTML5 Canvas into a data URL image, and wire it to the shared full-screen zoom modal via `window.openImageInspectorList`. This renders reliably at high DPI, integrates with click-to-zoom pan/1:1/raw-blink, and allows PNG download.
- Store decoded `HTMLImageElement` instances in a plain `Map` (`ORLI_IMG_CACHE`) outside Alpine's reactive proxy so canvas redraws on hover/scrub stay fast and unproxied.
## Tried and ruled out
- Inline `<svg :viewBox="...">` with nested `<template x-for>` inside `ink_sep/viewer.html`: HTML parsing lowercases `:viewBox` to `:viewbox` and breaks SVG namespace propagation on `<template>`, causing zero baselines to draw while only text order numbers appeared.
## Watch out
- Keep raw ORLI line output unfiltered; duplicate/jump/short flags in the inspector are read-only diagnostics so runaway or cap-hit failures remain visible.
In the code: ink_sep/viewer.html, experiments/orli/server.py.
