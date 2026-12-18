---
title: Docker allowlist directory negations include descendants
author: Yoad
date: 2026-12-11
branch: exp/strategy2-page-and-local-ink
id: l-c5db6251
scope: repo
status: active
src: agent
---

When building InkSep Stage 2 image, starting .dockerignore with ** and then !ink_sep/ / !ink_sep/runs/<run>/ unintentionally sent 4.22 GB of historical runs: unignoring a directory re-admits its children. Add explicit exclusions after directory negations (ink_sep/runs/** and ink_sep/runs/<run>/**), then re-include only checkpoints/best.pt. Inspect the built image with du/find before pushing. This reduced the packaged training assets to one Stage 1 checkpoint plus fonts, textures and WPTT data.
