---
title: Check early JEPA continuations on exact spans
author: Yoad
date: 2026-12-23
branch: main
id: l-d1f68d6a
scope: repo
status: active
src: agent
---

## Decided
- Use `alignheb/benchmark_jepa_continuation.py` to evaluate milestone checkpoints because later patch-retrieval gains did not predict better alignment. On the fixed Sinai panel in `alignheb/approach.md`, no-jitter continuation at +5k got 677 exact spans, versus 624 at warm start and 631 at +25k.
- Keep the original frozen reference until a fresh panel checks the +5k control, because picking the best of these tested milestones can overstate transfer. Do not promote the tested scale-jitter arm: it scored 569/995 at +25k and trailed the control even on the small-ink subset, while synthetic query-scale stress did not resolve a gain.
