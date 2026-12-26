---
title: Test JEPA scale jitter with an equal-step control
author: Yoad
date: 2026-12-23
branch: main
id: l-de40028a
scope: repo
status: active
replaces: l-a49f30c0
src: agent
---

## Decided
- In `alignheb/jepa_long_train.py`, apply the same independent horizontal and vertical warp to both JEPA views after body normalization and before sampling masks because normalizing after jitter can erase it, and unrelated view geometry would move the masked targets.
- In `alignheb/approach.md`, compare equal-step continuations from the same weights using `alignheb/benchmark_jepa_pool.py` geometry because extra training can help on its own and patch retrieval mostly tests local continuation.
