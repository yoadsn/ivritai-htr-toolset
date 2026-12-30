---
title: Browse remote page shards through a localhost proxy
author: Yoad
date: 2026-12-30
branch: main
id: l-67d98260
scope: repo
status: active
src: agent
touches:
  - document_synth/README.md
  - document_synth/disfluencies.py
  - document_synth/gcp_gen/entrypoint.py
  - document_synth/gcp_gen/finalize.py
  - document_synth/htr_lines.py
  - document_synth/layouts.py
  - document_synth/second_baseline.py
  - document_synth/synth.py
  - document_synth/test_htr_lines.py
  - pyproject.toml
---

## Decided
- Load labels for only the selected shard and cache one uncompressed tar locally because page datasets have 100 shards around 300 MB each; downloading the entire dataset would use about 30 GB just to inspect it. The viewer's search is explicitly shard-local.
- Keep GCS credentials on the local server and bind loopback because the browser needs images but should not receive cloud access tokens. ADC and an explicit gcloud account are separate credential choices.

## In the code
- `document_synth/dataset_viewer.py` serves the manifest-backed API and a temporary single-shard cache; `document_synth/dataset_viewer.html` provides the paginated review interface. The gcloud subprocess excludes PYTHONPATH because otherwise the viewer's Python dependencies can contaminate the gcloud CLI runtime and prevent token refresh.
