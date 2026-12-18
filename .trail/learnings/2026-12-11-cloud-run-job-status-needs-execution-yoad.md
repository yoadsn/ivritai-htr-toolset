---
title: Cloud Run job status needs execution condition
author: Yoad
date: 2026-12-11
branch: exp/strategy2-page-and-local-ink
id: l-04821862
scope: repo
status: active
src: agent
touches:
  - inksep/gcp-train/entrypoint.py
---

Match INKSEP_RUN_ID in the Cloud Run execution template and inspect the Completed condition when monitoring, because a GPU job may fail before entrypoint writes status.json or after it leaves status.json at running/initializing. GCS-only watch loops otherwise wait forever or misreport success. Immutable GCS step checkpoints remain the resume source. gcloud run jobs executions wait fails with Invalid choice; use execute --wait only at submission, or query execution status.
