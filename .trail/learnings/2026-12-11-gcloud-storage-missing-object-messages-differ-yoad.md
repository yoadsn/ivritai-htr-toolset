---
title: Gcloud storage missing-object messages differ by command
author: Yoad
date: 2026-12-11
branch: exp/strategy2-page-and-local-ink
id: l-58443618
scope: repo
status: active
src: agent
touches:
  - "inksep/gcp-train/trainctl.py#gcloud"
---

Treat both gcloud storage cat missing-object text (matched no objects or files) and gcloud storage ls missing-object text (matched no objects) as absent for optional reads, because pre-start monitor --sync encounters missing status/config/snapshots and otherwise exits before the job begins. Do not suppress other gcloud errors such as permission denial.
