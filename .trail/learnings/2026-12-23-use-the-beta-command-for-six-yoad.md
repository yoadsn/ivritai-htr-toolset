---
title: Use the beta command for six-hour Cloud Run GPU jobs
author: Yoad
date: 2026-12-23
branch: main
id: l-bf2b25a0
scope: repo
status: active
src: agent
touches:
  - orli/gcp-train/deploy.sh
---

## Decided
- In `alignheb/gcp-train/deploy.sh`, use `gcloud beta run jobs deploy` for the six-hour L4 timeout because the stable command declares GA and Cloud Run returned FAILED_PRECONDITION requiring BETA. The same pushed image digest deployed successfully with beta. The existing `orli/gcp-train/deploy.sh` also uses beta for the same timeout.
