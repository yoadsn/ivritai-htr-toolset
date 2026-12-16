#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
RUN_ID="${1:?Usage: monitor.sh <run-id>}"
BASE="gs://${BUCKET}/runs/${RUN_ID}"
gcloud storage cat "${BASE}/status.json" --account="$ACCOUNT"
echo
gcloud storage cat "${BASE}/metrics.jsonl" --account="$ACCOUNT" | tail -8
