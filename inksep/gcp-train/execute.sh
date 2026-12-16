#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
RUN_ID="${1:?Usage: execute.sh <run-id> (reuse ID to resume)}"
STEPS="${2:-400}"
if [[ ! "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Run ID must contain only letters, digits, underscores and hyphens" >&2
  exit 2
fi
if [[ ! "$STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Steps must be a positive integer" >&2
  exit 2
fi
gcloud run jobs execute inksep-stage2-canary \
  --project="$PROJECT" --account="$ACCOUNT" \
  --region="$REGION" --update-env-vars="INKSEP_RUN_ID=${RUN_ID},INKSEP_STEPS=${STEPS}" --wait
