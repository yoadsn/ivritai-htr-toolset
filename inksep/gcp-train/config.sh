#!/usr/bin/env bash
# Source the local, gitignored root .env before any billable GCP operation.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi
PROJECT="${INKSEP_GCP_PROJECT:?Set INKSEP_GCP_PROJECT in .env or the environment}"
ACCOUNT="${INKSEP_GCP_ACCOUNT:?Set INKSEP_GCP_ACCOUNT in .env or the environment}"
BUCKET="${INKSEP_GCP_BUCKET:?Set INKSEP_GCP_BUCKET in .env or the environment}"
REGION="${INKSEP_GCP_REGION:-europe-west1}"
