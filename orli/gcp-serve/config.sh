#!/usr/bin/env bash
# Load local, gitignored root .env before any GCP Cloud Run L4 service operation.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f "$ROOT/.env" ]]; then
  while IFS= read -r raw || [[ -n "$raw" ]]; do
    line="${raw#"${raw%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    val="${val%\"}"
    val="${val#\"}"
    val="${val%\'}"
    val="${val#\'}"
    if [[ -z "${!key+x}" ]]; then
      export "$key=$val"
    fi
  done < "$ROOT/.env"
fi

PROJECT="${ORLI_GCP_PROJECT:-${INKSEP_GCP_PROJECT:?Set ORLI_GCP_PROJECT (or INKSEP_GCP_PROJECT) in .env or the environment}}"
ACCOUNT="${ORLI_GCP_ACCOUNT:-${INKSEP_GCP_ACCOUNT:?Set ORLI_GCP_ACCOUNT (or INKSEP_GCP_ACCOUNT) in .env or the environment}}"
REGION="${ORLI_GCP_REGION:-${INKSEP_GCP_REGION:-europe-west1}}"
REPO="${ORLI_SERVE_REPO:-orli-serve}"
SERVICE="${ORLI_SERVICE_NAME:-orli-htr-l4}"
SA_NAME="${ORLI_SERVE_SA:-orli-serve}"
SA="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
ARTIFACT_DIR="${ORLI_ARTIFACT_DIR:-dist/orli-v6-cutout}"
MAX_INSTANCES="${ORLI_SERVICE_MAX_INSTANCES:-2}"
CONCURRENCY="${ORLI_SERVICE_CONCURRENCY:-4}"
TIMEOUT="${ORLI_SERVICE_TIMEOUT:-300}"
