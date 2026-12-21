#!/usr/bin/env bash
# Load local, gitignored root .env before any billable GCP operation.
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
BUCKET="${ORLI_GCP_BUCKET:-${PROJECT}-orli-train}"
REGION="${ORLI_GCP_REGION:-${INKSEP_GCP_REGION:-europe-west1}}"
JOB="${ORIENT_HEB_GCP_JOB:-orient-heb-train-l4}"
