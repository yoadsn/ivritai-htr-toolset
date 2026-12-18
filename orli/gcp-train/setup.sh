#!/usr/bin/env bash
# Idempotently provision GCS bucket, Artifact Registry repo, service account, and base weights for ORLI L4 training.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
REPO=orli-train
SA="orli-train@${PROJECT}.iam.gserviceaccount.com"

if ! gcloud storage buckets describe "gs://${BUCKET}" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --project="$PROJECT" --account="$ACCOUNT" --uniform-bucket-level-access
fi
if ! gcloud artifacts repositories describe "$REPO" --location="$REGION" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" --project="$PROJECT" --account="$ACCOUNT"
fi
if ! gcloud iam service-accounts describe "$SA" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud iam service-accounts create orli-train --project="$PROJECT" --account="$ACCOUNT" --display-name="ORLI Cloud Run L4 training"
fi
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --member="serviceAccount:${SA}" --role=roles/storage.objectUser --account="$ACCOUNT" >/dev/null
gcloud artifacts repositories add-iam-policy-binding "$REPO" --location="$REGION" \
  --project="$PROJECT" --member="serviceAccount:${SA}" --role=roles/artifactregistry.reader --account="$ACCOUNT" >/dev/null

# Upload base ORLI weights to GCS once (keeps Docker images small and fast to push)
if [[ -n "${ORLI_BASE_WEIGHTS:-}" && -f "${ORLI_BASE_WEIGHTS}" ]]; then
  if ! gcloud storage ls "gs://${BUCKET}/pretrained/orli_base.safetensors" --account="$ACCOUNT" >/dev/null 2>&1; then
    echo "Uploading orli_base.safetensors to gs://${BUCKET}/pretrained/orli_base.safetensors ..."
    gcloud storage cp "${ORLI_BASE_WEIGHTS}" "gs://${BUCKET}/pretrained/orli_base.safetensors" --account="$ACCOUNT"
  fi
fi

# Optionally upload layout photo probe if available locally
PROBE_SRC="${ORLI_LAYOUT_PROBE:-$HOME/Downloads/w_n3.jpeg}"
if [[ -f "$PROBE_SRC" ]]; then
  if ! gcloud storage ls "gs://${BUCKET}/probes/w_n3.jpeg" --account="$ACCOUNT" >/dev/null 2>&1; then
    echo "Uploading layout probe $(basename "$PROBE_SRC") to gs://${BUCKET}/probes/w_n3.jpeg ..."
    gcloud storage cp "$PROBE_SRC" "gs://${BUCKET}/probes/w_n3.jpeg" --account="$ACCOUNT"
  fi
fi

echo "Prepared gs://${BUCKET}, repository ${REPO}, service account ${SA}"
