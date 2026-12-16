#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
REPO=inksep-train
SA="inksep-train@${PROJECT}.iam.gserviceaccount.com"

if ! gcloud storage buckets describe "gs://${BUCKET}" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --project="$PROJECT" --account="$ACCOUNT" --uniform-bucket-level-access
fi
if ! gcloud artifacts repositories describe "$REPO" --location="$REGION" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" --project="$PROJECT" --account="$ACCOUNT"
fi
if ! gcloud iam service-accounts describe "$SA" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud iam service-accounts create inksep-train --project="$PROJECT" --account="$ACCOUNT" --display-name="InkSep Cloud Run training"
fi
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
  --member="serviceAccount:${SA}" --role=roles/storage.objectUser --account="$ACCOUNT"
gcloud artifacts repositories add-iam-policy-binding "$REPO" --location="$REGION" \
  --project="$PROJECT" --member="serviceAccount:${SA}" --role=roles/artifactregistry.reader --account="$ACCOUNT"
echo "Prepared gs://${BUCKET}, repository ${REPO}, service account ${SA}"
