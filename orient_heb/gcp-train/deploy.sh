#!/usr/bin/env bash
# Run from the repository root. Builds/pushes the Orient Heb L4 training image
# and creates/updates the Cloud Run Job (does NOT execute a training run).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT"
GIT_SHA="$(git rev-parse HEAD)"

IMAGE="${ORIENT_HEB_IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/orli-train/orient-heb-trainer:$(git rev-parse --short HEAD)-$(date -u +%Y%m%d%H%M%S)}"
if [[ -z "${ORIENT_HEB_IMAGE:-}" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --account="$ACCOUNT"
  docker buildx build --platform linux/amd64 --build-arg "SOURCE_GIT_SHA=$GIT_SHA" \
    -f orient_heb/gcp-train/Dockerfile -t "$IMAGE" --push .
fi

common=(
  --project="$PROJECT" --account="$ACCOUNT" --region="$REGION"
  --image="$IMAGE" --service-account="orli-train@${PROJECT}.iam.gserviceaccount.com"
  --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy
  --cpu=8 --memory=32Gi --tasks=1 --parallelism=1 --max-retries=0
  --task-timeout=4h
  --update-env-vars="ORIENT_GIT_SHA=${GIT_SHA}"
  --add-volume="name=orli,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount="volume=orli,mount-path=/mnt/orli"
)
if gcloud beta run jobs describe "$JOB" --project="$PROJECT" --account="$ACCOUNT" --region="$REGION" >/dev/null 2>&1; then
  gcloud beta run jobs update "$JOB" "${common[@]}"
else
  gcloud beta run jobs create "$JOB" "${common[@]}"
fi
echo "Deployed ${IMAGE} to Cloud Run Job ${JOB}. Submit with: orient_heb/gcp-train/train submit <run-id>"
