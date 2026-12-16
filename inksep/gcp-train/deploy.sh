#!/usr/bin/env bash
# Run from the repository root. Creates/updates the job but does not execute it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT"
GIT_SHA="$(git rev-parse HEAD)"
# Only claim a revision when all image inputs match HEAD.
if [[ -n "$(git status --porcelain -- ink_sep document_synth data hebrew-fonts.zip 0_p1.jpg inksep/gcp-train/Dockerfile inksep/gcp-train/entrypoint.py inksep/gcp-train/entrypoint_config.py)" ]]; then
  echo "Refusing to deploy: image inputs differ from committed HEAD." >&2
  exit 1
fi
if [[ -n "${INKSEP_IMAGE:-}" && "${INKSEP_IMAGE_GIT_SHA:-}" != "$GIT_SHA" ]]; then
  echo "A prebuilt INKSEP_IMAGE requires INKSEP_IMAGE_GIT_SHA=$GIT_SHA to attest its code revision." >&2
  exit 1
fi
IMAGE="${INKSEP_IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/inksep-train/stage2:$(git rev-parse --short HEAD)-$(date -u +%Y%m%d%H%M%S)}"
if [[ -z "${INKSEP_IMAGE:-}" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --account="$ACCOUNT"
  docker buildx build --platform linux/amd64 --build-arg "SOURCE_GIT_SHA=$GIT_SHA" -f inksep/gcp-train/Dockerfile -t "$IMAGE" --push .
fi
JOB=inksep-stage2-canary
common=(
  --project="$PROJECT" --account="$ACCOUNT" --region="$REGION"
  --image="$IMAGE" --service-account="inksep-train@${PROJECT}.iam.gserviceaccount.com"
  --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy
  --cpu=4 --memory=16Gi --tasks=1 --parallelism=1 --max-retries=0
  --task-timeout=4h
  --update-env-vars="INKSEP_ENTRYPOINT_SCHEMA=2,INKSEP_STAGE1_SUPPORTED=1,INKSEP_GIT_SHA=${GIT_SHA}"
  --add-volume="name=inksep,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount="volume=inksep,mount-path=/mnt/inksep"
)
if gcloud beta run jobs describe "$JOB" --project="$PROJECT" --account="$ACCOUNT" --region="$REGION" >/dev/null 2>&1; then
  gcloud beta run jobs update "$JOB" "${common[@]}"
else
  gcloud beta run jobs create "$JOB" "${common[@]}"
fi
echo "Deployed ${IMAGE}. To run, use execute.sh <unique-run-id>."
