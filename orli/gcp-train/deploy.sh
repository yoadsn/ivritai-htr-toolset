#!/usr/bin/env bash
# Run from the repository root. Builds/pushes the ORLI L4 training image and creates/updates the Cloud Run Job.
# Does NOT execute a training run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT"
GIT_SHA="$(git rev-parse HEAD)"

# Only claim a revision when all image inputs match committed HEAD.
if [[ -n "$(git status --porcelain -- orli_ft document_synth data hebrew-fonts.zip ink_sep/in_the_wild orli/gcp-train/Dockerfile orli/gcp-train/Dockerfile.dockerignore orli/gcp-train/entrypoint.py orli/gcp-train/entrypoint_config.py)" ]]; then
  echo "Refusing to deploy: ORLI training image inputs differ from committed HEAD." >&2
  exit 1
fi
if [[ -n "${ORLI_IMAGE:-}" && "${ORLI_IMAGE_GIT_SHA:-}" != "$GIT_SHA" ]]; then
  echo "A prebuilt ORLI_IMAGE requires ORLI_IMAGE_GIT_SHA=$GIT_SHA to attest its code revision." >&2
  exit 1
fi

IMAGE="${ORLI_IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/orli-train/trainer:$(git rev-parse --short HEAD)-$(date -u +%Y%m%d%H%M%S)}"
if [[ -z "${ORLI_IMAGE:-}" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --account="$ACCOUNT"
  docker buildx build --platform linux/amd64 --build-arg "SOURCE_GIT_SHA=$GIT_SHA" \
    -f orli/gcp-train/Dockerfile -t "$IMAGE" --push .
fi

common=(
  --project="$PROJECT" --account="$ACCOUNT" --region="$REGION"
  --image="$IMAGE" --service-account="orli-train@${PROJECT}.iam.gserviceaccount.com"
  --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy
  --cpu=8 --memory=32Gi --tasks=1 --parallelism=1 --max-retries=0
  --task-timeout=6h
  --update-env-vars="ORLI_ENTRYPOINT_SCHEMA=1,ORLI_GIT_SHA=${GIT_SHA}"
  --add-volume="name=orli,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount="volume=orli,mount-path=/mnt/orli"
)
if gcloud beta run jobs describe "$JOB" --project="$PROJECT" --account="$ACCOUNT" --region="$REGION" >/dev/null 2>&1; then
  gcloud beta run jobs update "$JOB" "${common[@]}"
else
  gcloud beta run jobs create "$JOB" "${common[@]}"
fi
echo "Deployed ${IMAGE} to Cloud Run Job ${JOB}. Prepare & submit with: orli/gcp-train/train prepare <run-id>"
