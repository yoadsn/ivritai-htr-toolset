#!/usr/bin/env bash
# Run from the repository root. Builds/pushes the lightweight CPU Hebrew HTR generator image
# and creates/updates the 32-core (4 tasks x 8 vCPUs) Cloud Run Job.
set -euo pipefail

ACCOUNT="${GCP_ACCOUNT:-yoadsn@gmail.com}"
PROJECT="${GCP_PROJECT:-project-71583fab-5cd0-4bba-a6f}"
REGION="${GCP_REGION:-europe-west1}"
AR_REPO="${GCP_AR_REPO:-orli-train}"
JOB="${GCP_JOB:-hebrew-htr-synth-gen}"
SA="${GCP_SA:-orli-train@${PROJECT}.iam.gserviceaccount.com}"

export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT"
GIT_SHA="$(git rev-parse HEAD)"
SHORT_SHA="$(git rev-parse --short HEAD)"
IMAGE="${HTR_GEN_IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}/${JOB}:${SHORT_SHA}-$(date -u +%Y%m%d%H%M%S)}"

if [[ -z "${HTR_GEN_IMAGE:-}" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --account="$ACCOUNT"
  docker buildx build --platform linux/amd64 \
    --build-arg "SOURCE_GIT_SHA=${GIT_SHA}" \
    -f document_synth/gcp_gen/Dockerfile \
    -t "$IMAGE" \
    --push .
fi

common=(
  --project="$PROJECT"
  --account="$ACCOUNT"
  --region="$REGION"
  --image="$IMAGE"
  --service-account="$SA"
  --cpu=8
  --memory=16Gi
  --tasks=4
  --parallelism=4
  --max-retries=1
  --task-timeout=14400s
  --update-env-vars="HTR_GEN_GIT_SHA=${GIT_SHA},WORKERS=8,BASE_SEED=20261225,WRITER_SPLIT_SEED=731,HELDOUT_WRITERS=20,JPEG_QUALITY=93,GCS_CORPUS_URI=gs://project-71583fab-5cd0-4bba-a6f-orli-train/datasets/_assets/hewiki_prose_v1/hewiki_2500.txt"
)

if gcloud run jobs describe "$JOB" --project="$PROJECT" --account="$ACCOUNT" --region="$REGION" >/dev/null 2>&1; then
  gcloud run jobs update "$JOB" "${common[@]}"
else
  gcloud run jobs create "$JOB" "${common[@]}"
fi

echo "Deployed ${IMAGE} to Cloud Run Job ${JOB} (4 tasks x 8 vCPUs = 32 cores)."
