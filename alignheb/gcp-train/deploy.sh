#!/usr/bin/env bash
# Builds and deploys a job; never executes it. Run from repository root.
set -euo pipefail
: "${ACCOUNT:?}" "${PROJECT:?}" "${REGION:?}" "${JOB:?}" "${SERVICE_ACCOUNT:?}" "${IMAGE:?}"
: "${CACHE_URI:?}" "${RUN_URI:?}" "${STEPS:?}"
: "${SEED:?}" "${SCALE_SIGMA:?}" "${CHECKPOINT_EVERY:?}"
WARM_START_URI="${WARM_START_URI:-}"
export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT" CLOUDSDK_CORE_PROJECT="$PROJECT"
if [[ "$IMAGE" != *@sha256:* ]]; then
  metadata="$(mktemp)"
  trap 'rm -f "$metadata"' EXIT
  docker buildx build --platform linux/amd64 --push --metadata-file "$metadata" \
    -f alignheb/gcp-train/Dockerfile -t "$IMAGE" .
  digest="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$metadata")"
  repository="${IMAGE%:*}"
  IMAGE="${repository}@${digest}"
fi
args=(
  --account="$ACCOUNT" --project="$PROJECT" --region="$REGION" --image="$IMAGE"
  --service-account="$SERVICE_ACCOUNT"
  --gpu=1 --gpu-type=nvidia-l4 --no-gpu-zonal-redundancy
  --cpu=4 --memory=16Gi --tasks=1 --parallelism=1 --max-retries=2
  --task-timeout=6h
  --set-env-vars="CACHE_URI=${CACHE_URI},RUN_URI=${RUN_URI},WARM_START_URI=${WARM_START_URI},TRAINER_IMAGE=${IMAGE},STEPS=${STEPS},SEED=${SEED},SCALE_SIGMA=${SCALE_SIGMA},CHECKPOINT_EVERY=${CHECKPOINT_EVERY}"
)
# GPU task timeouts above one hour require the long-running GPU Jobs preview.
gcloud beta run jobs deploy "$JOB" "${args[@]}"
echo "Deployed $IMAGE to $JOB. Execute separately after verifying configuration."
