#!/usr/bin/env bash
# Run from the repository root.
# Packages (optionally via --package), builds/pushes the standalone ORLI v6 L4 inference image,
# and creates/updates the Cloud Run L4 Service with Bearer API key authentication.
set -euo pipefail

DO_PACKAGE=0
for arg in "$@"; do
  case "$arg" in
    --package) DO_PACKAGE=1 ;;
    *) echo "Unknown argument: $arg (supported: --package)" >&2; exit 2 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
export CLOUDSDK_CORE_ACCOUNT="$ACCOUNT"

if [[ "$DO_PACKAGE" -eq 1 ]]; then
  PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
  "$PYTHON" -m orli_ft.package --out "$ARTIFACT_DIR" --dtype bf16
fi

for req in model.safetensors config.json manifest.json Dockerfile.infer Dockerfile.infer.dockerignore; do
  if [[ ! -f "${ARTIFACT_DIR}/${req}" ]]; then
    echo "Missing ${ARTIFACT_DIR}/${req}. Package first with: .venv/bin/python -m orli_ft.package --out ${ARTIFACT_DIR}" >&2
    exit 1
  fi
done

if [[ -z "${ORLI_API_KEY:-}" ]]; then
  echo "Refusing to deploy: set ORLI_API_KEY in .env or the environment before deploying." >&2
  exit 1
fi

# Idempotently provision Artifact Registry repo and least-privilege service account
if ! gcloud artifacts repositories describe "$REPO" --location="$REGION" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$PROJECT" \
    --account="$ACCOUNT" \
    --description="ORLI standalone L4 inference server images"
fi

if ! gcloud iam service-accounts describe "$SA" --project="$PROJECT" --account="$ACCOUNT" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$SA_NAME" \
    --project="$PROJECT" \
    --account="$ACCOUNT" \
    --display-name="ORLI Cloud Run L4 inference service"
fi

gcloud artifacts repositories add-iam-policy-binding "$REPO" \
  --location="$REGION" \
  --project="$PROJECT" \
  --account="$ACCOUNT" \
  --member="serviceAccount:${SA}" \
  --role=roles/artifactregistry.reader >/dev/null

GIT_SHA="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo local)"
TAG="v6-${SHORT_SHA}-$(date -u +%Y%m%d%H%M%S)"
IMAGE="${ORLI_SERVE_IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/server:${TAG}}"

if [[ -z "${ORLI_SERVE_IMAGE:-}" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --account="$ACCOUNT"
  docker buildx build \
    --platform linux/amd64 \
    --build-arg "SOURCE_GIT_SHA=${GIT_SHA}" \
    --build-arg "ARTIFACT_DIR=${ARTIFACT_DIR}" \
    -f "${ARTIFACT_DIR}/Dockerfile.infer" \
    -t "$IMAGE" \
    --push .
fi

# Pass secrets via a temporary mode-600 YAML env file (never exposed on command line)
ENV_DIR="$(mktemp -d "${TMPDIR:-/tmp}/orli-serve-env.XXXXXX")"
trap 'rm -rf "$ENV_DIR"' EXIT
chmod 700 "$ENV_DIR"
ENV_FILE="${ENV_DIR}/env.yaml"
(umask 077 && touch "$ENV_FILE")
ORLI_ENV_FILE="$ENV_FILE" python3 - <<'PY'
import json, os
data = {
    "ORLI_REQUIRE_AUTH": "1",
    "ORLI_API_KEY": os.environ["ORLI_API_KEY"].strip(),
}
with open(os.environ["ORLI_ENV_FILE"], "w", encoding="utf-8") as f:
    for k, v in data.items():
        f.write(f"{k}: {json.dumps(v)}\n")
PY

gcloud run deploy "$SERVICE" \
  --project="$PROJECT" \
  --account="$ACCOUNT" \
  --region="$REGION" \
  --image="$IMAGE" \
  --service-account="$SA" \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --cpu=4 \
  --memory=16Gi \
  --no-cpu-throttling \
  --cpu-boost \
  --concurrency="$CONCURRENCY" \
  --timeout="$TIMEOUT" \
  --min-instances=0 \
  --max-instances="$MAX_INSTANCES" \
  --port=8080 \
  --execution-environment=gen2 \
  --allow-unauthenticated \
  --startup-probe="httpGet.path=/ready,httpGet.port=8080,periodSeconds=5,failureThreshold=48,timeoutSeconds=3" \
  --env-vars-file="$ENV_FILE"

SERVICE_URL="$(gcloud run services describe "$SERVICE" --project="$PROJECT" --account="$ACCOUNT" --region="$REGION" --format='value(status.url)')"
echo "Deployed ${IMAGE} to Cloud Run Service ${SERVICE}: ${SERVICE_URL}"
