# ORLI v6 Standalone Cloud Run L4 Inference Service

Deploys the standalone ORLI + Aligner + Line Cutouts HTTP server (`orli_ft/server.py`)
as a GCP Cloud Run **Service** backed by an NVIDIA L4 GPU (`europe-west1`, scales to zero).

## Architecture & Weights
- Model: **ORLI v6** (`encoder_input_mode="rlum9ch"`, `mask_stem_mode="rlum_ms"`, `enable_ink_mask=true`)
- Default packaged weights: `orli_ft/runs/orli-v6-calibrated-1500/checkpoints/best.safetensors` (Overall Best Step 1000, bf16 ~285 MB)
- Runtime dependencies: standalone `orli_ft` inference modules only (zero `ink_sep`, zero Kraken, zero PyTorch Lightning)

## Packaging & Deployment

Set `ORLI_API_KEY` in your gitignored `.env` (or environment), then run from repo root:

```bash
# 1. Package the v6 overall-best artifact into dist/orli-v6-cutout
.venv/bin/python -m orli_ft.package

# 2. Build/push image and deploy the Cloud Run L4 service
orli/gcp-serve/deploy.sh
```

Or run both in one step:

```bash
orli/gcp-serve/deploy.sh --package
```

## API Endpoints

- `GET /health` and `GET /ready` — unauthenticated readiness & architecture metadata (used by Cloud Run startup probe)
- `POST /v1/cutouts` — requires `Authorization: Bearer <ORLI_API_KEY>`; unlabeled image -> `line-cutouts/1.0`
- `POST /v1/align` — requires `Authorization: Bearer <ORLI_API_KEY>`; image + `sample-page/1.0` `target_labels` -> `sample-page-aligned/1.0`

### Example calls

```bash
# Readiness check
curl -sS "${ORLI_SERVICE_URL}/health"

# Unlabeled line cutouts
curl -sS -X POST "${ORLI_SERVICE_URL}/v1/cutouts" \
  -H "Authorization: Bearer ${ORLI_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "data:image/jpeg;base64,...", "crop_style": "clean_white", "include_crops": true}'

# Alignment against sample-page/1.0 target labels
curl -sS -X POST "${ORLI_SERVICE_URL}/v1/align" \
  -H "Authorization: Bearer ${ORLI_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "data:image/jpeg;base64,...", "target_labels": {...}}'
```

## Rotating the Bearer Key

```bash
gcloud run services update orli-htr-l4 \
  --project="${ORLI_GCP_PROJECT}" --account="${ORLI_GCP_ACCOUNT}" --region="${ORLI_GCP_REGION:-europe-west1}" \
  --update-env-vars="ORLI_API_KEY=<new-key>"
```
