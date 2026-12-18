# ORLI Cloud Run L4 Training (`orli/gcp-train`)

Finite, GCS-backed NVIDIA L4 Cloud Run Job training for **ORLI v4 / v4.1** (`9-ch R_lum` encoder front-end + `rlum_ms` multi-scale cutout head), mirroring `inksep/gcp-train/`.

## One-time setup & deployment

1. Ensure `.env` (gitignored; see `.env.example`) sets `ORLI_GCP_PROJECT`, `ORLI_GCP_ACCOUNT`, `ORLI_GCP_BUCKET`, `ORLI_GCP_REGION`, and `ORLI_BASE_WEIGHTS`.
2. Provision bucket, Artifact Registry repo (`orli-train`), service account, and base weights (`gs://${ORLI_GCP_BUCKET}/pretrained/orli_base.safetensors`):
   ```bash
   bash orli/gcp-train/setup.sh
   ```
3. Commit your changes to `orli_ft/`, `document_synth/`, and `orli/gcp-train/`, then build/push the `linux/amd64` CUDA image and update the `orli-train-l4` Cloud Run Job (8 CPU, 32 GiB RAM, 1× NVIDIA L4, 6h timeout):
   ```bash
   bash orli/gcp-train/deploy.sh
   ```

## Preparing, submitting, monitoring, and downloading runs

```bash
# 1. Create an immutable local run plan (defaults to ORLI v5)
orli/gcp-train/train prepare orli-v5-rlum-ms-1500 \
  --steps 1500 \
  --description "ORLI v5: rlum_ms 12->48ch mask stem, halo distractor loss, faint-ink + shadow rebalance"

# 2. Submit to Cloud Run Jobs (incurs GCP L4 compute charges)
orli/gcp-train/train submit orli-v5-rlum-ms-1500

# 3. Watch progress & incrementally sync snapshots to local orli_ft/runs/<run-id>
orli/gcp-train/train monitor orli-v5-rlum-ms-1500 --watch --sync

# 4. Download final checkpoints + snapshots into local workbench
orli/gcp-train/train download orli-v5-rlum-ms-1500 --viewer
```

## Resuming & warm-starting
- **Resume an interrupted run:** `orli/gcp-train/train submit <run-id> --resume` (restores `latest.safetensors` + `trainer_state.pt` optimizer state).
- **Warm-start from an earlier run or uploaded weights:**
  ```bash
  orli/gcp-train/train upload-weights path/to/checkpoint.safetensors --name v4_s1000.safetensors
  orli/gcp-train/train prepare orli-v41-cont --init-weights pretrained/v4_s1000.safetensors --steps 800
  ```
