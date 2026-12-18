# `orli_ft` — Standalone Kraken-Free PyTorch ORLI Finetuning

Portable pure-PyTorch finetuning and inference for [ORLI](https://github.com/mittagessen/orli) (`ConvNeXtV2-Tiny` + `OrliHybridNeck` + 12-layer Llama-style Fusion Decoder + multi-anchor iterative/local `CurveRegressionHead`, 148.6M params), with **zero Kraken or PyTorch Lightning dependencies**.

Trains directly on full-page degraded RGB images from `document_synth.synth` (parallel to InkSep Stage 1+2) using exact ground-truth curved baselines in true reading order (including RTL right-page-first two-page Hebrew spreads, 2D cylindrical curl, and 3D arched/rolled pages).

## Architecture & Portability

- **Core model (`orli_ft/core/`)**: Vendored Kraken-free `fusion.py`, `modules/*.py`, and `metrics.py` (`torch` + `timm` + `scipy` only; zero custom CUDA kernels).
- **Model & weight loader (`orli_ft/model.py`)**:
  - Loads Kraken's published `orli_base.safetensors` directly (strips UUID prefixes and reads `kraken_meta`) OR clean `{model.safetensors, config.json}` checkpoints saved by this package.
  - Supports gradient checkpointing on both encoder and decoder (`--grad-checkpoint`) and optional encoder freezing (`--freeze-encoder`).
  - Runs across **Apple Silicon MPS**, **AMD ROCm** (`--device cuda`), **NVIDIA CUDA** (`--device cuda`), and **CPU**.
- **Hebrew-focused multi-script data (`orli_ft/data.py`)**:
  - Default mix: `70%` Hebrew (`hebrew_hand`, `hebrew_all`, `digital_notes`), `28%` Other scripts (`multiscript`, `math_notes`, `casia_online`, `exotic_scripts`, `asemic`), `2%` `pure_negative` blank pages.
  - Fixed 12-page multi-script validation suite (`6` Hebrew + `5` Other scripts: Latin, Cyrillic, Chinese CASIA, Exotic holdout, 2D Math + `1` Pure Negative) plus `4` real in-the-wild visual probes (`0_p1.jpg`, `wild_01`, `wild_06`, `wild_04`).
  - Evaluates with **both** teacher-forced loss **and** real autoregressive `generate()` (Baseline F1, Precision, Recall, Kendall's τ reading order, EOS-reached rate, duplicate count).

## Quick Start

At the repository root, run `uv sync --extra orli-train` for finetuning, or
`uv sync --extra orli-infer` for inference-only use. The unified workbench
uses `uv sync --extra workbench`. The exported L4 Docker image uses its own
Python 3.11 runtime requirements and does not use the root environment.

### Apple Silicon MPS (local smoke / initial domain adaptation)

```bash
.venv/bin/python -m orli_ft.train \
  --run-name orli_hebrew_mps_v1 \
  --device auto --precision bf16 --image-size 1920x1440 \
  --steps 30 --batch-size 1 --grad-accum 4 \
  --lr 2.5e-5 --warmup-steps 5 --eval-every 10 \
  --freeze-encoder --grad-checkpoint
```

### AMD ROCm / NVIDIA CUDA (larger finetune, full or encoder-unfrozen)

For the layout adaptation run on a **fresh ROCm checkout**, install the local
assets listed in `ARTIFACTS.md`, including `dist/orli-v2-cutout`. From the root:

```bash
bash scripts/setup_rocm.sh rocm7.2  # substitute the host's supported PyTorch channel
bash scripts/train_orli_rocm.sh
```

The shared `.venv` supports both InkSep and ORLI. Use `.venv/bin/python`
directly on this machine to preserve the HIP wheels. The launcher verifies
the artifact, then jointly tunes the line decoder and mask head for 1,000
steps with a frozen encoder. Override options at the end of the command.
`--layout-ratio 0.35` selects 35% of eligible font pages for alternating
blocks, A4 cells, A5 partial pages, square notes and lists. Standalone lists
and prose followed by lists each get 15% of the layout draws. Each marker
and its text share a baseline. Half the layout samples also get small
position shifts with optional blur. The generic trainer defaults to zero.
When enabled, ten extra pages get a separate `layout`
metric in `metrics.jsonl`; improvements over step zero save
`checkpoints/best_layout.safetensors`. Check the legacy scores and inspect
the short continuations in `snapshots/` before selecting a checkpoint.
`--layout-probe PATH` adds a local original photo to evaluation snapshots
(including a copy of the image); it is never used as training data.

On Windows with an existing HIP `.venv`, use `scripts\train_orli_rocm.cmd`
from the checkout root. The Snapir checkout is `C:\ml\ivritai-htr-toolset`;
the previous InkSep runs remain in `C:\ml\ink-sep`. Monitor the new runs
via `orli_ft\runs\<name>\status.json` and `metrics.jsonl`.

For a generic training run:

```bash
python -m orli_ft.train \
  --run-name orli_hebrew_gpu_v1 \
  --device cuda --precision bf16 --image-size 1920x1440 \
  --steps 1000 --batch-size 2 --grad-accum 8 --num-workers 4 \
  --lr 3e-5 --warmup-steps 50 --eval-every 100 \
  --no-freeze-encoder --grad-checkpoint
```

*(When `--no-freeze-encoder` is set, AdamW applies differential LRs: `0.1×` on ConvNeXtV2 encoder, `1.0×` on neck + decoder, `5.0×` on curve regressor.)*

## Live Training Monitor Tab

Start the unified workbench and open **`http://127.0.0.1:8002/#orli-train`**:

```bash
.venv/bin/python -m workbench.viewer --port 8002
```

The **ORLI Finetune** tab tracks Hebrew vs. Other-Scripts autoregressive F1, Kendall's τ reading order, EOS/duplicate health, teacher-forced losses, Step 0 vs. Step N side-by-side visual baseline overlays (synthetic + real in-the-wild pages), and a live synthetic GT baseline QC inspector.

## Standalone Inference Artifact (NVIDIA L4 / CUDA, MPS, CPU)

The inference runtime (`orli_ft/pipeline.py`, `orli_ft/model.py`, `orli_ft/seam_polygon.py`, `orli_ft/server.py`, `orli_ft/core/`) has **zero dependencies on `ink_sep`, Kraken, or PyTorch Lightning** and serves two workflows from the exact same `OrliModel` + `InkMaskFPNHead` + CC-aware Viterbi seam carving checkpoint:

1. **Aligned Labels (`POST /v1/align` · `sample-page-aligned/1.0`)**: Accepts a donated image + `sample-page/1.0` target labels JSON and returns aligned curved baselines, tight non-overlapping cutout polygons, area-aware spacing, and confidence diagnostics.
2. **Unlabeled Line Cutouts (`POST /v1/cutouts` · `line-cutouts/1.0`)**: Accepts any raw unlabeled image (no page/areas or target labels) and returns ordered line baselines, tight Viterbi polygons, and polygon-masked line cutout strips (`dimmed`, `clean_white`, or `raw_bbox`) ready for line-by-line manual tagging or HTR recognition.

### 1. Package the Artifact (bf16 weights + manifest + L4 Dockerfile)

```bash
.venv/bin/python -m orli_ft.package \
  --checkpoint orli_ft/runs/orli-v6-calibrated-1500/checkpoints/best.safetensors \
  --out dist/orli-v6-cutout \
  --dtype bf16
```

### 2. Run the Inference Server (NVIDIA L4 / CUDA, Cloud Run L4, or local MPS)

```bash
# Directly on an NVIDIA L4 GPU (bf16 Tensor Cores + TF32)
ORLI_API_KEY="<bearer-key>" ORLI_REQUIRE_AUTH=1 python -m orli_ft.server \
  --artifact dist/orli-v6-cutout \
  --device cuda --precision bf16 --host 0.0.0.0 --port 8080 --warmup

# Build & run the generated L4 container locally
docker build --platform linux/amd64 -f dist/orli-v6-cutout/Dockerfile.infer -t orli-htr-server:latest .
docker run --gpus all -p 8080:8080 -e ORLI_API_KEY="<bearer-key>" -e ORLI_REQUIRE_AUTH=1 orli-htr-server:latest

# Or deploy directly to GCP Cloud Run L4 Service (see orli/gcp-serve/README.md)
orli/gcp-serve/deploy.sh
```

### 3. CLI & Live Testing in the Viewer

```bash
# CLI: Align image + target JSON
.venv/bin/python -m orli_ft.pipeline align --checkpoint dist/orli-v6-cutout --image page.jpg --target page.json --out aligned.json

# CLI: Unlabeled image -> line cutouts
.venv/bin/python -m orli_ft.pipeline cutouts --checkpoint dist/orli-v6-cutout --image raw_page.jpg --crop-style clean_white --include-crops --out cutouts.json
```

Open **`http://127.0.0.1:8002/#line-cutouts`** in the viewer to upload/paste any unlabeled image (or test against the 34 in-the-wild & 45 unlabeled donated photos), switch between `Dimmed QC` / `Clean Masked` / `Raw BBox` cutouts, type line-by-line manual transcriptions, and download `line-cutouts/1.0` JSON.
