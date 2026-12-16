# Finetuning ORLI — Standalone PyTorch Strategy

This document outlines how to decouple [ORLI](https://github.com/mittagessen/orli) (`orli_base.safetensors`, 148.6M params) from Kraken and PyTorch Lightning so we can finetune and serve it in a modern, portable PyTorch pipeline across **CUDA**, **AMD ROCm**, and **Apple Silicon MPS**.

> **Status:** Design plan only. The current `archive/orli-comparison/` experiment remains inference-only against the published Zenodo weights (`orli@7996f29`, `bf16-true`).

---

## 1. Core Decision: Vendor & Strip, Don't Rewrite From Scratch

Inspecting `orli@7996f29` shows that the neural network itself has **zero Kraken or Lightning dependencies**:

| Upstream component (`orli@7996f29`) | Size | Coupling | Migration action |
| --- | ---: | --- | --- |
| `orli/fusion.py` + `orli/modules/*.py` | 3,009 LOC | None (`torch` + `timm` only; Apache-2.0 / BSD-3) | **Vendor as-is** into a standalone `orli_core/` package |
| `orli/orli.py` (`OrliModel`) | 440 LOC | Thin wrapper (`SegmentationBaseModel`, `Fabric`, Kraken `Segmentation` / optional `polygonize`) | Replace with ~120 LOC plain `nn.Module` + pure-PyTorch `generate()` |
| `orli/model.py` (`model_step`) | ~90 LOC core / 675 LOC total | Lightning wrapper around a ~90-line pure-PyTorch loss function | Port `model_step` into our own training loop |
| `orli/metrics.py` | ~300 LOC | None (pure PyTorch / NumPy) | Vendor for autoregressive page-level evaluation |
| `orli/dataset.py` + `cli/` + `configs.py` | ~700 LOC | `kraken.lib.xml.XMLPage`, Lightning DataModule, Linux-only `ctypes.CDLL("libc.so.6")` in `collate_curves` | **Drop completely**; replace with our own `Dataset` / `DataLoader` |

**Why vendor instead of rewriting from scratch:**
- The core modules are already modern PyTorch (`timm` ConvNeXtV2, vendored `torchtune` Llama-style GQA + 1D RoPE + KV-cache, `F.scaled_dot_product_attention`, `F.grid_sample`, zero custom CUDA kernels).
- Rewriting 3,000 lines from scratch risks subtle numerical drift against the 148.6M pretrained weights (we already saw how a small `inverse_sigmoid` precision mismatch broke `orli_base.safetensors` under `mittagessen/orli#11`).
- Stripping Kraken/Lightning gives us **bit-exact parity on day one** in ~1–2 hours of engineering.

---

## 2. Weight Migration (Kraken `safetensors` → Clean Bundle)

The published `orli_base.safetensors` file is already standard `safetensors` containing **633 `float32` tensors** (~594 MB on disk; ~283 MB in `bf16`). Only two Kraken conventions wrap it:

1. Every tensor key carries a UUID prefix: `<uuid>.nn.encoder...`, `<uuid>.nn.adapter...`, `<uuid>.nn.decoder...`, `<uuid>.nn.regressor...`.
2. The file's `kraken_meta` header stores a JSON dict with `model_variant` (`"tiny"`), `image_size` (`[1920, 1440]`), `baseline_num_points` (`16`), and the `8 × 21` `anchors` array.

**One-time conversion script (`convert_weights.py`):**
- Read `orli_base.safetensors` via `safetensors.safe_open`.
- Strip `<uuid>.nn.` (or `<uuid>.`) from every key and save a clean `model.safetensors`.
- Extract `model_variant`, `image_size`, `baseline_num_points`, and `anchors` into a sibling `config.json`.
- **Parity gate (mandatory before step 0 of training):** Load `{model.safetensors, config.json}` into the standalone `OrliModel`, run `generate()` in `bf16` on reference pages (`0_p1.jpg` and our Hebrew/English/Runic fixtures), and assert line counts, EOS termination, and polyline coordinates match the pinned `orli@7996f29` server (`127.0.0.1:8004`).

---

## 3. Training Loop & Objective

ORLI does **not** use Hungarian matching or autoregressive unrolling during training. It trains via **parallel teacher-forcing** in a single forward pass per batch:

### Sample encoding
For each page image and its **reading-order-sorted** ground-truth baselines:
1. Resize RGB image to `(H, W)` (default `1920 × 1440`, or `1280 × 960` for lower VRAM) and normalize with ImageNet mean/std.
2. Clamp each baseline polyline to normalized `[0, 1]²`, arc-length resample to `16` evenly spaced points (`[16, 2]`), and encode into the bounded 21D local-frame vector `[cx, cy, L/√2, (sin θ + 1)/2, (cos θ + 1)/2, d₀ + 0.5 … d₁₅ + 0.5]` using `orli/modules/baseline.py`.
3. Build sequence `[BOS, line_1, ..., line_N, EOS]`:
   - `tokens`: `[L, 4]` one-hot over `{0: PAD, 1: BOS, 2: EOS, 3: LINE}`
   - `curves`: `[L, 21]` (`zeros` at `BOS`, `-1` at `EOS`)
   - `polylines`: `[L, 32]` (flattened `[16, 2]`)
   - Pad batch to longest sequence in batch (NOT dataset-wide max) with `-1` and mask `-1 → 0` on decoder inputs.

### Loss (`L = L_cls + L_curve + L_anchor`)
Next-token shifted targets `(t → t + 1)` with causal self-attention:
- **`L_cls` (token head):** Focal cross-entropy (`γ = 2.0`) over 4 classes, averaged across all 4 decoder tap layers (`layers 3, 6, 9, 12`).
- **`L_anchor` (anchor classifier):** Sigmoid focal loss (`α = 0.25, γ = 2.0`) over the 8 anchors on `LINE` steps only; GT anchor is the nearest anchor by L1 16-point polyline distance.
- **`L_curve` (iterative + local refiner):** Averaged over all 5 curve stages (4 decoder taps + 1 local `grid_sample` refiner):
  `L1(pred_16pts, gt_16pts) + L1(pred_21D, gt_21D)`, normalized by the number of valid curve targets.

### Optimizer, LR schedule & freezing
- **Optimizer:** Use standard **`AdamW`** (`betas=(0.9, 0.999)`, `weight_decay=1e-4`) instead of upstream's `MuonAdamW` for finetuning. `Muon` requires Newton-Schulz matrix ops that are fragile on MPS/ROCm and unnecessary when adapting pretrained weights.
- **Differential learning rates (preserve upstream ratios, scaled down for finetuning):**
  - `encoder` (`ConvNeXtV2-Tiny`, 27.9M): **frozen initially** (or `0.1 × base_lr` when adapting to a shifted visual domain such as InkSep-cleaned ink-on-white pages).
  - `adapter` (FPN/PAN neck, 15.4M) + `decoder` (12L Fusion, 99.6M): `1.0 × base_lr` (start around `3e-5` to `5e-5` for finetuning vs `1e-4` pretraining).
  - `regressor` (curve heads + local refiner, 5.7M): `5.0 × base_lr`.
- **Schedule:** Linear warmup (5–10% of steps) + cosine decay to `0.1 × base_lr`, gradient clipping `1.0`.

---

## 4. Hardware Portability (CUDA / AMD ROCm / Apple Silicon MPS)

Because ORLI uses **only standard PyTorch ops** (no custom CUDA extensions), portability is strong — with four specific bottlenecks to manage:

1. **Memory is dominated by `46,560` visual tokens (`1920 × 1440`):**
   - Every decoder cross-attention layer attends `[B, 9, S_lines, 46560]`.
   - Enable **gradient checkpointing** on ConvNeXtV2 stages and the 12 fusion decoder layers.
   - Use **micro-batch `B = 1..2`** with gradient accumulation to reach an effective batch of `16–64`.
   - Ensure `F.scaled_dot_product_attention` hits Flash/Mem-Efficient kernels on CUDA/ROCm (avoid naive math fallback, which OOMs on long line counts).
   - If VRAM is tight, `1280 × 960` shrinks visual memory to `20,693` tokens (~2.2× smaller) without changing weights because 2D sincos embeddings are computed dynamically.
2. **Apple Silicon MPS caveats:**
   - Upstream `collate_curves` calls `ctypes.CDLL("libc.so.6").malloc_trim(0)` (Linux-only crash) — eliminated by our custom dataloader.
   - Keep `torch.compile` **disabled on MPS** (opt-in on CUDA only).
   - Smoke-test backward through `F.grid_sample(..., padding_mode='border', align_corners=True)` on MPS early (`curves.detach()` avoids grid gradients, so only feature-map gradients run, but verify numerically on the active PyTorch build).
   - Throughput reality: inference takes ~2–5 s/page on MPS, so full backprop at `1920 × 1440` will be ~3–10 s/step. Practical for small finetunes (hundreds to ~2k pages, especially with frozen encoder); move to CUDA or ROCm for larger runs.
3. **AMD ROCm caveats:**
   - Works out of the box with standard PyTorch ROCm wheels (`SDPA` + `ConvNeXtV2` + `grid_sample`).
   - Keep `torch.compile` opt-in and stick to `AdamW` over `Muon`.
   - Verify `bf16` autocast support for the target GPU arch (RDNA3/RDNA4/CDNA).
4. **Precision & the `inverse_sigmoid` quirk (`mittagessen/orli#11`):**
   - Keep master weights in `fp32` and train with `torch.amp.autocast(device_type, dtype=torch.bfloat16)` (or `bf16` eval matching the training autocast).
   - During finetuning, explicitly match the `inverse_sigmoid` clamp behavior between training and validation inference so there is no train/eval distribution gap.

---

## 5. ML & Data Gotchas Specific to ORLI

1. **Teacher-forced `val_loss` hides autoregressive collapse:**
   - ORLI trains with 100% teacher forcing (no scheduled sampling). On small datasets, `val_loss` can keep dropping while free-running inference starts **repeating lines or emitting early `EOS`**.
   - **Rule:** Run actual autoregressive `generate()` on a validation split every epoch and track:
     - Baseline precision / recall / F1 (via vendored `orli/metrics.py`)
     - Reading-order accuracy (Kendall's τ / pairwise agreement)
     - `eos_reached` rate (truncation / cap hits) and suspected duplicate rate
2. **Keep the 8 pretrained anchors unless intentionally changing geometry:**
   - All 6 horizontal anchors in `orli_base.safetensors` point L→R (`θ ≈ 0°`); 2 vertical anchors point T→B (`θ ≈ +90°`).
   - Do **not** recompute anchors for normal domain adaptation (Hebrew notebooks, InkSep-cleaned pages, marginalia, math). Keep canonical L→R baseline point order and let the autoregressive decoder learn page/column reading order.
   - Only recompute anchors if intentionally teaching a new point orientation (e.g., R→L intra-line vectors or upside-down text) with substantial training data.
3. **Add geometry-preserving augmentations:**
   - Upstream `DefaultAugmenter` is photometric-only (color jitter, blur, grayscale, dropout).
   - For small-dataset finetuning, add mild **geometric augmentations** (small rotation ±5°, random scale/crop, mild perspective) that transform both the image and GT polylines while clipping/dropping out-of-frame lines and preserving their reading order.
4. **Input domain choice (raw vs. InkSep-cleaned):**
   - If finetuning specifically to run downstream of InkSep, train on a **50/50 mix of raw photos and InkSep clean-ink outputs** (or InkSep-only with light background/noise augmentation) and unfreeze the encoder at `0.1 × base_lr` after 1–2 warmup epochs so ConvNeXtV2 adapts to clean white-background ink.

---

## 6. Phased Implementation Plan

1. **Phase 1 — Standalone `orli_core` + Parity Test (~2 hours):**
   - Extract `fusion.py`, `modules/*.py`, `metrics.py`; write clean `OrliModel` + `convert_weights.py`.
   - Verify exact inference parity against `archive/orli-comparison/server.py` (`orli@7996f29`) on all test fixtures.
2. **Phase 2 — Minimal Training Harness + 10-Page Overfit Check (~half day):**
   - Implement clean PyTorch training script (`accelerate` or plain PyTorch + DDP/MPS/ROCm device abstraction), custom JSON/Parquet baseline dataset, `AdamW` differential LRs, gradient checkpointing, and periodic autoregressive validation.
   - Overfit 5–10 annotated pages on local hardware to confirm backward stability (including `grid_sample`), VRAM budget, and clean `EOS` convergence.
3. **Phase 3 — Domain Finetune & Evaluation:**
   - Finetune with frozen encoder first (baseline), then unfreeze encoder at `0.1 × lr` with photometric + mild geometric augmentation.
   - Compare raw vs. InkSep-cleaned inputs on held-out annotated pages using baseline F1, Kendall's τ, and visual overlays in InkSep Lab's `#orli` tab.
