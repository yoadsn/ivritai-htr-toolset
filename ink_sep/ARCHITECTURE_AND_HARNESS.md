# Architecture & Synthetic Training Harness: Perceptual Ink-Only Separation (`InkSep-UNet`)

## Motivation & Core Hypothesis

Hand-crafted preprocessing (chromaticity paper masks, 1D horizontal median ruled-line removal, hysteresis thresholding) works on a single clean photograph like `0_p1.jpg`, but breaks on curved rulings near the spine, rotated pages, novel cluttered backgrounds, or faint strokes crossing dark lines.

Human perception solves this effortlessly regardless of script: when reading a messy notebook page, paper hue, cast shadows, ruled lines, bleed-through, and floral covers disappear, leaving only ink strokes that exhibit the **cadence, layout, and ballistic geometry of human writing**. Because scripts evolved for human legibility, this perceptual separation can be learned **supervised from synthetic data** where known script-like ink layers are physically composited onto diverse cluttered/ruled/noisy backgrounds, and the target is the clean ink-only layer.

---

## 1. Empirical Grounding (`0_p1.jpg` & Downstream `hebrew_bezier/generate.py`)

Measured properties of `0_p1.jpg` (`768 × 1024` RGB):
- **Stroke width:** median skeleton half-width `1.0 px` (`1.5–2.8 px` full width).
- **Character & ruling geometry:** cursive x-height `14–20 px`; ascenders/descenders (`ל`, `ך`, `ן`, `ף`, `ץ`) `35–50 px`; vertical ruling period `35.0 px` with cylindrical gutter curl (`x < 160`).
- **Contrast overlap:** empty-margin ruled lines are `12–29` gray levels darker than paper, overlapping directly with faint ballpoint strokes (`18–38` gray levels).
- **Clutter:** reverse-side bleed-through, pink/purple floral notebook border, woven desk texture, fingers, tilted margin notes, cross-outs, and corner page numbers (`17`).

Downstream coupling to `hebrew_bezier/generate.py`:
- **1 px gap intolerance:** a 1–2 px dropout at a ruled-line crossing splits `graph_paths()` into disconnected components that `merge_paths()` cannot rejoin.
- **2 px spur intolerance:** `prune_skeleton()` only removes leaf spurs with `arc <= 0.8 * r` (`~0.8 px`). Residual ruled-line stubs `≥ 2 px` create false junctions and corrupt `_outgoing_tangent()`.
- **Width fidelity:** over-thickening merges tight cursive loops (`ע`, `ם`, `פ`, `ש`); over-thinning shatters Lee skeletons.

---

## 2. Perceptual Scales, Patch Size & Multi-Scale Strategy

Human separation integrates three nested scales:
1. **Micro (`1.5–3.5 px` at ~115 DPI):** sharp front-surface nib edge vs. diffused bleed-through and soft shadows.
2. **Meso (`25–90 px`):** ballistic pen curvature, loops, stroke endings, and word cadence vs. zero-curvature rulings and filled floral petals.
3. **Macro (`120–260 px`):** multi-line rhythm (4–6 ruled-line periods) to track curved rulings across word gaps and subtract them beneath ink crossings.

### Patching, Scale Normalization & Seamless Tiling
- **Training patch size:** **`384 × 384 px`** (~11 ruled lines vertically, half a page horizontally at `0_p1.jpg` scale; `192 × 192` is the minimum viable floor).
- **Required empirical Effective Receptive Field (ERF):** **`≥ 180 px`** (theoretical RF `> 350 px`).
- **Canonical stroke-scale normalization at inference:** estimate characteristic stroke width `w_hat` (<3 ms via gradient/LoG peak) and resize so typical strokes land around **`2.5–3.5 px`** (`~1000–1400 px` short side for A4/A5 pages; `0_p1.jpg` runs in a single un-tiled pass at `768×1024` or `1.25×` upscaled `960×1280`). Train with wide continuous scale jitter (`w ∈ [1.3, 6.5] px`, line spacing `22–95 px`).
- **Overlap-tile stitching for high-res scans:** `512 × 512` tiles with `128 px` (`25%`) overlap, reflection-padded outer borders, blended with **2D Hann (raised-cosine) weights**.

---

## 3. Model Architecture: `InkSep-UNet`

### Why Discriminative Gated U-Net Beats a Patch VAE
A **Patch VAE** compresses high-frequency pixel positions through a bottleneck without full-resolution skip connections, causing `0.5–1.5 px` stroke jitter, merged tight loops, and hallucinated completions. Our task is **discriminative source separation** ($I \mapsto \alpha_{\text{ink}}$), where deep macro context should *gate* crisp full-resolution skip connections rather than reconstruct strokes from a latent bottleneck.

### Recommended Architecture (`~9.4M` params, `~19 MB` fp16)
- **6-Channel Input Tensor:** RGB (`3 ch`) concatenated with **local log-transmittance contrast** $\Delta I_\sigma = \log(G_\sigma(I) + \epsilon) - \log(I + \epsilon)$ (`3 ch`, $\sigma = 12\text{ px}$) for built-in illumination and Beer–Lambert shadow invariance.
- **Encoder:**
  - Stage 0 (`1/1`, `C=32`): `2 × ResConv(3×3, GroupNorm(8))` — preserves exact sub-2px stroke phase.
  - Stages 1–3 (`1/2, 1/4, 1/8`, `C=64, 128, 256`): `ConvNeXt` blocks (`7×7` depthwise conv + `LayerNorm2d` + MLP×4, alternating dilation `1, 2` at `1/8`). **No `BatchNorm`**.
  - Stage 4 Bottleneck (`1/16`, `C=384`): `2 × ConvNeXtBlock` + `2 × TransformerBlock` (`6 heads`, **2D-RoPE** + `scaled_dot_product_attention`) — resolution-agnostic global patch/page context (`>350 px` ERF).
- **Decoder:**
  - Bilinear `2×` upsampling + `3×3` depthwise-separable conv (avoids `ConvTranspose2d` checkerboard artifacts).
  - **Oktay-style Spatial Attention Gates (`AG-0..3`) on every skip connection:** prevents sharp floral edges or ruled lines from leaking through `1/1` skips unless corroborated by deep script-cadence context.
- **Dual `1/1` Output Heads:**
  1. `α_ink ∈ [0, 1]`: continuous ink absorptance / matte.
  2. `S_skel ∈ [0, 1]`: Gaussian-softened centerline ridge ($\sigma = 0.85\text{ px}$).
- **Compute Budget (Apple Silicon MPS / single consumer GPU):**
  - `768×1024` single pass: `~18–30 ms` (`< 350 MB` RAM).
  - `2000×3000` canonical (`1152×1728`): `~45–75 ms`.
  - Training `50k` steps (`bs=16`, `384×384`, `bf16`): `~2.2–3 hrs` locally on Apple M5 (`~5.5 GB` RAM).

---

## 4. Target Representation & Topology-Preserving Loss

Downstream hysteresis input to `hebrew_bezier/generate.py`: `(alpha_pred > 0.30) | (skel_pred > 0.45)`.

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{ink}} + 1.0\,\mathcal{L}_{\text{SoftDice}} + 1.0\,\mathcal{L}_{\text{FocalMSE}}(S) + 0.5\,\mathcal{L}_{\text{soft-clDice}} + 2.0\,\mathcal{L}_{\text{hard-neg}}$$

1. **Stroke-width-weighted BCE + Charbonnier ($\mathcal{L}_{\text{ink}}$):** weights foreground inversely by local stroke radius (`1 + 3 / max(1, r)`) so `1.5 px` ballpoint strokes carry equal weight to thick gel pens.
2. **Continuous Soft-Dice:** handles extreme `4–9%` ink pixel sparsity.
3. **Soft-clDice (enabled after warmup):** differentiable soft-skeleton precision & sensitivity directly penalize both 1 px ruled-line breaks and `≥ 2 px` residual ruled-line stubs.
4. **Centerline Focal-MSE:** sharpens medial-axis ridges through tight cursive loops and crossings.
5. **Hard-Negative Distractor Penalty ($\mathcal{L}_{\text{hard-neg}}$):** upweights false positives on the exact known distractor mask $M_{\text{distractor}} \cap (\alpha = 0)$ (ruled lines, bleed-through, floral borders).

---

## 5. Synthetic Data Generation Harness (Anti-Shortcut Design)

### Foreground Ink (`α > 0`)
- **Multi-script fonts (`55%`):** Hebrew from `hebrew-fonts.zip` (3× weight on `oh*` handwriting fonts) + Latin cursive, Arabic, CJK, Cyrillic, Devanagari, Georgian.
- **Real online trajectories (`20%`):** CASIA `1241.pot` / `1241-P*.wptt` strokes (and future canonical Hebrew stroke templates).
- **Asemic pseudo-script (`15%`):** procedural oscillatory cubic splines obeying human cursive cadence without dictionary alphabets.
- **Messy page habits (`10%`):** crossed-out words, underlines, bullets/dashes, interlinear insertions like `(???)`, tilted margin notes, and corner page numbers (all positive ink).
- **Pen physics:** ballpoint (thin `1.3–3 px`, pressure tapers, micro-skips), gel (corner ink pooling), fountain (elliptical directional nib), graphite (paper-tooth grain); ink colors sampled independently of rule colors.

### Backgrounds & Hard Negatives (`α = 0`, tracked in `M_distractor`)
- **Curved & same-color rulings:** horizontal ruled, grid, dot, and margin lines; `35%` match ink hue/darkness; rotated `±25°` (and `90°`) + 3D cylindrical curl; `25%` of Hebrew lines hang directly *on* the upper ruled line.
- **Reverse-side bleed-through (`60%`):** mirrored independent page, Gaussian-diffused (`σ ∈ [1.2, 3.5] px`), density `0.08–0.38`, blended beneath front rulings and ink.
- **Non-script thin-curve distractors:** procedural floral/botanical notebook covers, geometric borders, wood/woven desk grain, coffee rings, creases, hair/lint, spiral rings.
- **Page boundaries & occluders:** stacked page drop shadows, fingers/thumbs at edges; `12.5%` of training patches are pure negatives (`α ≡ 0`).

### Physical Compositing & Camera Degradation
1. **Linear-RGB Beer–Lambert compositing:** $R_{\text{page}} = R_{\text{paper}} \odot \exp(-\alpha_{\text{rule}}\mathbf{k}_{\text{rule}} - \alpha_{\text{ink}} d \mathbf{k}_{\text{ink}})$ so ink-on-rule crossings darken additively in log space.
2. **3D cylindrical page curl + perspective homography:** applied identically to $R_{\text{page}}$, $\alpha_{\text{ink}}$, $S$, and $M_{\text{distractor}}$ for exact pixel alignment.
3. **Illumination & shadows:** warm/cool Planckian white balance (`2700K–6500K`), soft cast shadows, cylindrical gutter shading.
4. **Camera optics (input $I$ ONLY — never targets):** defocus/motion blur, chromatic aberration, Poisson-Gaussian sensor noise, sRGB gamma, and JPEG compression (`q = 45–95`).

---

## 6. Validation & Phased MVP Roadmap

### Unlabeled Real-Page Metrics (on `0_p1.jpg` & smartphone notebook photos)
- **Empty-margin / floral / desk FPR:** `< 0.02%` false-positive ink pixels.
- **Ruled-line crossing continuity:** minimal dip in $\hat{\alpha}$ and skeleton continuity where strokes cross rulings.
- **Downstream `generate.py` graph health:** reduced degree-1 stub ratio and orphan specks.
- **Rotation-equivariance clDice:** consistency across `+7°`, `-12°`, `90°` rotations (where 1D horizontal filters fail completely).
- **Zero-shot public benchmarks:** pFM and clDice on DIBCO / H-DIBCO / PHIBD.

### Staged Implementation
1. **Phase 1 — Synthetic Harness + Interactive Feedback Viewer (`ink_sep/synth.py`, `ink_sep/viewer.py`):** Build domain-controllable synthesis, inspect raster vs. GT overlay side-by-side against `0_p1.jpg`, and capture bounding-box + text feedback on weak points.
2. **Phase 2 — Train `InkSep-UNet` Prototype Locally:** `25k` steps on Apple Silicon MPS (`384×384`, `bs=16`, `bf16`, `soft-clDice` after step `4k`).
3. **Phase 3 — Plug into `hebrew_bezier/generate.py` & Stress-Test:** Compare `InkSep-UNet` vs. hand-crafted baseline on `0_p1.jpg` (native + rotated/tilted) before scaling up textures/fonts.
