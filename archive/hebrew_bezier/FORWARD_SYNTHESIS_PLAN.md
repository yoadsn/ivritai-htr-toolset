# Plan: Forward Synthesis from Canonical Hebrew Stroke Templates

## Motivation

Inverting a static raster image (skeletonization → graph → Bézier curves) cannot recover information that was erased during rasterization:

- **Retraced cusps** (pen moving out to a tip and doubling back along the same path collapse to a single line in the skeleton).
- **Ambiguous self-crossings / tight loops** (especially in fast cursive Hebrew).
- **True pen-up / pen-down boundaries, stroke direction, and stroke order.**

**Forward synthesis** reverses the problem: generate realistic online Hebrew trajectories first, then render the offline raster images directly from them. This produces arbitrarily large, exact `(offline image, online trajectory)` training pairs—analogous to CASIA-OLHWDB, without needing a massive human-recorded Hebrew dataset first.

Because Hebrew has only **27 letterforms** (22 letters + 5 final forms) in two styles (cursive + block), authoring canonical stroke templates is practical.

---

## Stage 1 — Canonical Vector Stroke Templates

- Author **27 cursive + 27 block templates** (54 base glyphs), normalized to `[0, 1] × [0, 1]`.
- Add **2–4 common allographs** where writers genuinely differ (e.g., cursive א as 2 strokes vs 1 looped stroke; ש as 2 strokes vs 1 continuous stroke; ת with/without a loop).
- Data model per template:
  - Ordered list of **strokes**.
  - Each stroke is a connected **cubic Bézier spline** (or densely sampled polyline) with explicit pen-down / pen-up boundaries, stroke direction, and true retraced cusps.
- **Authoring workflow:** Build a lightweight local browser canvas recorder/editor (Python + Alpine.js) to sketch or trace each letter once with a mouse/trackpad/tablet, clean/fit splines, normalize, and inspect stroke order and direction.

---

## Stage 2 — Writer-Style Geometric Augmentation

Apply smooth random deformations directly to the template trajectory *before* rasterization so exact stroke and point correspondences are preserved:

1. **Global affine transforms:** slant/shear (italic tilt), aspect-ratio stretch, rotation, and scale.
2. **Control-point jitter & elastic warp:** perturb Bézier anchors/handles or apply a low-frequency 2D displacement field (e.g., thin-plate spline or smooth Gaussian grid) so straight strokes bow naturally, loops open/close, and cusps widen into tight loops or collapse into retraces.
3. **Per-stroke variation:** small per-stroke translation/scale offsets (e.g., the inner arm of ש shifting or touching the outer bowl; the detached leg of ה varying in height/gap) plus speed-dependent corner rounding.
4. **Stroke-order / direction sampling:** optionally sample valid allographs or alternative natural stroke orders (or keep canonical order if training a deterministic recovery model).

---

## Stage 3 — Offline Rendering (Inking & Real-World Degradation)

Render each deformed trajectory into a realistic offline image paired with the exact trajectory:

1. **Variable-width nib/brush rendering:**
   - Ballpoint (thin uniform round nib),
   - Felt-tip / gel pen (thicker round nib),
   - Fountain / calligraphy nib (angled elliptical nib whose width varies with tangent angle),
   - Pressure tapering at stroke starts/ends and slight ink pooling at slow corners/stops.
2. **Imaging & paper degradation:**
   - Anti-aliasing / slight defocus blur,
   - Paper grain, uneven lighting / shadows, notebook ruled lines,
   - Contrast/exposure shifts, faint ink dropouts, JPEG compression artifacts, and mild perspective/page curvature.

---

## Stage 4 — Words, Lines, and Full Pages

Once isolated-letter synthesis works:

- Concatenate letters **right-to-left (RTL)** using a Hebrew word/sentence corpus.
- Add realistic line/page dynamics: random inter-letter spacing, baseline drift/wave, per-letter size jitter, overlapping ascenders/descenders across lines (e.g., ל, ך, ן, ף, ץ), and accidental touching between adjacent letters.
- Preserve global RTL stroke ordering across the full word/line/page to generate paired line- and page-level `(offline image, online trajectory)` datasets.

---

## Stage 5 — Bridging the Domain Gap

1. **Main training / pretraining:** Train trajectory recovery on tens of thousands of forward-synthesized deformed Hebrew characters, words, and lines.
2. **Zero-shot visual / geometric validation:** Evaluate shape fidelity (e.g., AIoU) on unseen handwriting styles using the 508 fonts in `hebrew-fonts.zip` (especially the ~100 `oh*` Israeli handwriting fonts) and real scanned/photographed Hebrew pages.
3. **Small real-writer validation & fine-tuning:** Collect a small real online benchmark (~5–10 writers recording the 27 letters + a few sentences in a browser recorder, ~2 min/writer) to compute true trajectory metrics (DTW / LDTW) and optionally fine-tune.
