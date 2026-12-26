# AlignHeb — aligning Hebrew handwriting to an approximate transcript

**Goal:** given a handwritten page and a roughly 70–90% accurate transcription, assign a contiguous span of transcript words to each ORLI cutout in reading order. Preserve enough geometry to locate words on the original page. Character localization is a useful secondary goal.

**Status:** research design. The settings below are starting hypotheses, not benchmark results. The first Workbench experiments inspect the two inputs before training a model.

## What would make this work?

We may be able to align without recognizing every letter. If the page and transcript have the same reading order, a few distinctive visual fragments can constrain the positions of less distinctive words between them. The key test is whether a similarity matrix between **real handwriting and rendered text** shows enough of the correct path to beat a length-only baseline.

There are two different uncertainties: *which span belongs here?* and *does the supplied text actually say what is written?* A confident answer to the first does not guarantee the second. In particular, do not silently turn a confident span with a misspelled or omitted word into a clean HTR label.

For each cutout, aim to return its ID, half-open word span `[start, end)` in logical transcript order, source text offsets, alignment confidence, unmatched regions on both sides and optional alternatives. Allow an empty assignment. Keep the original transcript alongside any normalized version.

## 1. Real page → ink strip

1. Run ORLI in reading order. Keep the original-resolution image, rotation, baselines, polygons, height estimates and available ink probabilities. Start with `orli_ft/pipeline.py` (`crop_line_cutout`, `clean_white`) for masking conventions and `orli_ft/donated_align.py` for cached predictions and ink masks. Avoid using annotated or resized display crops as model inputs.
2. Compare straight rotation against unrolling curved baselines. For a baseline `B(s)` parameterized by arc length and unit normal `N(s)`, sample the page at `B(s) + d N(s)` for signed vertical offset `d`. Smooth unstable normals and fall back to straight rectification for degenerate curves. Keep the sampling map and page rotation to project back to the source.
3. Mask outside the polygon to local paper tone, optionally feathering the edge. Compare normalized grayscale, a soft ink mask and both channels together. Watch for thin strokes lost to thresholding, sharp bleed-through, ruling and neighboring lines. Label estimated ink separately from a model mask.
4. Compare the original **25 px full-crop height** idea to **32 px total with an 18–22 px writing body** and fixed baseline. Estimate body height from ORLI and robust ink statistics. Scale both axes equally. A single long descender, like the one at the left of the example cutout, should not shrink the rest of the line. Inspect clipping and retain extra vertical context as needed.
5. Flatten in reading order with a configurable white gap. Record every cutout and gap interval. For Hebrew the first cutout starts at the right; traverse features right to left without mirroring glyphs. For training, encode each cutout independently and concatenate features so a convolution never sees fake neighbors across a seam. Mark seams explicitly rather than letting arbitrary padding influence the alignment.

**Workbench review:** inspect the page overlay, individual normalized cutouts and the complete strip. Check order, baseline stability, surviving ascenders/descenders and ink quality. A clean export should be free of inspection overlays.

## 2. Transcript → paired synthetic strips

Render the same logical text in two independently chosen handwriting styles. At inference start with one reference rendering; later compare multiple fonts. At training time use paired renderings as inexpensive dense supervision. Preserve the seed, text, font IDs, rendering parameters, transformations, glyph-cluster advances, word ranges and links to the original text.

Use proper Hebrew shaping and bidirectional layout. Numbers and Latin runs can have a different internal direction; keep the renderer's visual-to-logical mapping rather than reversing Unicode strings. Treat combining marks as part of their cluster. Make normalization of punctuation, niqqud and whitespace explicit and reversible through offset maps.

Vary one family at a time before combining them:

- **Geometry:** width and spacing, slant, local stretch, baseline jitter, small rotations and smooth deformations. Transform labels with the ink.
- **Ink:** thickness, pressure/fading, broken or merged strokes, blur and noise.
- **Extraction artifacts:** clipping, neighboring ink, ruling, stray marks and irregular margins.
- **Transcript errors:** substitutions, insertions, deletions and missing passages. Keep a clean reference and an edit map. Corruption is for testing the aligner; an unmatched region must not become a positive training pair.

**Workbench review:** compare both strips at the same scale. Change fonts or augmentation settings while holding the seed fixed. Highlight a word in both views to inspect correspondence. Check that overlays follow deformation, punctuation and mixed-direction text. Reserve whole fonts for evaluation: thousands of distortions of one font are still one way of forming letters.

## 3. Learn a spatial similarity measure

Use a shared fully convolutional encoder, initially a small ConvNeXt V2 variant with asymmetric downsampling. For a `1 × 32 × 1600` input, target `400 × 128` L2-normalized features. A horizontal stride of 4 px determines localization resolution; a receptive field of roughly 25–50 px determines context. This realizes overlapping frames without cropping and repeatedly encoding windows. Avoid a standard classification backbone's large horizontal stride.

If local strokes are ambiguous, compare heads covering approximately 0.5–1, 2–3 and 4–8 characters. Coarse features can propose anchors; finer features refine boundaries. Measure effective context against actual rendered widths.

### Training hypotheses

**Start with cross-font contrastive learning.** A good descriptor should prefer the same letter sequence in another style over different text in the same style. Pair by cluster index plus fractional progress through the cluster advance, not by fraction of the total strip width. Within-letter correspondence is approximate: use soft positive neighborhoods. Downweight blank frames, avoid false negatives from repeated text and include hard negatives such as similar letters and near-identical words. Compare matched and mismatched similarity distributions on unseen writers.

**Test JEPA on real unlabeled cutouts.** Masked prediction can teach real stroke statistics but also rewards encoding writer style, which can hurt matching. Compare synthetic-only, real SSL warm-start and joint training. A cross-view JEPA variant predicts a teacher's features for the corresponding region in a different font. Check whether any improvement transfers to real cutout boundaries, not just pretraining loss.

**Adapt cautiously.** Use high-confidence real matches as weak supervision, withholding uncertain characters and skipped regions. Keep evaluation writers out of this loop. Check whether gains persist across writers rather than reinforcing the initial aligner's mistakes.

## 4. Alignment and partitioning

For unit vectors use `C(i,j) = 1 − xᵢ·yⱼ`. Squared Euclidean distance is twice this cost; rescale gap penalties if switching. Plot the matrix with the selected path, known boundaries and skips. A low total cost alone is not evidence of a correct alignment.

Start with ordinary DTW as a diagnostic. Then use a monotonic dynamic program with separate transitions:

- **Match or bounded stretch:** consume both sequences at locally varying rates, charging visual costs. Limit repeated stretches.
- **Skip image:** handwriting absent from the transcript, a crossed-out passage or an extra cutout.
- **Skip text:** words absent from the image or a missed detection.
- **Cutout transition:** prefer a word boundary, permit exceptions for split words and ignore artificial padding.

Use separate affine penalties `open + k × extend` for contiguous skips in each direction. Tune them against true edits and ordinary width variation. Treat real whitespace as evidence, but prevent large blank regions from dominating. Check for all-skip solutions. Monotonic alignment cannot fix reordered lines: flag order problems upstream.

Project cutout seams through the global path to candidate word breaks. If necessary, refine with a second dynamic program: for cutout `l` and word interval `[i,j)`, score local visual alignment plus a width prior as `S(l,i,j)`. Minimize `D(l,j) = min_i [D(l−1,i) + S(l,i,j)]` with explicit extra-cutout and skipped-text transitions. Restrict candidates using the coarse path while allowing recovery after long gaps. This directly optimizes the desired partition rather than independently rounding each seam.

## 5. Experiments and decisions

1. **Synthetic control first.** Generate Hebrew handwriting with known line breaks. Hide those breaks from the solver and compare equal word counts, character lengths and rendered word widths against observed ink widths. Use the same pages across conditions. Same-font results are a diagnostic; the main comparison uses a different writer for the reference. Report substitutions separately from omissions and insertions.
2. **Measure the value of visual evidence.** Compare ink projections and HOG with DTW against the width controls on identical pages. Only then invest in annotating a real validation set (initially 20–30 diverse pages, split by writer). Record ambiguous splits, wrong order, missing content and transcript errors. Report character and word errors separately; “70% accurate” alone says little about whether entire passages are missing.
3. **Test transfer.** Train the small paired encoder. Compare same-font, held-out-font and real-page cost matrices. If synthetic paths look good but real ones fail, investigate normalization and style diversity before increasing model size.
4. **Stress the aligner.** Test 0%, 10%, 20% and 30% corruption by edit type, including contiguous omissions. Compare vanilla DTW, explicit gaps and boundary refinement. Measure how many subsequent words or lines are displaced by one error.
5. **Compare alternatives.** Add real JEPA and pseudo-label adaptation separately. Benchmark a synthetic CTC recognizer with edit-tolerant forced alignment, a text encoder in the shared space and a multi-font consensus indexed by textual coordinates. A shared backbone with contrastive and CTC heads is another controlled comparison.

**Primary metrics:** exact cutout span accuracy, exact boundary accuracy, absolute displacement in words, word-to-cutout assignment accuracy and precision versus retained coverage. Report skipped content and recovery distance. Use known synthetic geometry for character localization error; do not infer real localization quality from synthetic scores alone.

**Confidence:** combine competing boundary scores, visual cost, skip fraction, stretch and stability across fonts or perturbations. Forward–backward on a probabilistic lattice can estimate boundary uncertainty; calibrate on manually checked pages before interpreting scores as probabilities. Prefer abstaining on doubtful labels to contaminating the HTR corpus.

**Control review protocol.** Use exact cutout spans as the primary measure: a one-word shift can spoil two training examples even when word assignment looks excellent. Score internal boundaries without the two guaranteed endpoints. Compare paired differences by page, not by treating neighboring boundaries as independent. Inspect a rendered page, check that fonts really differ, verify predictions against exhaustive enumeration on tiny cases, and recompute scores from raw spans. A synthetic score measures sensitivity to the generator's assumptions, not readiness for real labels.

Revisit this design after the first real cost matrices and the length-only benchmark. Record the data split, configuration, failure examples and measured change behind each decision.

The [Sinai validation](samples/sinai/README.md) is the first real-page check. It uses supplied PAGE ground truth and compares ORLI against PAGE line geometry with a shared ink mask.

## Paired encoder: first transfer test

**Question:** At the same position, does a local feature prefer the same text in another hand over different text in the same hand? On 1,280 synthetic triplets across 20 held-out writers, the matching text won **1,153 times (90.1%)**. Mean cosine was 0.634 for the other writer and 0.239 for the same writer with the center letter replaced. Each view was independently augmented. This probe uses a known glyph center to pick the nearest frame; page alignment gets no such locations. This shows a preference, not complete style invariance.

### Training

`encoder.py` shuffles the sorted eligible OH writer directories with seed 731, reserving 20 of 112 before training. A pair consists of the same eight randomly sampled unmarked Hebrew letters in two different training hands, with a shared random word break. Random sequences include unusual final-letter positions; the goal is local visual matching without lexical memorization. Both views independently vary glyph position, spacing, scale, shear, blur, contrast and gamma. Centers come from the actual laid-out glyph ink boxes. Pixel order stays intact; inference reverses the output sequence for RTL.

The shared 178,595-parameter CNN uses six 3×3 layers with asymmetric strides, then collapses height. A 32px-high strip yields a 64-D descriptor every 4px with a 39px horizontal receptive field. Training pools frames softly around each corresponding glyph center (σ = 2.4px). Symmetric contrastive loss masks other instances of the same letter; a parallel 27-class letter loss encourages content discrimination. The letter head is discarded at inference. One MPS run used 2,500 AdamW updates × 32 pairs, 80,000 pairs in 38 seconds. No real images or PAGE labels were used to train or select weights.

Inference uses the existing tight 24px ink normalization with 4px vertical padding per side. Encode each cutout separately and the flat reference once. Compare unit descriptors by mean squared distance (proportional to cosine distance), then use the existing DTW and seam projection. The feature stride and cost scale differ from ink projection, so page gains measure the full descriptor substitution.

### Results

Exact spans require both ends correct. The last two columns measure the **raw matrix**: fraction of rows whose lowest-cost column is in the correct reference line, before DTW. Repeated letters and spaces make this difficult; chance varies with line length and page size. Compare methods within rows.

| Condition | Ink exact | Paired exact | Ink nearest | Paired nearest |
|---|---:|---:|---:|---:|
| Same held-out font, clean | 176/179 | 179/179 | 16.7% | 56.2% |
| Different held-out fonts, clean | 169/179 | 179/179 | 12.4% | 33.2% |
| Same held-out font, 20% substitutions | 164/179 | 177/179 | 16.1% | 46.7% |
| Different held-out fonts, 20% substitutions | 138/179 | 173/179 | 13.2% | 28.1% |
| Sinai ORLI, supplied text, AdiLeon | 40/63 | 55/63 | 4.6% | 13.8% |

Synthetic conditions reuse the same 20 long pages (seed 42, 2.5×), one source per held-out writer, rotating reference writers by one for cross-font tests. These are separate from the original random-font 100-page batch. The real test uses three pages, 55/60 correct internal boundaries and 378/387 words correct. AdiLeon was in training; rerunning the **same three pages** with each held-out reference gave 54–58 exact lines (median 55) versus 25–44 (median 33.5) for projection. This measures reference sensitivity, not additional independent manuscripts.

All eight AdiLeon errors were near page ends or starts: 0001 lines 1–3 (the visible date is absent from the Hebrew reference), 0002 lines 17–19 (one-word last line), 0062 lines 21–22. Next test unmatched prefix/suffix ink and short-line normalization before increasing capacity. Real approximate transcripts and additional hands remain untested.

### Reproduce

```bash
.venv/bin/python -m alignheb.encoder
.venv/bin/python -m alignheb.transfer --probe
.venv/bin/python -m alignheb.transfer
.venv/bin/python -m alignheb.transfer --sweep
```

The local, git-ignored `alignheb/paired.pt` stores weights and writer paths. Restart Workbench after retraining (weights are cached). Without it the viewer offers the original methods. See [page counts](transfer.json) and [reference sensitivity](reference-sweep.json). In **AlignHeb Experiments** select a font pairing or Sinai, then **Paired encoder DTW** to inspect the matrix and path.

## Matching experiment: when ink and transcript disagree

**Freeze the encoder.** Compute the paired descriptor cost matrix once. Compare the original bounded-slope DTW against two global paths with affine gaps. Neither receives annotated spans, edit locations or PAGE correspondences. `matching.py` maintains match, source-only and reference-only states, charging an opening penalty once per skipped run and an extension per frame. Runs are allowed at the ends as well as internally. The gap paths use all diagonals, whereas baseline DTW uses a 30% band. Four rolling anti-diagonals hold scores; traceback still uses quadratic memory.

- **Paired encoder · gaps** (`paired_gap`) scores a stretch using the end cost × 1.5, the other consumed frame × 0.5 and 0.08 × the matrix median.
- **Paired DTW + gaps** (`paired_hybrid`) instead charges the original DTW end cost + 0.02 for a stretch. Both gap methods use the same projection: average reference positions at repeated source coordinates, interpolate at source seams and jointly select strictly increasing word edges. The path uses frame boundaries rather than the original DTW's frame centers.
- **Penalty check.** Opening a gap costs 1.25 × median. Initially, extending cost 0.35 × median: skipping both sides could beat a typical match. One held-out reference collapsed to 4/63 on Sinai despite 54/63 with DTW. Raising extension to 0.55 makes the two-sided cost exceed the median. The [initial run](matching-results.json) and [initial reference sweep](matching-sweep.json) document the discarded setting. The three Sinai pages informed development, so results are exploratory.

**Scoring.** `stress.py` tracks original indices separately from the edited transcript. For insertions and deletions, exact means that every surviving original assigned to a line belongs there and none are missing. Displacement uses surviving-word counts. Inserted tokens have no true owner and are ignored; this does not test detecting or rejecting hallucinated words. Every output still partitions the entire transcript into contiguous nonempty spans. Edits always retain at least one word per line. Missing edges target the first two and last two original positions. Internal insertions and deletions each target 15% of the original word count; mixed applies both. Substitutions retain their original indices.

| Exact lines, same held-out source pages 1–20, long | DTW | Gaps | DTW + gaps |
|---|---:|---:|---:|
| Clean | 179 | 179 | 179 |
| 20% substitutions | 173 | 169 | 171 |
| Missing page edges | 159 | 179 | 179 |
| Extra words | 177 | 179 | 179 |
| Missing words | 149 | 179 | 177 |
| Mixed | 127 | 162 | 159 |
| Sinai ORLI, AdiLeon, out of 63 | 55 | 63 | 63 |
| Sinai, source spaces capped, out of 63 | 58 | 63 | 61 |

**Choose the weighted gap matcher for inspection.** On fresh short pages 21–40, exact lines out of 338 for DTW / gaps / DTW + gaps were: clean 338/338/338, substitutions 322/330/328, missing edges 318/336/336, insertions 321/338/338, deletions 253/335/318 and mixed 217/317/298. On the same three Sinai pages rendered with 20 held-out references, the weighted gap matcher ranged from 58 to 63 (14 perfect runs), hybrid 56–63 (15 perfect), and DTW 54–58 (none perfect). The weighted variant was stronger on mixed errors and in the worst reference run. It lost four long-line spans on substitutions alone versus DTW. Validate on new manuscripts before drawing conclusions about other hands.

The one-word last line on 0002 had 268px of apparent ink width due to isolated marks, while its height was ordinary (26px). Capping blank runs longer than 18px after 24px normalization removed 87px there, and 93px from 0062 line 22. Capping helped plain DTW but added nothing to the better gap result. Keep original spacing. This ablation changes source features for all paired methods together.

Run `.venv/bin/python -m alignheb.benchmark_matching` for [long and Sinai results](matching-guarded.json), add `--short` for [fresh pages 21–40](matching-short.json), or `--sweep` for [the 20 reference fonts](matching-fonts.json). In the Workbench choose **Two held-out fonts** and **Extra + missing**, or **Sinai**, then select a gap method. The dashed white baseline and colored skips distinguish a local stretch from a run aligned to nothing. Skips can also represent ordinary whitespace.

### Whole-cutout abstention (after the benchmark above)

On `0102_let7`, PAGE contains `31/5/70` but Hebrew filtering yields no reference words. The gap path already skipped 12 of 13 source frames; strict word projection still forced the date to consume the first word of the greeting. Both gap variants now permit a repeated word boundary `[k,k)` if ≥80% of a cutout's source extent is traversed by source-only steps. This is an eligibility threshold, not a forced skip. The ordered projection still minimizes boundary displacement. Labels are used only for scoring. Unmatched ORLI polygons are not evidence of empty text. An inline note sharing a baseline is a separate detection problem: synthesize interlinear additions with separate polygons, baselines and explicit reading order for the next ORLI experiment.

## Local stroke JEPA: historical continuation baseline

**Question:** what can neighboring strokes tell us about a hidden fragment, without knowing the language? Start from random weights, human PAGE polygons and real page images only. No ORLI geometry, transcripts, text labels, writer IDs, synthetic fonts or alignment checkpoint. The only conditioning variable Z is hole width. Text and reference-style conditioning are separate future experiments.

`jepa_data.py` masks each human polygon, estimates paper locally, and normalizes the crop into a 32px field without removing spaces. Some ruling and background texture survive. Of 3,250 lines across 139 pages, 3,147 are at least 96px wide. Train on 2,151 lines from 102 pages. Hold out pages 81–96 (349 later camera-image lines) and 98–103, 119–121, 128–139 (647 lines from other page series). The split is by page, not verified by writer. These pages are held out from JEPA training, not necessarily unseen in earlier project work.

`jepa.py` uniformly samples full-height holes 8/16/24/32px wide, including blank space and ink-space transitions. This is a proxy for roughly half to two letters, not character segmentation. Each flank supplies 32px. Split the raster **before** encoding; a 50,800-parameter CNN sees independent 32×8 tiles with no batch statistics. The MLP predicts one to four 48-D teacher vectors from eight visible vectors and a width code. The teacher sees only the hidden tiles. EMA 0.99, cosine loss and variance/covariance regularization, AdamW, 2,000 steps × 128 windows, seed 731. MPS took 15.6s excluding preprocessing. Teacher covariance effective rank was 34.3/48. A separate predictor trained on a frozen random encoder controls for architecture.

### Four-way retrieval

For each sufficiently long held-out line, sample four positions with no target present in another query's visible context. Rank the actual four candidate crops using cosine of concatenated, unit-normalized then train-mean-centered features. Chance is 25%; ties receive fractional credit. Each line contributes four correlated queries; longer gaps exclude some short lines. Pixel controls compare linear interpolation or only the two columns adjoining each seam. Ink-space is a visual proxy (≥4 quiet columns plus strong ink), not a labeled word boundary.

| Gap | Later pages: JEPA / seam only | Other series: JEPA / seam only | Other series: ink-space JEPA |
|---|---:|---:|---:|
| 8px | 81.0 / 68.9% | 86.5 / 73.0% | 89.4% |
| 16px | 70.3 / 65.3% | 79.3 / 73.0% | 82.9% |
| 24px | 63.8 / 66.0% | 77.1 / 72.6% | 79.8% |
| 32px | 59.2 / 67.8% | 77.4 / 71.5% | 79.2% |

Shuffling context within a line gave 23.8–26.1%; frozen random features gave 27.3–33.0%. Strongest evidence is for **local stroke continuation**. When scoring only the middle tiles of 24/32px holes, excluding 8px on each side, JEPA reached 31–32% on later pages and 47–50% on other series, below interpolation in every case. This does not establish whole-letter modeling, writer invariance or synthesis. Before scaling, test a guarded center objective, overlapping multiscale patches with strict context isolation, and harder negatives matched by seam geometry. Reserve wild pages for independent transfer.

## Contextual stroke JEPA: revised experiment plan

**Input review before training.** The first cache reduced the median estimated ink body to about 14 pixels. Enlarging the gallery cannot restore lost detail. Across all 3,250 human PAGE polygons the median bounding-box height is 146 source pixels (10th–90th percentiles: 74–202); 194 are under 64 pixels even including margins. Compare the original, polygon, normalized grayscale ink and actual tensor at native scale. Check thin endings, closed counters, faint strokes, ruling, shading and polygon edges. Aim for 64–96 pixels of writing where the source allows; record actual sizes rather than enlarging small originals. Retain spaces. Keep the first cache and checkpoints separate.

Run `.venv/bin/python -m alignheb.jepa_v2_review` and open `.jepa/v2/index.html` under `alignheb/`. `jepa_v2_data.py` estimates paper using only pixels inside the polygon, scales darkness by its 99.5th percentile and measures the central 84% of ink mass vertically. That measure includes ruling and is not a character height label. Fit the complete polygon to 192 pixels high and the estimated body to at most 80 pixels with one optional downsample. `training_window` slices a 1×192×384 float32 tensor (paper 0, ink 1). The PNG reverses the polarity for display and quantizes to 8 bits. Review visible ruling separately; avoid crediting predictable ruling or artificial padding as stroke prediction.

**Prediction.** Start with non-overlapping 2D patches. A small transformer contextualizes the complete window for the teacher; gather its outputs at hidden positions *after* attention, as in [I-JEPA, Table 11](https://arxiv.org/abs/2301.08243). The student receives only visible patch pixels and their positions. A predictor uses those features and target positions; average prediction error over hidden patches only, then over windows. Test by changing hidden pixels in a fixed tensor: student predictions must stay fixed, teacher targets should respond. Changing visible surroundings while keeping hidden pixels fixed must also change teacher targets.

Sample contiguous short gaps and partial-height stroke masks, including ink/space transitions. Scale widths by the measured local writing size as a proxy for half to two characters; audit examples rather than assuming the proxy is calibrated. Report blank, boundary and ink-rich cases separately.

**Controlled comparisons.** Hold initialization, sample order, masks, architecture and update budget fixed. Start with a contextual EMA baseline. Compare adding spherical uniformity to online representations, then changing the target update from EMA to current weights with stopped target gradients. [SPHERE-JEPA](https://arxiv.org/abs/2605.26900) uses multi-view alignment; using SUSReg with masked patch prediction is an adaptation. Monitor both pooled and per-position feature diversity across independent windows: positional codes alone can inflate rank.

**Evidence required before scaling.** Use the original page splits, with a frozen random encoder and simple pixel/geometry controls. For guarded interior retrieval, encode candidate interiors independently at identical positions without the query flanks, match distractors by seam geometry and check shuffled context. Measure stability under mild capture changes against mismatched fragments, frozen-feature prediction of local orientation/endpoints, and cross-page neighbors. Require improvements over controls on both held-out cohorts beyond immediate seam matching. Report uncertainty by resampling pages. Defer downstream alignment, wild-page transfer and conditioning on text or style until the canary warrants them.

### First contextual canary: no evidence to scale

#### Reading the training gallery

Build with `.venv/bin/python -m alignheb.jepa_v2_gallery` after caching and training. Open `/alignheb/jepa/v2` in Workbench. The sample and mask streams are reproducible; a step number identifies the **input**, not a snapshot of network weights. The checkpoints saved the final online network only. For `sphere` the full-view encoder is the same network used for targets, evaluated here after the last update. For `ema` and `sphere_ema` the full-view display substitutes the final online encoder for the unavailable moving average. No displayed similarity is a historical loss. Neighbors illustrate which vectors are close in this sample bank; they are neither reconstructed pixels nor evidence of letter identity.

#### One update, tensor by tensor

1. **Input.** Sample eight training lines independently with replacement, then one uniform horizontal offset per line. The training split has 102 pages. A short line starts at zero with white padding on the right. No transcription, font, letter boxes, writer ID, second crop or augmentation enters the model. Both branches share the grayscale window and coordinate system. The only difference in their image evidence is the mask.
2. **Mask.** Draw one width for the batch: uniform 0.5–2 times its median estimated ink height, rounded to 16px columns and limited by the shortest line. Flip a coin for full height; otherwise draw 2–11 rows uniformly. Place the rectangle independently per window, without seeking ink. Write K for its patch count. All batch members have the same K. The first window of step 1 hides rows 8–10 and columns 19–23 (zero-based), or 15 patches; none contains a pixel above 0.2. At step 500 the first window hides rows 3–8 and columns 4–10, with 22 of 42 patches above that threshold. This is a diagnostic threshold only.
3. **Patch projection.** A 16×16 convolution with stride 16 and bias is a shared linear map from 256 grayscale values to 272 features. Flatten 12 rows × 24 columns in row-major order. Add one learned 272-vector per absolute grid location. There is no class token, pooling, relative position bias or padding attention mask. The student computes the projection in one convolution then discards hidden outputs *before* attention; disjoint kernels prevent any hidden pixel contributing to visible tokens.
4. **Context.** Both encoders use two pre-LayerNorm transformer blocks. Each has global eight-head self-attention (34 features per head), a residual connection, then a 272→544→272 GELU feed-forward network with a second residual. Dropout is zero. A final LayerNorm gives one contextual vector per token. The teacher processes `[8,288,272]` and gathers `[8,K,272]` only afterward, with gradients disabled. The student processes `[8,288−K,272]`. Padding and ordinary white paper can both be visible.
5. **Prediction.** Each missing location gets its learned position vector plus a shared trainable query. Eight-head cross-attention uses these queries and visible contextual tokens as keys and values. Add the attention output to the query and apply LayerNorm → linear 272→544 → GELU → linear 544→272. Hidden queries never attend to each other. The resulting `[8,K,272]` vectors predict contextual teacher vectors, with no pixel decoder. The position table is shared with the online encoder, so position itself can be predictive.
6. **Optimization.** Average `1 − cosine(prediction, stopped target)` over the 8K hidden vectors. Ink and white patches carry equal weight within the batch. Spherical runs also add `0.01 × SUSReg` on **visible** online outputs, so the prediction term alone is restricted to missing positions. Flatten windows and visible positions, normalize each vector, project onto 64 fresh random unit directions and multiply by √272. Match empirical sine/cosine moments to the standard normal characteristic function at 17 frequencies from −3 to 3 with normalized Gaussian weights. Multiply the average discrepancy by the number of visible vectors. This couples loss scale to K. There is no separate multi-view alignment loss.
7. **Update.** Clip global gradient norm at 2, then AdamW (constant 0.0003, default betas 0.9/0.999, weight decay 0.01). The EMA target starts as an exact copy and updates after each optimizer step: `teacher ← 0.99 × teacher + 0.01 × online`. Only its encoder is called. In `sphere`, the current online weights supply stopped targets before the optimizer step. The three runs share initialization and sample order (731), mask stream (732) and, where applicable, random directions (733).

Across all 500 batches, 247 used full-height masks. K varied from 4 to 96 (mean 40.84). Of 4,000 windows, 387 masks contained no pixel above 0.2. Averaging each update's fraction of above-threshold patches gives 24.3% of the prediction terms. This includes ruling and cannot distinguish meaningful whitespace from empty margins. The earlier 1,200-window audit below is a subset.

#### Run and evaluation

The approved inputs retain ruling. `python -m alignheb.jepa_v2_cache` produced 2,229 training lines and 354 later / 667 other-series lines, including short lines padded with paper. Run `python -m alignheb.jepa_v2 --mode ema --steps 500 --batch 8 --seed 731 --device mps` separately for `ema`, `sphere` and `sphere_ema`, then `python -m alignheb.jepa_v2_eval --count 320`. [Frozen probe results and page bootstrap intervals](jepa-v2-eval.json). One seed, 4,000 windows per variant, ~100 seconds total training. This short comparison tests the current configuration only.

The 1,933,104-parameter model uses two 272-D transformer layers, 16×16 patches, learned positions and a cross-attention predictor. The student gathers visible non-overlapping projections before attention. The teacher encodes all 288 positions before gathering targets. AdamW at 0.0003, EMA decay 0.99 where enabled, mean masked cosine loss. SUSReg uses a 0.01 coefficient, 64 random projections, a Gaussian approximation and 17 quadrature points on standardized projections. Pooling visible positions lets position variation satisfy part of the regularizer. Its weighted contribution at initialization was 9.77 versus 0.97 prediction loss.

Mask width uses the batch median body. Across the first 1,200 windows the 10th/50th/90th percentiles of mask width divided by individual ink height were 0.58/1.25/2.06. Only 23.3% of masked patches contained a pixel above 0.2 ink; 10.3% of masks had none. White space is intentional, but large regions of empty paper may dominate the loss.

| Four-way guarded retrieval | Later (182) | Other (159) |
|---|---:|---:|
| Random | 24.9% | 29.4% |
| Pixel interpolation | 26.6% | 27.9% |
| EMA | 20.5% | 25.2% |
| SUSReg | 25.9% | 23.3% |
| SUSReg + EMA | 28.3% | 22.3% |

Hide a 3×3 block and rank isolated center patches in identical blank surrounds at one fixed position. Match three distractors by visible horizontal seams. Average within page then across pages. All model intervals include 25% chance. Shuffled context scored 28.3% / 23.1% for SUSReg + EMA. The isolated candidates differ from contextual training targets, so failure could reflect this mismatch or weak prediction. The random baseline has an untrained predictor.

EMA alone reached 0.00294 prediction loss but nearly constant directions: on 64 later windows sampled with seed 17, mean cosine to the next window at corresponding ink-bearing positions (maximum ink >0.2) was 0.991 vs random 0.906, SUSReg 0.222 and SUSReg + EMA 0.161. Both spherical variants still had centered per-position effective rank near 5 of 272, below random (11–15). Neither improved overall linear geometry MSE over random. Adding a thin rule through ink left whole-window retrieval at ≥98.8%, including near-ceiling random features. At affected positions, relative displacement for SUSReg + EMA was 0.283 / 0.215 vs random 0.132 / 0.168. This does not establish learned ruling invariance.

On the same 64 windows with a fixed 3×3 mask centered at row 6, column 6 (zero-based), cosine between center predictions for different windows was 0.999999 EMA, 0.976 SUSReg and 0.966 SUSReg + EMA. Replacing visible handwriting with blank paper gave 0.999989, 0.406 and 0.142 respectively. The spherical models respond to the presence of writing, but changing which writing is visible has much less effect. Next separate ink, true space boundaries and padding in the loss audit. Keep ruling and compare matched masks before increasing training budget. Cross-page visual neighbor review and downstream transfer remain open.

### V3: scattered stroke prediction

**Current default: 28×28.** Switch between 28px and the earlier 24px masks on the same normalized 96×384 input. To keep the handwriting scale unchanged, only the patch projection pads by 8px vertically and 4px horizontally per side. The resulting 4×14 grid has 56 teacher tokens and 53 visible student tokens. Only the central 2×12 complete patches can be hidden, so the top and bottom 20px and outer 24px on either side always supply context. Three targets cover 6.38% of the image. The two layouts sample masks separately.

#### Earlier 24px comparison

The user found v2's large holes required guessing text, while the first v3 preview's 8px patches hid too little of a stroke. Keep the 96×384 normalization and ruling, excluding normalized strips shorter than 384px from this preview. The teacher receives 64 non-overlapping 24×24 patches; the student receives 61. Three targets hide 4.69% of the area (previously 24 small targets hid 4.17%). Each patch spans about half the normalized body height. Aim for 85% of targets to have at least one ink value above 0.2, preferring boundary whitespace for the rest. Each connected group is a single patch or an edge-sharing pair. Distinct groups cannot touch even diagonally. Separation takes priority over ink quota.

Run `.venv/bin/python -m alignheb.jepa_v3_review` and open `/alignheb/jepa/v3`. Across 39 review windows with 24px masks, 94 of 117 targets met the ink threshold. There were 107 singles and five pairs. The masks hid a mean 7.7% of total window ink. Only the 28px configuration proceeded to training.

`jepa_v3.py` retains the two-block transformer. Project each patch center's signed vertical distance from baseline row 71, divided by 96, into embedding space. Each attention head learns a bias for signed column offset. There is no learned absolute x embedding. Missing-position queries cross-attend to visible tokens, then self-attend to share the evidence before predicting the full-view targets. The teacher still contextualizes every patch before selection.

For future evaluation, repeat with uniformly scattered masks matched for group sizes: choosing targets by ink gives the student an implicit prior about which positions contain strokes. Report ruling, whitespace, singletons and pairs separately. A future ConvNeXtV2 patch stem could process each 28×28 patch independently before contextual attention; isolate spatial normalization as well as convolution, and test that changing hidden pixels cannot alter the visible representation at a fixed mask.

#### 28px canary

Run `.venv/bin/python -m alignheb.jepa_v3_train`, then `-m alignheb.jepa_v3_eval` and `-m alignheb.jepa_v3_gallery` with the same interpreter. `/alignheb/jepa/v3/trained` uses the final saved teacher and student on 40 recorded training windows. Steps identify input provenance only.

The [training audit](jepa-v3-train.json) covers 500 updates × 8 windows per mode on MPS, seed 731, same optimizer and objectives as v2. The normalized cache retained 2,147 train, 349 later and 647 other lines. Identical masks across modes: 10,192 of 12,000 targets exceeded 0.2 peak ink; 21.28% of windows included an adjacent pair. No connected group exceeded two patches. Changing the token count also reduced SUSReg's sample-count multiplier: 424 visible tokens per batch versus typically around 2,000 in v2.

[Held-out results](jepa-v3-eval.json): 320 windows per cohort, 802 later and 816 other-series ink targets. Three negatives at the same position from other windows were matched by mean ink. The teacher encoded each candidate on an otherwise blank strip. Scores average within pages then across pages. Every model's 95% page-bootstrap interval includes 25% chance.

| Four-way accuracy | Later | Other |
|---|---:|---:|
| Random weights | 24.6% | 25.4% |
| EMA | 23.0% | 21.0% |
| SUSReg | 24.9% | 26.7% |
| SUSReg + EMA | 23.6% | 26.4% |
| Four-direction pixel interpolation | 77.5% | 75.3% |

EMA's mean same-position teacher cosine across different windows was about 0.996. SUSReg reduced it to 0.267 / 0.259; its full-context teacher cosine improved by 0.074 / 0.069 when using correct versus shuffled student context. This can reflect shared context even if the predicted vector misses the hidden shape. The interpolation control uses visible boundaries directly, including ruling; the v2 guarded retrieval benchmark measured a different task. Neither writer transfer nor ruling invariance was established.

**Matched-context check.** `python -m alignheb.jepa_v3_context_eval` reuses the same 1,618 queries and choices, placing each candidate in the same visible query window with the other two holes blanked. [Results](jepa-v3-context.json): EMA 22.6% / 21.4%, SUSReg 25.7% / 26.5%, both 24.9% / 26.0%. Every paired 95% page-bootstrap interval against chance and shuffled context included zero. Restoring context did not rescue retrieval. Paste seams remain a possible cue. Before scaling, try overfitting a fixed small set and testing a supervised probe for stroke continuity on frozen features to separate predictor failure from loss of local information.

### Does longer training or augmented synthetic handwriting change the result?

Run `.venv/bin/python -m alignheb.jepa_scale_train --arm real` and repeat for `mixed` and `synthetic`. Keep the 28px v3 model, current stopped teacher, SUSReg, optimizer, seed 731 and batch of eight unchanged. Each arm starts from scratch and runs continuously for 5,000 steps. Save at 500, 1,000, 2,000, 3,500 and 5,000. Mixed replaces four real samples per batch, so this compares data mixtures at fixed total examples. It does not hold the number of real examples fixed. Real-only resamples the same underlying pages.

`jepa_scale_data.py` renders independent Hebrew character sequences from the paired encoder's handwriting fonts (92 training, 20 held out). It jitters baseline, character positions and spacing, varies intensity and sometimes applies shear, thickening, mild blur or faint ruling. Each window uses a single font. These are repeated glyphs with perturbations; they lack natural connections and variation within a writer. No Sinai transcript is used.

Use the 5,000 vs 500 step change as the main learning comparison. Check both Sinai cohorts against shuffled context and compare data mixtures at equal steps. Treat intermediate peaks as exploratory. Separately check whether local ink geometry can be decoded from frozen features, since a failing predictor can coexist with a useful encoder. One training seed and one objective cannot rule out later learning under a different schedule or model.

#### Scale results, seed 731

The [real](jepa-scale-real-731.json), [mixed](jepa-scale-mixed-731.json) and [synthetic](jepa-scale-synthetic-731.json) runs each consumed 40,000 windows. All 15 checkpoints were finite. The first 4,000 real windows and masks matched the v3 audit. The replay's MPS weights differed slightly by step 500, so all changes below compare checkpoints within the new runs.

Run `.venv/bin/python -m alignheb.jepa_scale_eval` for [all checkpoints](jepa-scale-eval.json). Four-way isolated patch retrieval, page- or font-averaged accuracy, 500 → 5,000 steps. There were 802, 816 and 872 eligible queries respectively from 320 windows per cohort.

| Training | Sinai later | Sinai other series | Held-out fonts |
|---|---:|---:|---:|
| Real | 25.3 → 25.0% | 26.6 → 29.9% | 26.4 → 26.1% |
| Mixed | 23.8 → 26.3% | 28.9 → 28.6% | 28.7 → 30.0% |
| Synthetic | 24.0 → 24.8% | 26.8 → 25.8% | 28.0 → 30.3% |
| Pixel interpolation | 77.5% | 75.3% | 77.0% |

All nine paired 95% bootstrap intervals for changes from step 500 include zero. At 5,000 steps real-only beats shuffled context on other-series Sinai by 6.8 points (95% interval 3.6–10.1), and synthetic-only beats shuffled on unseen fonts by 5.0 points (0.6–9.4). Mixed has no clear advantage over real-only on either Sinai cohort. These intervals quantify evaluation sample variation, not variability across training seeds, and are unadjusted for multiple comparisons.

In the [matched-context check](jepa-scale-context.json), mixed reaches 30.6% vs 24.4% shuffled on other-series Sinai (paired difference 2.0–10.5 points) and 28.3% vs 25.0% on later pages (−1.1 to 7.9). Shared context and seams can help rank pasted candidates. A modest ability to use context is plausible. Reliable transfer across real cohorts remains unproven.

Per-position effective rank on Sinai rose from roughly 6–9 to 23–28. A ridge decoder fitted on 320 real training windows predicted 7×7 block-averaged ink from **visible full-view** features. On Sinai the trained models reached R² 0.90–0.91 at 5,000 vs 0.94–0.96 at 500 and 0.99 for a frozen random encoder. A random projection already preserves substantial coarse pixel detail. Increasing diversity alone did not improve linear access to local ink. Repeat the promising comparisons across seeds and test direct local reconstruction before scaling further.

### Long mixed training: paired JEPA and pixel prediction

Plan before evaluation: three paired seeds (731, 1741, 2753), 25,000 updates each, eight windows per update. Each pair shares one sequence of 100,000 real crops and 100,000 augmented Hebrew handwriting renders. The six runs therefore consume 1.2 million window presentations, with 300,000 synthetic draws across seeds. The real lines and underlying font glyphs recur. The stronger generator changes the training distribution, so use the 5,000-step checkpoints **within** these runs to measure further learning.

Keep the 28px v3 transformer, three targets, optimizer and 50:50 mixture fixed. Compare spherical JEPA with direct grayscale prediction using a linear layer over each predicted vector and binary cross-entropy with fractional ink targets. Evaluate at 500, 5,000, 10,000, 15,000 and 25,000 updates on the fixed scale panels. The pixel predictor scores candidates in pixel space; JEPA uses isolated teacher embeddings. A gap between them can reflect the scoring space as well as the training objective.

Primary check: does correct context consistently beat shuffled context at 25,000 steps on **both** Sinai cohorts, across seeds? Compare against interpolation and examine error in the central 20×20 pixels separately to see how far boundary information carries. Keep held-out fonts separate. Reusing the same evaluation pages across seeds measures training variability without increasing the number of independent pages. These are development panels; reserve unseen wild pages for transfer.

`jepa_long_data.StrongSynthetic` uses the existing 92 training fonts. About 16% of renders receive only mild position, spacing and intensity variation. Among the rest, 35% use tighter spacing (subtract 3–9px on selected advances), 22% receive a partial single, double or scribbled strikeover, and 30% each receive ruling or Gaussian noise. These events can coincide. Glyphs combine by maximum ink where they overlap. An overlap flag counts any intersection above 32/255 anywhere in a window, even a single pixel. The held-out synthetic panel still uses the earlier generator.

For each seed and arm, run `.venv/bin/python -m alignheb.jepa_long_train --arm jepa --seed 731` followed by `.venv/bin/python -m alignheb.jepa_long_eval --arm jepa --seed 731` (substitute `pixel` for direct prediction). Compare the cumulative input and mask digests at every saved step. The latest checkpoint includes optimizer and sampler state. Generate `/alignheb/jepa/long` with `.venv/bin/python -m alignheb.jepa_long_gallery --seed 731` after both arms complete.

#### Long-run findings

All 30 checkpoints had finite weights; input and mask digests matched within every pair. Mean four-way accuracy (%) across three seeds, equal weight per page or font within seed. Each column uses the same 802 later, 816 other-series and 872 synthetic queries throughout.

| Updates | JEPA later | JEPA other | JEPA fonts | Pixel later | Pixel other | Pixel fonts |
|---|---:|---:|---:|---:|---:|---:|
| 500 | 24.0 | 25.6 | 28.6 | 22.3 | 22.9 | 21.9 |
| 5,000 | 26.9 | 27.4 | 30.4 | 24.0 | 25.7 | 25.3 |
| 10,000 | 47.3 | 49.1 | 42.7 | 54.6 | 51.0 | 44.0 |
| 15,000 | 77.6 | 75.5 | 74.9 | 77.1 | 74.5 | 67.8 |
| 25,000 | 90.5 | 89.3 | 90.1 | 85.9 | 84.4 | 79.5 |
| Interpolation | 77.5 | 75.3 | 77.0 | 77.5 | 75.3 | 77.0 |

The onset varied by seed: at 10k later-page JEPA accuracy ranged from 29.2% to 64.5%. At 25k all seeds beat shuffled context and interpolation on both Sinai panels for both objectives (paired page bootstrap 95% intervals excluded zero). JEPA effective rank on later pages grew from 22.9 at 5k to 25.5 at 25k despite the large retrieval change. Pixel prediction reduced central 20×20 MSE from interpolation's 0.0804 to 0.0527 on later pages and 0.0637 to 0.0424 on other pages.

[Candidate boundary ablation](jepa-long-boundary.json): at 25k keep student inputs and choices fixed, blank part of each isolated JEPA candidate before encoding. Retaining only the outer four pixels on each side gave 89.2% / 87.9% / 89.2% (later / other / fonts); retaining only the central 20×20 gave 41.0% / 44.0% / 35.8%. These edits change the candidate distribution and leave the original ink matching intact. The rim suffices for most retrieval decisions. This supports local continuation; it does not establish letter identity, ruling invariance or downstream alignment. Test distractors matched on visible stroke endpoints, and compare frozen encoders on exact-span alignment. A long run without stronger augmentation would be needed to isolate the augmentation effect.

### Frozen JEPA transfer to transcript alignment

The primary endpoint is the fraction of matched ORLI cutouts receiving exactly the right word boundaries, including empty spans. Use all 16 later and 21 other-series Sinai pages held out of JEPA training. These pages have already been used to evaluate stroke prediction. The default reference font (OH AdiLeon) is among the training fonts. Separately test unseen synthetic font pairs. Retain the paired CNN and compare a randomly initialized transformer to isolate the contribution of the learned weights.

Use tight ink at 84px height on both sides, with three vertically stacked 28×28 patches and 14px horizontal sampling. This matches the paired CNN's relative sampling density (4px stride at 24px height). Preserve the glyph orientation and traverse frames right to left. Concatenate top, middle and bottom contextual encoder vectors into one 816-dimensional descriptor, then normalize the whole vector. The cost is one minus cosine similarity. Encode cutouts independently so context cannot cross their seams. The reference receives a single rendered transcript. Reuse the weighted affine-gap path, original spacing, empty-span eligibility and word-boundary projection. PAGE baselines and transcription boundaries are unavailable to the matcher.

`jepa_align.describe` interleaves two sampling phases, each with 28px horizontal pitch. Use up to 14 contextual columns per window and retain the most central occurrence of each sample. The three rows are centered vertically in the 96px training coordinate system. Tight-crop scaling and three rows change the geometry from training's baseline-normalized four rows. Experiments uses seed 731, while the benchmark tests all three frozen seeds.

Run `.venv/bin/python -m alignheb.benchmark_jepa_align --group synthetic --output alignheb/jepa-alignment-held.json`. [Exact spans](jepa-alignment-held.json) with 20 held-out font pairs, historical page indices 0–19 long and 20–39 short. Entries for JEPA and random weights are counts by seed (731, 1741, 2753); repeated seeds share the same examples. Mixed-edit scoring compares the surviving original words.

| Condition | Lines | JEPA | Random | Paired CNN | Rendered widths |
|---|---:|---:|---:|---:|---:|
| Long clean | 179 | 130 / 131 / 125 | 93 / 96 / 99 | 179 | 136 |
| Long mixed | 179 | 57 / 56 / 50 | 47 / 62 / 55 | 162 | 32 |
| Short clean | 338 | 209 / 188 / 196 | 143 / 148 / 139 | 338 | 320 |
| Short mixed | 338 | 88 / 99 / 83 | 61 / 66 / 63 | 317 | 74 |

In the [same-font control](jepa-alignment-same.json) on the same 179 clean long lines, JEPA seed 731 recovered 168 spans versus 130 with a different reference font; the paired encoder scored 179 in both cases. The gap is consistent with sensitivity to writer style and rendering geometry. This control changes the reference image and word advances together.

Run `.venv/bin/python -m alignheb.benchmark_jepa_align --group sinai` for the [Sinai results](jepa-alignment.json). ORLI supplied 1,005 usable cutouts. One-to-one polygon matching scored 995 against 1,021 annotations; 10 unmatched cutouts and 26 missed annotations are outside the exact-span denominator. Polygon IoUs and paired CNN counts agreed across repeats.

| Sinai | Matched cutouts | JEPA by seed | Random by seed | Paired CNN | Rendered widths |
|---|---:|---:|---:|---:|---:|
| Later (16 pages) | 346 | 156 / 168 / 167 | 84 / 81 / 94 | 330 | 45 |
| Other (21 pages) | 649 | 198 / 163 / 149 | 104 / 83 / 117 | 617 | 31 |
| All 37 pages | 995 | 354 / 331 / 316 | 188 / 164 / 211 | 947 | 76 |
| Complete ordered subset (16 pages) | 376 | 149 / 146 / 137 | 75 / 67 / 91 | 362 | 26 |

Across seeds, JEPA recovered 33.5% of exact spans. The advantage over random initialization was 14.7 percentage points (95% paired page bootstrap 10.1–19.9), while the deficit to the paired CNN was 61.6 points (56.0–66.6). Average counts across seeds within page, resample 37 pages with replacement 10,000 times using NumPy seed 731, then divide total exact counts by total matched counts in each replicate. These intervals describe page variation conditional on these seeds. Seed 731 placed 8,466/9,995 words correctly despite only 354 exact spans. Keep paired gap matching as the default. Frozen cosine matching transfers some information, but strong within-style continuation did not imply cross-writer correspondence. Test cross-font invariance and training-compatible vertical normalization before attributing the gap to the objective alone.

#### Four-row alignment and pooling

Compare both reductions at both geometries. The 84px control uses three tight-crop rows. The 96px condition uses `jepa_v3_data.normalize` on the tight ink crop, with the ink-mass fallback on both ORLI and rendered strips. This targets body top 24 and baseline 71 without consulting PAGE. The 28px projection uses the original 8px internal vertical padding, so the outer rows each see 20 image pixels. The four contextual vectors are either concatenated (1,088 dimensions) or averaged elementwise (272 dimensions), followed by a single L2 normalization. Keep the 14px horizontal step, cosine cost and weighted-gap matcher fixed. The geometry comparison changes the body scaling, horizontal sample count, vertical positions and number of rows together. The pooling comparison within each geometry uses the same encoder outputs.

Run `.venv/bin/python -m alignheb.benchmark_jepa_pool --group synthetic --output alignheb/jepa-pool-synthetic.json`. [Synthetic exact spans](jepa-pool-synthetic.json), seed 731, same 80 pages and original 84px counts verified per page:

| Condition | Lines | 84 concat | 84 mean | 96 concat | 96 mean | 96 mean random |
|---|---:|---:|---:|---:|---:|---:|
| Long clean | 179 | 130 | 113 | 152 | 163 | 103 |
| Long mixed | 179 | 57 | 58 | 83 | 96 | 56 |
| Short clean | 338 | 209 | 181 | 285 | 304 | 212 |
| Short mixed | 338 | 88 | 61 | 140 | 139 | 100 |

The [same-font control](jepa-pool-same.json) improved from 168 to 177 of 179 long clean spans. Across different fonts, the geometry change helped in every condition, while mean pooling hurt both clean conditions at 84px and helped both at 96px. The short mixed condition remained difficult with either reduction.

Run `.venv/bin/python -m alignheb.benchmark_jepa_pool --group sinai --output alignheb/jepa-pool-sinai.json`. [Sinai exact spans](jepa-pool-sinai.json), averaged across the same three seeds. All 111 page/seed baseline scores reproduced.

| Panel | Matched | 84 concat | 84 mean | 96 concat | 96 mean | Paired CNN |
|---|---:|---:|---:|---:|---:|---:|
| Later | 346 | 47.3% | 35.3% | 69.8% | 75.8% | 95.4% |
| Other | 649 | 26.2% | 25.9% | 45.2% | 55.1% | 95.1% |
| All | 995 | 33.5% | 29.2% | 53.8% | 62.3% | 95.2% |
| Clean ordered subset | 376 | 38.3% | 34.3% | 59.3% | 66.1% | 96.3% |

96px mean pooling recovered 624, 606 and 630 of 995 spans by seed, versus 237 for the 96px mean random control (seed 731 only). Relative to 84px concat, 96px concat gained 20.2 points (95% paired page bootstrap 16.7–23.8); mean pooling at 96px added 8.5 points (6.2–10.9). The combined gain was 28.8 points (24.5–33.0), using the same bootstrap protocol above. Mean pooling at 84px lost 4.4 points. Exact boundary accuracy rose from 49.4% to 76.9% and word assignment from 84.4% to 94.9%. Use 96px mean pooling as the frozen JEPA reference; retain the paired CNN for alignment.

#### Planned experiment: independent horizontal and vertical scale jitter

**Hypothesis.** A fixed 28px patch covers a different fraction of a letter when the fallback normalization under- or overestimates the body of an uneven ORLI cutout. That could account for some of the gap to the paired CNN. The 84→96 experiment also changed body scaling, row positions and sampling density, so it did not isolate robustness to residual scale errors. The JEPA objective predicts targets within a single warped view; exposure to more scales may help, but the loss does not enforce cross-scale invariance. This intervention targets residual scale rather than missing strokes, cutout order, or baseline displacement.

**Training.** Start both arms from the same archived 25k spherical JEPA weights per seed, resetting AdamW and training RNGs identically. Keep the 50/50 real/synthetic mix, 96×384 canvas, 28px projection, mask rules and objective. The control keeps its original inputs. In the jitter arm, independently draw horizontal and vertical scale factors for each real and synthetic window from a normal distribution centered at 1 with σ=0.125, rejecting draws outside [0.75, 1.25]. Transform after normalization and before mask sampling; share the resulting pixels between student and target paths. Anchor horizontally at window center and vertically at the nominal baseline (row 71). Shrinking can introduce blank margins; stretching can clip the window edges. Neither arm renormalizes after augmentation. Compare on the same pre-warp examples; ink-dependent mask positions may differ after warping.

**Schedule.** Run a short L4 canary with checkpoint recovery before the full pair. Start from historical seed 731 with continuation RNG seed 10731 in both arms, so the random training stream does not restart at the historical run's first example. Run 25k *additional* updates per arm, evaluating the starting checkpoint and exports after +5k, +15k and +25k. Confirm with historical seeds 1741 and 2753 (continuation seeds 11741 and 12753) if the first pair improves alignment. Use canary throughput to size execution segments; if a run needs more time than a task permits, resume the same run at a higher step limit with all other inputs fixed. Store input versions and periodic resumable state outside the container. See [the L4 job runbook](gcp-train/README.md).

**Evaluation.** Freeze the 96px/four-row mean-pooled descriptor, 14px stride, cosine cost and weighted-gap solver. Compare checkpoint zero, both continuation arms at equal update counts, and the paired CNN on the same 37 held-out Sinai pages and the same clean/mixed synthetic font pairs. Use exact spans as the primary outcome, plus boundary and word counts. Bootstrap matched differences by page (by font pair on synthetic data).

- Measure natural residual scale before scoring using the distance between the 10th and 90th percentiles of vertical ink mass on each normalized ORLI cutout. Report exact spans on the bottom quartile and overall. Treat this subset as diagnostic, since ruling and strikeovers can affect measured ink extent.
- For a direct robustness test, hold the reference fixed and alter the **already-normalized query** on held-out synthetic pairs: identity, horizontal-only, vertical-only and opposite-sign x/y factors, at 12.5% and 25% deviations. Do not normalize these test images again. Keep the labels and reference word edges fixed, and recompute source frame counts/cut positions from the transformed query. Give stretched queries enough horizontal canvas to retain the transcript, so missing glyphs do not dominate the scale test.
- Inspect the actual warped training windows and masks, especially at the extremes: clipping, border padding, ruling, and target ink coverage. Also test whether a true cross-scale/cross-font match outranks similar same-style distractors. Masked-patch retrieval alone can reward local stroke continuity.

Advance the jitter arm only if it improves exact spans on the scale stress test relative to the equal-step control, the natural small-body Sinai subset supports the same conclusion, and clean accuracy is preserved. Report if both arms improve equally: that would support more training without establishing a benefit from scaling.

#### First L4 continuation pair

Both 25k-update arms used historical seed 731 weights and continuation seed 10731. Cloud Run execution `alignheb-jepa-scale-control-crg4t` completed in 15m 53s; `alignheb-jepa-scale-jitter-tfftv` completed in 23m 35s. Their versioned exports, final summaries and optimizer/RNG resume states are archived locally under `.jepa/scale-continuation/{control,jitter}/`, alongside the Cloud Storage manifests. An independent L4 canary resumed directly from step 2 at step 3 before either full run started.

Run `.venv/bin/python -m alignheb.jepa_scale_continuation_eval --device mps --steps 500 5000 10000 15000 25000` for the [retrieval report](jepa-scale-continuation-eval.json), then `.venv/bin/python -m alignheb.jepa_long_gallery --device mps` to update `/alignheb/jepa/long`. The masks, isolated ink-matched candidates, tie handling, shuffled donors and interpolation control are unchanged from the long-run evaluation. The historical 25k scores reproduce exactly on all three fixed panels.

| Held-out panel | Queries | Original 25k | Control +25k | Jitter +25k | Paired jitter − control (95% CI) |
|---|---:|---:|---:|---:|---:|
| Later Sinai | 802 | 92.03% | 94.80% | 94.15% | −0.65 pp [−2.45, +1.20] |
| Other Sinai | 816 | 91.46% | 95.12% | 95.16% | +0.04 pp [−2.24, +2.19] |
| Unseen handwriting fonts | 872 | 90.41% | 95.18% | 95.63% | +0.45 pp [−0.94, +1.75] |

Both continuations improve on the starting checkpoint. Jitter scored higher than control at +500 on Later Sinai and synthetic fonts, but was lower on Later Sinai at +15k. At +25k all paired intervals include zero. The intervals resample pages or font writers and describe this one training pair. Shuffled-context scores remain near the 25% chance rate. This evaluation uses the original, unwarped panels, so it tests whether jitter preserves ordinary stroke retrieval; it does not establish robustness to scale mismatch or improvements in transcript alignment.

#### Downstream alignment protocol for the L4 pair

Run `.venv/bin/python -m alignheb.benchmark_jepa_continuation --group sinai --steps 5000 15000 25000` and repeat with `--group synthetic`. The original seed-731 96px mean-pooled model must reproduce the prior per-page counts and coverage. CNN counts are reused from the same cases in the historical benchmark. Each new model uses the same 14px RTL sampling, cosine costs and weighted gap solver. Sinai uses live ORLI inference and the fixed rendered reference; PAGE enters only when matching predictions to ground truth. Synthetic mixed edits are scored on surviving original words. For the smallest-ink Sinai subset, rank the 1,005 detected cutouts by the number of normalized rows spanning the 10th–90th percentiles of vertical ink mass, then apply the usual PAGE score to the lowest quartile. Break tied extents by page ID and cutout index.

Run `.venv/bin/python -m alignheb.benchmark_jepa_scale_stress` on the same 40 clean synthetic pages for unwarped alignment and horizontal-only, vertical-only and opposing x/y changes at 12.5% and 25% in both directions. This compares the original and final checkpoints on an otherwise fixed reference and word-edge projection. Horizontally resize the query canvas to preserve ink and update its cut coordinates. Vertically scale around the nominal baseline into the original 96px height; retain and report clipped ink mass rather than dropping those lines. Scale is applied after normalization, so it cannot be removed by re-normalizing the query.

[Unwarped synthetic results](jepa-continuation-synthetic.json): exact spans on identical clean or mixed-edit cases. All 80 historical warm scores reproduced.

| Condition | Lines | Original | Control +25k | Jitter +25k | Paired CNN |
|---|---:|---:|---:|---:|---:|
| Long clean | 179 | 163 | 160 | 161 | 179 |
| Long mixed | 179 | 96 | 99 | 87 | 162 |
| Short clean | 338 | 304 | 285 | 305 | 338 |
| Short mixed | 338 | 139 | 132 | 151 | 317 |

Jitter gains 20 and 19 spans over the continued control on short clean and short mixed cases, while losing 12 on long mixed cases. Every condition-level paired 95% interval for jitter minus control includes zero (10,000 paired font-pair resamples with seed 731). Across all four conditions, final jitter gains only 2 spans over the original checkpoint (704 versus 702 of 1,034).

[Query-only scale stress results](jepa-scale-stress.json): exact spans. Each of the 517 labeled cutouts is reused in each condition; aggregate confidence intervals resample the 20 font pairs, keeping both lengths and every perturbation together.

| Scale change | Scored instances | Original | Control +25k | Jitter +25k |
|---|---:|---:|---:|---:|
| Identity | 517 | 90.33% | 86.07% | 90.14% |
| 12.5%, all directions | 3,102 | 88.07% | 86.33% | 88.46% |
| 25%, all directions | 3,102 | 84.75% | 85.30% | 85.59% |
| All non-identity | 6,204 | 86.41% | 85.82% | 87.02% |
| Vertical shrink only | 1,034 | 83.08% | 80.75% | 83.66% |

Across non-identity cases, jitter gained 0.61 pp over the original (95% paired CI −0.79 to +2.00) and 1.21 pp over the control (−1.73 to +5.20). The largest positive movement against the original was with 25% horizontal stretch and vertical shrink (80.85% to 85.69%); the reverse perturbation went from 88.01% to 84.14%. Vertical stretching clipped 1.78% and 3.75% of the expanded ink mass at 12.5% and 25%, respectively. Shrink-only cases had no clipping.

[Held-out Sinai results](jepa-continuation-sinai.json): all 37 pages reproduced the original seed-731 scores and coverage. Exact spans:

| Cohort | Matched | Original | Control +5k | Jitter +5k | Control +15k | Jitter +15k | Control +25k | Jitter +25k | Paired CNN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 37 pages | 995 | 624 | 677 | 574 | 635 | 580 | 631 | 569 | 947 |
| Later (16 pages) | 346 | 272 | 284 | 249 | 267 | 251 | 265 | 240 | 330 |
| Other (21 pages) | 649 | 352 | 393 | 325 | 368 | 329 | 366 | 329 | 617 |
| Complete ordered (16 pages) | 376 | 249 | 271 | 238 | 251 | 229 | 248 | 244 | 362 |
| Smallest normalized ink extent | 248 | 158 | 175 | 151 | 169 | 157 | 172 | 149 | — |

The smallest-extent subset had vertical ink mass extents at or below 38 rows; 248 of its 251 detected cutouts matched PAGE. At +25k jitter scored 57.19% overall, down 5.53 pp from the original (95% paired page bootstrap −10.05 to −1.30), and down 6.23 pp from the equal-step control (−10.35 to −2.24). It trailed the control at all three milestones and on the small-extent subset (149/248 versus 172/248 at +25k). The final control's +0.70 pp over the original was inconclusive (−3.83 to +5.26). The +5k control was the best JEPA checkpoint on this panel: 68.04%, +5.33 pp over the original (unadjusted interval +1.15 to +9.26, conditional on this training seed). Validate checkpoint selection on a fresh panel. Bootstraps resample the matched pages 10,000 times with seed 731 and divide total correct spans by total scored cutouts in each draw.

These runs do not support replacing the original JEPA checkpoint with the scale-jitter continuation. The final jitter model improved held-out patch retrieval while losing real exact-span alignment. The paired CNN remains the default.

#### Clean 50k training from initialization

Retire scale jitter for the next run. Train spherical v3 JEPA from initialization for 50,000 total updates using seed 731 and the original 50/50 real–synthetic recipe. This is a separate test from the earlier 25k control continuation, which began from pretrained weights with fresh optimizer state and a new data stream. Keep the original batch size of eight, 96×384 geometry, 28px patches, three hidden targets, strong synthetic generator, AdamW learning rate of 0.0003, and spherical regularizer. Use the existing train-only v3 cache on the L4 and preserve optimizer and RNG state across Cloud Run retries.

Compare 25k, 30k, 40k and 50k checkpoints from the same training trajectory, as well as the archived original 25k checkpoint. Use the same four-choice patch retrieval and fixed downstream alignment panels. Judge longer training primarily by the 50k-minus-25k exact-span difference within the new run, not by the highest result across milestones. Compare the archived +5k control and paired CNN for context. No encoder or alignment default changes before results.

Cloud Run execution `alignheb-jepa-clean-50k-kmdwj` finished in 31m 02s without retries. Its manifest and versioned exports are archived under `.jepa/clean-50k/`. Use `jepa_long_eval --arm jepa --seed 731 --steps 25000 30000 40000 50000 --checkpoint-dir alignheb/.jepa/clean-50k --output alignheb/jepa-clean-50k-retrieval.json` and `benchmark_jepa_continuation --group sinai --clean-checkpoints alignheb/.jepa/clean-50k` (repeat with `--group synthetic`), invoking both modules with `.venv/bin/python -m alignheb.<module>`.

All eight exported checkpoints have finite weights; the run presented 200,000 real and 200,000 synthetic windows. The accumulated input/mask digest at 25k differs from the archived Mac run despite the same seed and recipe, so use the L4 run's own 25k checkpoint for the training-duration comparison.

[Four-choice patch retrieval](jepa-clean-50k-retrieval.json), equal page or writer weight on the same historical panels:

| Updates | Later Sinai | Other Sinai | Unseen handwriting fonts |
|---|---:|---:|---:|
| 25k | 90.17% | 91.52% | 91.30% |
| 30k | 91.26% | 92.49% | 93.42% |
| 40k | 95.63% | 95.54% | 95.35% |
| 50k | 96.27% | 96.64% | 96.25% |

The 50k checkpoint gained 5.0–6.1 pp over its own 25k checkpoint in patch retrieval. At 50k, shuffled-context accuracy remained near the 25% chance rate (23.51%, 23.58%, 26.61%).

[Synthetic exact spans](jepa-clean-50k-synthetic.json), with all 80 archived warm scores reproduced:

| Condition | Lines | Archived 25k | L4 25k | L4 30k | L4 40k | L4 50k | Paired CNN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long clean | 179 | 163 | 163 | 161 | 165 | 154 | 179 |
| Long mixed | 179 | 96 | 94 | 93 | 95 | 94 | 162 |
| Short clean | 338 | 304 | 293 | 303 | 302 | 300 | 338 |
| Short mixed | 338 | 139 | 126 | 138 | 138 | 135 | 317 |
| All | 1,034 | 702 | 676 | 695 | 700 | 683 | 996 |

The 50k checkpoint adds seven exact spans to its own 25k result (+0.68 pp; 95% paired font-pair bootstrap −3.72 to +5.05), an inconclusive gain. The 40k checkpoint scores highest among the L4 checkpoints on this panel.

[Sinai exact spans](jepa-clean-50k-sinai.json), same ORLI cutouts and frozen 96px mean-pooled gap matcher. The 37 per-page archived scores and coverage checks all passed.

| Cohort | Matched | Archived 25k | L4 25k | L4 30k | L4 40k | L4 50k | Archived +5k control | Paired CNN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 995 | 624 | 551 | 561 | 593 | 549 | 677 | 947 |
| Later | 346 | 272 | 228 | 229 | 254 | 232 | 284 | 330 |
| Other | 649 | 352 | 323 | 332 | 339 | 317 | 393 | 617 |
| Complete ordered | 376 | 249 | 223 | 227 | 231 | 226 | 271 | 362 |
| Smallest normalized ink extent | 248 | 158 | 154 | 150 | 157 | 151 | 175 | — |

At 50k, exact spans are 55.18% versus 55.38% at 25k in the same run (−0.20 pp, 95% paired page bootstrap −4.94 to +4.76). The best L4 result was 59.60% at 40k (+4.22 pp versus its 25k, interval −0.54 to +9.07). It still trailed the archived 25k model's 62.71% and the previous +5k continuation's 68.04%. The strongest patch retrieval checkpoint was not the strongest aligner. This is one training trajectory; the results do not support promoting the 50k checkpoint or choosing alignment checkpoints by retrieval alone.

```bash
.venv/bin/python -m alignheb.jepa_data
.venv/bin/python -m alignheb.jepa
.venv/bin/python -m alignheb.jepa_eval
.venv/bin/python -m alignheb.jepa --frozen
.venv/bin/python -m alignheb.jepa_eval --frozen
```

Local `.jepa/` holds the cache, checkpoints and `gallery.html` (also `/alignheb/jepa` in Workbench). The gallery samples 12 queries per width from the other series without filtering on correctness. It shows retrieved real fragments, not generated ink. [Canary metrics](jepa-results.json) · [Frozen control](jepa-random.json).
