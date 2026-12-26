# AlignHeb: width-only CONTROL

This offline experiment asks how far **only relative line ink widths** and a flat transcript get us. It generates synthetic pages, not human samples. Nothing is trained or manually annotated. This is not a measurement of real handwriting performance.

## Run

From the repository root, using the existing environment containing Pillow, fonttools and the dependencies of `document_synth.synth`, and the repository's `hebrew-fonts.zip` generator asset:

```sh
.venv/bin/python -m unittest alignheb.test_control
.venv/bin/python -m alignheb.control --pages 2 --seed 42 --samples 2 --output /tmp/alignheb-smoke
.venv/bin/python -m alignheb.control --pages 100 --seed 42 --samples 5 --output /tmp/alignheb-control
.venv/bin/python -m alignheb.control --pages 100 --seed 42 --samples 5 --line-width-factor 2.5 --output /tmp/alignheb-control-wide
```

`--samples` controls the number of inspectable pages (default 3); `--pages` defaults to 10. Runs are offline. `report.json` contains configuration, aggregate counts and metrics, per-page source words, observed ink widths, line geometry, true and predicted half-open spans, each reference transcript and its advances, corruption indices, and per-case metrics. Font IDs map to archive paths and SHA-256 hashes; page seeds permit regeneration. `samples/page_NNN/` has the composite source page, individual line cutouts and a single-line clean cross-font `reference.png`. Output files at the specified path can be overwritten. Reproducibility requires the same asset, Python/Pillow/FreeType environment and code; font sizes are pixels.

`--line-width-factor` is a positive finite multiplier for the page wrapping target before line-level width jitter; it defaults to `1.0` and is recorded in the report configuration. A different factor preserves the selected source words and fonts for each seed, but changes wrapping and can consequently change later line-level random draws.

## Design

The handwriting pool is the generator's OH catalog, restricted to `-Regular` faces, omitting Dfus, serif and other explicitly named display styles. It selects one face per writer directory (also removing TTF/OTF duplicates), checks the cmap for all 27 Hebrew letters and excludes faces whose generator blacklist includes any of them. This is a conservative naming-based proxy for writer identity/handwriting, not a manual aesthetic audit. Source and cross-font reference are distinct writer directories per page; same-font results are a separate optimistic sanity control. There is no training set or learned model, so “held-out” means a different font within each pair, not a corpus-level split.

Words are sampled independently from the repository's locally assembled Hebrew word list, filtered to unmarked Hebrew letters. This yields real-word tokens but not grammatical sentences. We draw each word with Pillow's BASIC layout: for **pure unmarked Hebrew only**, reverse the logical letter sequence for left-to-right drawing, but never flip pixels or mirror glyphs; place logical words from right to left. This explicit restricted handling works without RAQM; it does not support niqqud, punctuation, Latin, digits, bidirectional mixtures or contextual shaping. Composite pages use a page-level face and size, randomized wrapping target and short lines, line-level size jitter, spacing and margins. Each line's measured width is the pixel bounding box of actual rendered ink, excluding whitespace and margins, not its GT advances. This simulation does not model individual handwriting variation, noise, rotation, segmentation errors, or real ORLI cutouts.

Each page is reused for exact text and independently seeded 10/20/30% word substitutions (rounded to a word count), with the same edited transcript in both font conditions. Substitution preserves word indices; changed indices are explicit, so scoring includes substitutions as positional assignments, **not** transcription correctness. Rates are independent draws, not nested edits. Insertions/deletions are not implemented: their unmatched-word and boundary-scoring semantics need a separate alignment protocol, and the nonempty full-coverage solver cannot represent gaps.

All methods receive only line ink widths and the flat candidate transcript (or its reference-font width measurements):

* `equal_words` partitions into equally sized word-count intervals, ignoring widths.
* `characters` uses the same width DP with per-word letter counts and one unit per intervening space.
* `rendered_width` uses reference-font word advances and reference space width, measured at 40 px, without source font, source scale, or boundaries. Reference advances are not source/GT advances.

For `L` lines and `N` words, exactly `N-L` spaces lie within spans. Thus the single global scale is `sum(observed ink widths) / (sum(reference advances) + (N-L)*reference space)`; it uses no unknown line boundaries. The deterministic monotone DP chooses nonempty contiguous spans covering the entire transcript to minimize the sum of squared `(observed - scaled predicted) / observed` residuals. Total scale is approximate because observed ink extents exclude outer glyph side bearings. It does not use true line word counts, source font/scale, or spans. A short final line and variable wrapping challenge equal splitting. Strictly ordered, complete cutouts and transcript are assumed; no skips or confidence/abstention are supported.

Exact span accuracy is correct whole-line intervals / lines; exact boundary accuracy is exact internal end positions / internal boundaries; mean absolute boundary displacement is total absolute difference in word indices / internal boundaries; word-to-cutout accuracy is the fraction of candidate positions assigned to their true line. These are micro-aggregated across pages, with raw numerators and denominators retained. Repeated words are distinct positions. A single-line page has no internal boundaries. Examine per-page results and PNGs; small samples and different corruptions can produce non-monotonic trends by chance.

## Visual experiment

The separate untrained experiment compares the three paired controls with two dense visual DTW methods. It needs NumPy and SciPy in addition to the control dependencies.

```sh
.venv/bin/python -m unittest alignheb.test_control alignheb.test_visual
.venv/bin/python -m alignheb.visual --pages 2 --seed 42 --output /tmp/alignheb-visual-smoke.json
.venv/bin/python -m alignheb.visual --pages 100 --seed 42 --output /tmp/alignheb-visual-100.json
```

By default both wrapping factors (1 and 2.5) and substitution rates (0, 0.1, 0.2, 0.3) run on the same seeded pages as the control. Override with `--factors 1 2.5` and `--rates 0 0.2`, respectively. The compact JSON contains aggregate micro-counts and metrics plus per-page words, spans, predictions and counts; it does not embed images. Outputs may be overwritten. Use `alignheb.visual.experiment_page(seed, page_index, line_width_factor, rate)` for a JSON-serializable inspectable page including data-URL PNGs and local-cost matrices; see `experiment-schema.md`.

Each line is cropped to observed ink and scaled isotropically to 24 px ink height, then features are extracted independently before concatenation, avoiding fake cross-seam context. Reference text is the edited transcript rendered in the paired different writer; word intervals are measured in that reference only. Four vertical ink bins and four unsigned gradient orientation bins are locally averaged and sampled in RTL order (glyph pixels are not mirrored). `projection_dtw` uses the ink bins; `gradient_dtw` combines both. A global size-ratio normalization precedes banded monotone DTW using diagonal, 1:2 and 2:1 transitions, a 30% diagonal band and a small stretch penalty. Source seams project through the resulting path; a separate monotonic DP snaps them to reference word gaps while ensuring each line has at least one word. Ground-truth spans and the source font, word lengths and hidden breaks are not solver inputs. Both visual variants use the same fixed parameters across all conditions; no learning or fitting occurs.

These DTW methods lack explicit edit or skip states and a width prior. Ink-height normalization is sensitive to ascenders and descenders; line-end gaps are absent from the source strip but present in the reference. Real cutouts, mixed direction text, noise, insertion/deletion, uncertainty and missed or reordered lines remain untested. Local cost heatmaps display costs before path optimization; a favorable path is not itself evidence of correct boundaries.
