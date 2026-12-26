# AlignHeb experiment page contract

`alignheb.visual.experiment_page(seed, page_index, line_width_factor, rate)` returns a JSON object. The Workbench GET `/api/alignheb/experiment` uses these same parameter names (seed 42, zero-based page_index 0–99, line_width_factor 1 or 2.5, substitution rate 0, 0.1, 0.2 or 0.3).

- `seed`, `page_index`, `line_width_factor`, `rate`: numbers. `source_font`, `reference_font`: display names.
- `words`, `transcript`: arrays of logical strings (original and edited). `changed_indices`: zero-based word indices. `gt_spans`: array of `[start,end)` word ranges, one per line.
- `lines`: array of `{png, width}`; width is observed ink extent in pixels. `reference_png`: edited reference strip. All PNG fields are complete `data:image/png;base64,...` URLs, displayed upright with reading start at right.
- `word_ranges`: `[start,end]` fractions of reference image width from **right** edge per transcript word, increasing in logical order.
- `results`: object keyed by `equal_words`, `characters`, `rendered_width`, `projection_dtw`, `gradient_dtw`. Each contains `spans` and `counts` as in `alignheb.control.score`. Gradient method combines ink and gradient features.
- Both DTW result objects additionally contain `heatmap_png` (local matching costs, dark = low, light = high, path NOT painted), `path` (array of `[x,y]` normalized fractions in [0,1]), `seams` (source y fractions at internal line boundaries), `word_edges` (reference x fractions for N+1 word boundaries including 0 and 1). Heatmap x increases in reference **reading order** left to right, y in source reading order top to bottom. Fractions refer to matrix dimensions, not PNG ink coordinates. Resampling and path decimation allowed for display.

Batch aggregate results are separate from this single-page response.
