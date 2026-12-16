# CASIA handwriting explorer

A small local viewer for one official CASIA writer, with matching isolated characters and five matching pages (browsed line by line). Python 3.9+ is the only server dependency; the browser loads Alpine.js 3 from jsDelivr (internet required).

```bash
uv run python server.py
```

Open http://127.0.0.1:8000. Use `--port 8001` to change the port. Search/select characters, choose pages and lines, and replay or scrub strokes. Dashed orange connectors indicate inferred pen-up travel between strokes; only pen-down points are recorded, not the intervening path. Stop with Ctrl-C.

## Data and matching

The four files in `data/` are individually extracted members of the official CASIA archives, using HTTP byte ranges (not full ZIP downloads): `1241-f.gnt` from Gnt1.1Test, `1241.pot` from Pot1.1Test, and `1241-P16` through `1241-P20` in `.dgrl` / `.wptt` from HWDB2.1Test / WPTT2.1-Test. The archive URLs are linked from [CASIA downloads](https://nlpr.ia.ac.cn/databases/handwriting/Download.html); see the [offline](https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html), [online](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html), and [conditions of use](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html) pages. Respect CASIA's conditions for the data.

Character pairs have the same writer and GB label, with exactly one occurrence of that label in each file. Duplicates and invalid labels are excluded: we cannot determine which repeated example corresponds. Page identity is taken from the writer/page filenames; line pairs must also have a unique, exact decoded transcript in both files. Segmentation and annotations can differ; unmatched lines are excluded. This is identity/transcript matching, **not** geometric registration or a verified stroke-to-pixel mapping. The page is presented one line at a time, not reconstructed. The dataset counts differ between modalities and these five pages and one writer is not representative of every record.

Run tests with `uv run python -m unittest -v`. The server binds to localhost and loads these particular files on startup; it is not a general-purpose dataset import interface.

## Hebrew font-to-centerline prototype

This is an independent, paper-inspired approximation of the extraction pipeline in [Wan et al., §2.1 and Appendix B](https://arxiv.org/html/2511.00076v1). We could not locate the authors' extraction source. It renders isolated glyphs, thresholds the raster, skeletonizes it with scikit-image (`method='lee'` by default), prunes short leaf spurs, builds a pixel graph, merges smoothly aligned branches across junctions into multi-segment **strokes**, and recursively fits connected cubic Bézier curves to each stroke. It is **not an exact reproduction**: the paper leaves merging/fitting details unspecified. This implementation uses a diagonal shortcut suppression rule, distance-transform-aware tangent estimation across junctions, and sampled bidirectional curve error checks. It does not train the paper's VLM.

The interactive lab reads the supplied `hebrew-fonts.zip` directly without extracting it. Start it with `uv run python -m hebrew_bezier.viewer`, then open http://127.0.0.1:8001. Select a font and Hebrew letter, choose the skeleton method (`lee` by default to avoid flat-cap split ends, or legacy `zhang`), tune spur pruning (relative to local stroke half-width), junction merge angle (degrees), raster resolution, threshold, simplification and fit tolerance, and overlay the skeleton or raster and control points. The browser requires internet access for Alpine.js. The earlier static `hebrew_bezier/example_checked/` is from the old fitter and can contain severe artifacts; generate a new dataset to use the corrected fitter.

Generate a fresh dataset from a font you have rights to use (output must not already exist):

```bash
uv sync
uv run python hebrew_bezier/generate.py --font '/System/Library/Fonts/Supplemental/Arial.ttf' --output hebrew_bezier/my_dataset
```

Use `--font /path/to/font.ttf` on other systems, `--characters 'אבגד'` to limit glyphs, `--skeleton-method lee|zhang`, `--prune-ratio`, and `--merge-angle` to control skeletonization, spur removal, and tangent-based stroke merging, and `--size`, `--epsilon`, and `--tolerance` to change the raster size and pixel-unit fitting thresholds. Each output includes PNG images and skeletons, SVG curve previews, `samples.jsonl` (normalized cubic control points in image coordinates: x right, y down), `manifest.json` (including font hash and skipped glyphs), and an HTML contact sheet. Font cmap support is checked; unsupported glyphs are skipped rather than silently rendering tofu. SVG colors distinguish graph paths only.

**Limitations:** these paths are derived from pixels, may contain spurs or ambiguous junctions, and are not verified human strokes. Path ordering and direction are arbitrary; no pen-up/down timing or stroke-width reconstruction is supplied. It handles isolated Hebrew characters, not shaped right-to-left text or niqqud. Glyph centering and resize are prototype choices, not specified paper settings. Fits are checked against sampled points on both the curve and the original skeleton pixels; this is an approximate sampled distance check, not a continuous geometric guarantee. No model is trained or evaluated here.

Test with:

```bash
uv run python -m unittest -v hebrew_bezier.test_generate test_viewer ink_sep.test_synth ink_sep.test_model_and_train
```

## Learned perceptual ink-separation (`InkSep-UNet`): Training, Architecture & Synth Lab

Architecture and synthetic training harness design live in `ink_sep/ARCHITECTURE_AND_HARNESS.md`.

### Start a detached training run (per-run folder under `ink_sep/runs/<run_id>/`)

```bash
uv run python -m ink_sep.train --run-name canary_01 --steps 1500 --batch-size 8
```

Training runs in its own independent process and writes `config.json`, atomic `status.json`, `metrics.jsonl`, checkpoints (`checkpoints/latest.pt`, `checkpoints/best.pt`), and periodic visual learning snapshots (`snapshots/step_XXXXXX/` on synthetic probes, real `0_p1.jpg` crops + full page, and Spatial Attention Gate `AG-0..AG-3` maps).

### Start the viewer (read-only monitor — can be started/stopped anytime without affecting training)

```bash
uv run python -m ink_sep.viewer
```

Open http://127.0.0.1:8002 (`--port` to change the port, `--runs-dir /path/to/runs` to monitor another folder, or type any run folder path directly in the UI):
- **Training Monitor:** live run selector, loss & quality/FPR charts, short explanations + formulas next to every loss component and evaluation metric, and a visual snapshot timeline scrubber/timelapse (`Play`, `Compare Steps`, and `Attention Gates AG-0..3`) on both synthetic probes and real `0_p1.jpg`.
- **Model Architecture:** interactive U-Net diagram of `InkSep-UNet` (`ink_sep/model.py`) — click any module to inspect live input/output shapes (switchable between `256×256`, `384×384`, `512×512`, and `768×1024`), parameter count, role, internal operations, and design rationale.
- **Synth & Feedback Lab:** sample controlled synthetic patches, toggle GT ink (`α_gt`), centerline (`S_skel`), and distractor (`M`) overlays (`Space`/`G`, `S`, `D`, `N` shortcuts), compare against `0_p1.jpg` crops, and save bounding-box + text feedback to `ink_sep/feedback/`.
