"""Compare local features and alignment paths on paired Hebrew strips."""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import uniform_filter1d

from alignheb import control


def png_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_reference(words, font_id):
    """Render logical words RTL, returning their pixel intervals from the right."""
    font = control.load_font(font_id, 40)
    advances, space = control.measure_reference(words, font_id)
    width = math.ceil(sum(advances) + space * (len(words) - 1)) + 20
    image = Image.new("L", (width, 120), 255)
    draw = ImageDraw.Draw(image)
    x = width - 10
    intervals = []
    for word, advance in zip(words, advances):
        right = x
        x -= advance
        draw.text((round(x), 4), control.visual_word(word), font=font, fill=0)
        intervals.append(((width - right) / width, (width - x) / width))
        x -= space
    return image, intervals


def _normalize(image):
    """Trim observed whitespace and isotropically normalize tight ink height."""
    bbox = ImageOps.invert(image.convert("L")).getbbox()
    if bbox is None:
        raise ValueError("Empty ink image")
    crop = image.crop(bbox)
    height = 24
    width = max(1, round(crop.width * height / crop.height))
    return crop.resize((width, height), Image.Resampling.BILINEAR), bbox


def features(image, stride=5):
    """RTL samples of vertical ink projections and unsigned gradient bins."""
    ink = 1.0 - np.asarray(image.convert("L"), dtype=np.float32) / 255
    gy, gx = np.gradient(ink)
    mag = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    cols = []
    for band in np.array_split(ink, 4, axis=0):
        cols.append(band.mean(axis=0))
    for k in range(4):
        weight = np.maximum(0, 1 - np.abs(((angle - (k + .5) * np.pi / 4 + np.pi / 2) % np.pi) - np.pi / 2) / (np.pi / 4))
        cols.append((mag * weight).mean(axis=0))
    a = np.stack(cols, axis=1)
    a = uniform_filter1d(a, size=7, axis=0, mode="nearest")
    # Reverse the sequence only, never the pixels or gradient orientations.
    return a[::-1][::stride].copy()


def dtw(source, reference, gradient=False):
    """Global monotone DTW, banded and bounded to local slopes [1/2, 2]."""
    a = source if gradient else source[:, :4]
    b = reference if gradient else reference[:, :4]
    if gradient:
        a = a * np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.float32)
        b = b * np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.float32)
    return descriptor_dtw(a, b)


def _equalized_indices(n, m):
    length = max(n, m)
    ai = np.minimum((np.arange(length) * n / length).astype(int), n - 1)
    bi = np.minimum((np.arange(length) * m / length).astype(int), m - 1)
    return ai, bi


def gap_cost(cost):
    """Equalize a rectangular cost matrix as in descriptor_dtw."""
    cost = np.asarray(cost)
    if cost.ndim != 2 or not all(cost.shape):
        raise ValueError("cost must be a nonempty rectangular matrix")
    ai, bi = _equalized_indices(*cost.shape)
    return cost[np.ix_(ai, bi)]


def descriptor_dtw(a, b):
    # Normalize the global length ratio before bounding local stretch.
    ai, bi = _equalized_indices(len(a), len(b))
    length = len(ai)
    a, b = a[ai], b[bi]
    cost = np.maximum(0, ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T) / a.shape[1])
    # Wavefront vectorization computes independent anti-diagonal cells at once.
    d = np.full((length + 1, length + 1), np.inf, np.float32)
    d[0, 0] = 0
    parent = np.zeros((length + 1, length + 1), np.uint8)
    band = max(4, math.ceil(length * .3))
    for diag in range(2, 2 * length + 1):
        i = np.arange(max(1, diag - length), min(length, diag - 1) + 1)
        j = diag - i
        keep = np.abs(i - j) <= band
        i, j = i[keep], j[keep]
        options = np.stack((d[i-1, j-1], d[np.maximum(0, i-1), np.maximum(0, j-2)] + .02,
                            d[np.maximum(0, i-2), np.maximum(0, j-1)] + .02))
        options[1, j < 2] = np.inf
        options[2, i < 2] = np.inf
        choice = np.argmin(options, axis=0)
        d[i, j] = options[choice, np.arange(len(i))] + cost[i-1, j-1]
        parent[i, j] = choice
    i = j = length
    path = []
    while i > 0 and j > 0:
        path.append(((j - .5) / length, (i - .5) / length))
        choice = parent[i, j]
        i -= 2 if choice == 2 else 1
        j -= 2 if choice == 1 else 1
    path.reverse()
    return cost, path


def project_seams(path, seams, edges):
    """Project seam coordinates and choose ordered, nonempty word spans."""
    n, m = len(edges) - 1, len(seams) + 1
    if n < m:
        raise ValueError("Need at least one word per line")
    p = np.asarray(path)
    targets = [float(np.interp(s, p[:, 1], p[:, 0])) for s in seams]
    # Globally enforce strict word-boundary order; deterministic ties use earlier.
    dp = np.full((m, n + 1), np.inf)
    dp[0, 0] = 0
    parents = np.full((m, n + 1), -1, int)
    for k, target in enumerate(targets, 1):
        for j in range(k, n - (m-k) + 1):
            prev = np.argmin(dp[k-1, :j])
            dp[k, j] = dp[k-1, prev] + (edges[j] - target) ** 2
            parents[k, j] = prev
    boundaries = [n]
    end = int(np.argmin(dp[m-1])) if m > 1 else 0
    for k in range(m-1, 0, -1):
        boundaries.append(end)
        end = int(parents[k, end])
    boundaries.append(0)
    boundaries.reverse()
    return [list(x) for x in zip(boundaries, boundaries[1:])]


def cap_spaces(image, limit=18):
    """Diagnostic only: cap unusually long blank runs in 24px-high source ink."""
    pixels = np.asarray(image)
    blank = pixels.min(axis=0) > 223
    keep = np.ones(image.width, bool)
    for a, b in np.flatnonzero(np.diff(np.r_[False, blank, False])).reshape(-1, 2):
        keep[a+limit:b] = False
    return Image.fromarray(pixels[:, keep])


def _solve(images, reference, intervals, widths, transcript, reference_id, display, *, cap=False, jepa=None):
    normalized = [_normalize(im)[0] for im in images]
    # Descriptors are extracted independently, so windows cannot cross seams.
    parts = [features(im) for im in normalized]
    source = np.concatenate(parts)
    seams = (np.cumsum([len(x) for x in parts])[:-1] / len(source)).tolist()
    ref, bbox = _normalize(reference)
    rf = features(ref)
    # Word edge positions are midpoints of spaces in reference reading order.
    # Transform original pixel coordinates into the cropped feature coordinate system.
    right, crop_width = bbox[2], bbox[2] - bbox[0]
    positions = [(reference.width * ((intervals[i-1][1] + intervals[i][0]) / 2)) for i in range(1, len(intervals))]
    edges = [0.] + [min(1., max(0., (p - (reference.width - right)) / crop_width)) for p in positions] + [1.]
    advances, space = control.measure_reference(transcript, reference_id)
    predictions = {
        "equal_words": control.equal_partition(len(transcript), len(images)),
        "characters": control.partition(widths, list(map(len, transcript)), 1),
        "rendered_width": control.partition(widths, advances, space),
    }
    details = {}
    if display:
        details["_features"] = {
            "source": source.tolist(), "reference": rf.tolist(),
            "source_positions": ((np.arange(len(source)) + .5) / len(source)).tolist(),
            "reference_positions": ((np.arange(len(rf)) + .5) / len(rf)).tolist(),
            "channels": ["ink_top", "ink_upper", "ink_lower", "ink_bottom",
                         "gradient_0", "gradient_1", "gradient_2", "gradient_3"],
        }
    def closeup(cost, source_seams, spans, metric, capped, diagnostic=False):
        size = len(cost)
        bounds = [0., *source_seams, 1.]
        closeups = []
        max_cost = 2. if metric == "cosine" else max(float(cost.max()), 1e-12)
        for i in range(len(images)):
            left = edges[spans[max(0, i - 1)][0]]
            right = edges[spans[min(len(images) - 1, i + 1)][1]]
            x0, x1 = max(0, int(left * size)), min(size, math.ceil(right * size))
            y0, y1 = max(0, int(bounds[i] * size)), min(size, math.ceil(bounds[i + 1] * size))
            cells = np.rint(np.clip(cost[y0:y1, x0:x1] / max_cost, 0, 1) * 65535).astype("<u2")
            closeups.append(dict(x0=x0, x1=x1, y0=y0, y1=y1,
                                 cost_u16=base64.b64encode(cells.tobytes()).decode("ascii")))
        return dict(size=size, reference_bbox=list(bbox), lines=closeups,
                    capped_source=capped, metric=metric, cost_scale=max_cost,
                    diagnostic=diagnostic)
    def record(name, solution, source_seams, spans=None, *, metric="mse", capped=False):
        cost, path = solution
        predictions[name] = project_seams(path, source_seams, edges) if spans is None else spans
        if display:
            # Contrast is per matrix and does not alter solver costs.
            scale = max(float(np.percentile(cost, 99)), 1e-8)
            pixels = np.uint8(np.clip(cost / scale, 0, 1) * 255)
            heatmap = Image.fromarray(pixels, "L")
            heatmap.thumbnail((900, 900), Image.Resampling.BILINEAR)
            details[name] = {"heatmap_png": png_url(heatmap), "path": [list(p) for p in path],
                             "nearest": cost.argmin(axis=1).tolist(),
                             "seams": source_seams, "word_edges": edges,
                             "closeup": closeup(cost, source_seams, predictions[name], metric, capped)}
    for name, gradient in (("projection_dtw", False), ("gradient_dtw", True)):
        solution = dtw(source, rf, gradient)
        record(name, solution, seams)
        if display and name == "projection_dtw":
            for baseline in ("equal_words", "characters", "rendered_width"):
                details[baseline] = {
                    "seams": seams, "word_edges": edges,
                    "closeup": closeup(solution[0], seams, predictions[baseline],
                                       "mse", False, diagnostic=True),
                }
    if Path(__file__).with_name("paired.pt").is_file():
        from alignheb.encoder import describe
        from alignheb import matching
        learned = [describe(cap_spaces(im) if cap else im) for im in normalized]
        frames = np.concatenate(learned)
        cuts = (np.cumsum([len(x) for x in learned])[:-1] / len(frames)).tolist()
        solution = descriptor_dtw(frames, describe(ref))
        record("paired_dtw", solution, cuts, capped=cap)
        for name, dtw_steps in (("paired_gap", False), ("paired_hybrid", True)):
            predictions[name], path = matching.align(solution[0], cuts, edges, dtw_steps=dtw_steps)
            if display:
                record(name, (solution[0], path), cuts, predictions[name], capped=cap)
    checkpoint = Path(__file__).parent / ".jepa" / "long" / "jepa-731-25000.pt"
    if jepa if jepa is not None else display and checkpoint.is_file():
        from alignheb import jepa_align, matching
        for name, options in (("jepa_gap", {}), ("jepa_pool_gap", {"height": 96, "pooling": "mean"})):
            raw_cost, cuts = jepa_align.solve(images, reference, edges, cap=cap, **options)
            cost = gap_cost(raw_cost)
            spans, path = matching.align(cost, cuts, edges)
            record(name, (cost, path), cuts, spans, metric="cosine", capped=cap)
    return predictions, details


def _page(seed, page_index, line_width_factor, rate, display, pairing="random", mode="substitute"):
    if page_index < 0 or not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError("Invalid page index or substitution rate")
    fonts = control.eligible_fonts()
    if len(fonts) < 2:
        raise RuntimeError("Need two distinct handwriting writers")
    page_seed = seed + page_index * 1009
    rng = random.Random(page_seed)
    source, reference = rng.sample(fonts, 2)
    if pairing in ("same", "held"):
        from alignheb.encoder import split_fonts
        held = split_fonts()[1]
        source = held[page_index % len(held)]
        reference = source if pairing == "same" else held[(page_index+1) % len(held)]
    elif pairing != "random":
        raise ValueError("Unknown font pairing")
    words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
    page = control.synthesize(rng, source["id"], words, line_width_factor=line_width_factor, return_images=True)
    edit_info = {}
    if mode == "substitute":
        transcript, changed = control.corrupt(words, rate, random.Random(page_seed + 100000 + int(rate * 100)))
        def score(spans):
            return control.score(spans, page["gt_spans"])
    else:
        from alignheb import stress
        edit_info = stress.edit(words, page["gt_spans"], mode, page_seed + 200000)
        transcript, changed = edit_info["transcript"], []
        def score(spans):
            return stress.score(spans, page["gt_spans"], edit_info["origins"])
    ref_image, intervals = render_reference(transcript, reference["id"])
    predictions, details = _solve(page["images"], ref_image, intervals, page["widths"], transcript, reference["id"], display)
    results = {k: {"spans": spans, "counts": score(spans), **details.get(k, {})}
               for k, spans in predictions.items()}
    result = {"seed": seed, "page_index": page_index, "line_width_factor": line_width_factor, "rate": rate, "pairing": pairing,
              "source_font": source["path"], "reference_font": reference["path"], "words": words,
              "transcript": transcript, "changed_indices": changed, "gt_spans": page["gt_spans"],
              "results": results, "mode": mode, **edit_info}
    if display:
        result.update(lines=[{"png": png_url(im), "width": w} for im, w in zip(page["images"], page["widths"])],
                      reference_png=png_url(ref_image), word_ranges=[list(x) for x in intervals],
                      features=details["_features"])
    else:
        result["widths"] = page["widths"]
    return result


def experiment_page(seed: int, page_index: int, line_width_factor: float, rate: float,
                    pairing="random", mode="substitute") -> dict:
    return _page(seed, page_index, line_width_factor, rate, True, pairing, mode)


def run(pages, seed, factors, rates):
    if pages < 1:
        raise ValueError("pages must be positive")
    records, totals = [], {}
    for factor in factors:
        for index in range(pages):
            for rate in rates:
                page = _page(seed, index, factor, rate, False)
                records.append(page)
                for method, result in page["results"].items():
                    key = f"{factor:g}/{rate:.1f}/{method}"
                    counts = totals.setdefault(key, {k: 0 for k in result["counts"]})
                    for k, v in result["counts"].items():
                        counts[k] += v
    summary = {}
    for key, c in totals.items():
        summary[key] = {"counts": c, "exact_span_accuracy": c["exact_spans"] / c["lines"],
                        "exact_boundary_accuracy": c["exact_boundaries"] / c["boundaries"] if c["boundaries"] else None,
                        "mean_boundary_displacement": c["boundary_abs_error_sum"] / c["boundaries"] if c["boundaries"] else None,
                        "word_to_cutout_accuracy": c["correct_words"] / c["words"]}
    return {"config": {"pages": pages, "seed": seed, "factors": factors, "rates": rates},
            "summary": summary, "pages": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--factors", type=float, nargs="+", default=[1., 2.5])
    p.add_argument("--rates", type=float, nargs="+", default=[0., .1, .2, .3])
    p.add_argument("--output", type=Path, default=Path("alignheb-visual-report.json"))
    args = p.parse_args()
    report = run(args.pages, args.seed, args.factors, args.rates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
