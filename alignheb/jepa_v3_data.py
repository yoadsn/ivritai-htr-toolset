"""Baseline rectification of v2 ink strips without reading transcription.

PAGE baselines are mapped through the v2 polygon bbox, rounded resize and
vertical centering. For cache strips the resize is inferred from their width,
so rounding can introduce a subpixel mapping error. Baselines are flattened
by vertical shear (not rotation); their endpoint heights are extrapolated
constantly to preserve all columns. Ink-mass statistics estimate the body top,
not a glyph measurement. Ruling and sparse text can bias that estimate.

The full nonzero envelope is retained using piecewise vertical scaling around
the body top and baseline. This can distort unusual ascenders or descenders;
skewed envelopes necessarily leave paper at some column edges. No horizontal
padding or cropping is introduced. Missing or degenerate PAGE data falls back
to the v2 8/92 percent ink-mass body estimate, without deskewing.
"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy import ndimage

from .jepa_v2_data import SAMPLES

HEIGHT = 96


@lru_cache(maxsize=32)
def _page_geometry(page):
    """Read just PAGE geometry, never text."""
    if Path(page).name != page:
        return {}
    try:
        root = ET.parse(SAMPLES / (page + ".xml")).getroot()
        page_node = root.find("{*}Page")
        image_w = int(page_node.get("imageWidth"))
        image_h = int(page_node.get("imageHeight"))
        lines = {}
        for line in page_node.findall(".//{*}TextLine"):
            coords, baseline = line.find("{*}Coords"), line.find("{*}Baseline")
            if coords is None or baseline is None:
                continue
            def points(node):
                return np.array([tuple(map(float, p.split(",")))
                                 for p in node.get("points", "").split()])
            try:
                poly, base = points(coords), points(baseline)
                if poly.ndim == 2 and poly.shape[0] >= 3 and poly.shape[1] == 2:
                    lines[line.get("id")] = (poly, base, image_w, image_h)
            except (ValueError, TypeError):
                continue
        return lines
    except (OSError, ET.ParseError, ValueError, AttributeError, TypeError):
        return {}


def _baseline(page, line_id, shape):
    if page is None or line_id is None:
        return None
    entry = _page_geometry(str(page)).get(line_id)
    if entry is None:
        return None
    poly, pts, image_w, image_h = entry
    if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2
            or not np.isfinite(pts).all() or not np.isfinite(poly).all()):
        return None
    x0 = max(0, int(np.floor(poly[:, 0].min())))
    y0 = max(0, int(np.floor(poly[:, 1].min())))
    x1 = min(image_w, int(np.ceil(poly[:, 0].max())) + 1)
    y1 = min(image_h, int(np.ceil(poly[:, 1].max())) + 1)
    raw_w, raw_h = x1 - x0, y1 - y0
    if raw_w <= 0 or raw_h <= 0:
        return None
    h, w = shape
    sx = w / raw_w
    out_h = max(1, min(h, round(raw_h * sx)))
    sy = out_h / raw_h
    top = (h - out_h) // 2
    x = (pts[:, 0] - x0 + .5) * sx - .5
    y = (pts[:, 1] - y0 + .5) * sy - .5 + top
    order = np.argsort(x)
    x, y = x[order], y[order]
    x, unique = np.unique(x, return_index=True)
    y = y[unique]
    if len(x) < 2 or x[-1] - x[0] < 1 or np.any(y < -h) or np.any(y > 2 * h):
        return None
    return np.interp(np.arange(w), x, y)


def normalize(strip, page=None, line_id=None):
    """Return (96 x W float32 ink, JSON-safe geometry).

    Inputs are finite H x W ink values in [0, 1]. ``page`` is a Sinai PAGE
    filename stem and ``line_id`` its TextLine ID. Metadata baseline/body_top
    are output pixel rows, and baseline_source is ``page`` or ``fallback``.
    ``scale_x`` maps input x distances to output x distances; pixel centers
    map as ``(x + .5) * scale_x - .5``. Blank strips use default landmarks.
    """
    a = np.asarray(strip)
    if a.ndim != 2 or not all(a.shape):
        raise ValueError("strip must be a nonempty HxW array")
    if not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError("strip must contain finite numeric ink values")
    if np.any(a < 0) or np.any(a > 1):
        raise ValueError("ink values must be in [0, 1]")
    a = a.astype(np.float32, copy=False)
    h, w = a.shape
    rows, cols = np.nonzero(a)
    if not len(rows):
        width = max(1, round(w * HEIGHT / h))
        return np.zeros((HEIGHT, width), np.float32), {
            "baseline": 71.0, "body_top": 24.0, "scale_x": width / w,
            "baseline_source": "fallback"}

    base = _baseline(page, line_id, a.shape)
    source = "page" if base is not None else "fallback"
    weights = a.sum(axis=1, dtype=np.float64)
    cumulative = np.cumsum(weights)
    if base is None:
        b = float(np.searchsorted(cumulative, cumulative[-1] * .92))
        base = np.full(w, b)
    # Histogram ink by its vertical distance from the local baseline.
    offsets = rows.astype(np.float64) - base[cols]
    top, bottom = float(offsets.min()), float(offsets.max())
    bins = np.arange(np.floor(top) - 1, np.ceil(bottom) + 2)
    hist, edges = np.histogram(offsets, bins=bins, weights=a[rows, cols])
    cum = np.cumsum(hist)
    body = float(edges[min(np.searchsorted(cum, cum[-1] * .08), len(hist) - 1)])
    # Invalid/degenerate anchors retain an isotropic-like vertical mapping.
    if body >= -1:
        body = min(-1.0, top)
    # Avoid unbounded width on nearly blank/single-pixel input.
    body_scale = min(4.0, 47.0 / max(1.0, -body))
    width = max(1, round(w * body_scale))
    sx = width / w
    x = (np.arange(width, dtype=np.float64) + .5) / sx - .5
    x = np.clip(x, 0, w - 1)
    by = np.interp(x, np.arange(w), base)
    # Anchor real baseline at 71 and body estimate at 24. The support beyond
    # them is compressed or expanded to cover the full input ink envelope.
    top = min(top, body - 1e-3)
    bottom = max(bottom, 1e-3)
    offsets_out = np.interp(np.arange(HEIGHT), [0, 24, 71, 95],
                            [top, body, 0, bottom])
    y = by[None, :] + offsets_out[:, None]
    # LANCZOS provides antialiasing when horizontal body scaling shrinks.
    scaled = np.asarray(Image.fromarray(a, mode="F").resize(
        (width, h), Image.Resampling.LANCZOS), dtype=np.float32)
    result = ndimage.map_coordinates(
        scaled, [y, np.broadcast_to(np.arange(width)[None, :], y.shape)], order=1,
        mode="constant", cval=0, prefilter=False)
    return np.clip(result, 0, 1).astype(np.float32), {
        "baseline": 71.0, "body_top": 24.0, "scale_x": float(sx),
        "baseline_source": source}
