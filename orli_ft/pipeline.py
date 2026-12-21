"""Standalone, packageable ORLI inference pipeline (L4/CUDA, MPS, CPU).

Zero dependencies on ``ink_sep``, Kraken, or PyTorch Lightning.
Runs a single unified ``OrliModel`` (baselines + optional ``InkMaskFPNHead``) with
CC-aware Viterbi seam carving (``orli_ft.seam_polygon``) to serve two modes:

1. ``align(image, target_labels)`` — **"donated image + target labels -> aligned labels"**
   Produces ``sample-page-aligned/1.0`` image-space ground truth with curved baselines,
   tight non-overlapping cutout polygons, area-aware spacing, and alignment confidence.

2. ``extract_cutouts(image)`` — **"unlabeled image -> line cutouts"** (no page/areas)
   Produces ``line-cutouts/1.0`` ordered line cutouts (baselines, tight Viterbi polygons,
   and polygon-masked line strips) ready as the basis for line-by-line manual tagging
   or downstream HTR recognition.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import minimum_filter
import torch

from orli_ft.model import OrliModel, pick_device
from orli_ft.seam_polygon import extract_viterbi_polygons

SCHEMA_ALIGNED = "sample-page-aligned/1.0"
SCHEMA_CUTOUTS = "line-cutouts/1.0"


# ---------------------------------------------------------------------------
# Image decoding, rotation, and crop rendering helpers (zero ink_sep deps)
# ---------------------------------------------------------------------------

def load_image(image_input: Image.Image | str | Path | bytes, *, apply_exif: bool = True) -> Image.Image:
    """Load an RGB PIL image from a PIL Image, file path, raw bytes, or base64 data URL."""
    if isinstance(image_input, Image.Image):
        im = image_input
        return im.convert("RGB") if im.mode != "RGB" else im

    if isinstance(image_input, Path):
        im = Image.open(image_input)
    elif isinstance(image_input, bytes):
        im = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, str):
        s = image_input.strip()
        if s.startswith("data:") and "," in s:
            raw = base64.b64decode(s.split(",", 1)[1])
            im = Image.open(io.BytesIO(raw))
        elif len(s) < 512 and Path(s).is_file():
            im = Image.open(Path(s))
        else:
            # Allow raw base64 string without data: prefix
            raw = base64.b64decode(s)
            im = Image.open(io.BytesIO(raw))
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input).__name__}")

    if apply_exif:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
    return im.convert("RGB")


def cw_to_ccw(rot_cw_deg: int) -> int:
    """Convert clockwise rotation degrees {0, 90, 180, 270} to PIL CCW degrees."""
    r = int(rot_cw_deg) % 360
    if r not in (0, 90, 180, 270):
        raise ValueError(f"Expected rotation multiple of 90°, got {rot_cw_deg!r}")
    return (360 - r) % 360


def ccw_to_cw(rot_ccw_deg: int) -> int:
    """Convert PIL counter-clockwise rotation degrees {0, 90, 180, 270} to clockwise degrees."""
    r = int(rot_ccw_deg) % 360
    if r not in (0, 90, 180, 270):
        raise ValueError(f"Expected rotation multiple of 90°, got {rot_ccw_deg!r}")
    return (360 - r) % 360


def apply_rotation(im: Image.Image, rot_deg: int) -> Image.Image:
    """Rotate a PIL image counter-clockwise by ``rot_deg`` in {0, 90, 180, 270} (PIL convention)."""
    r = int(rot_deg) % 360
    if r == 90:
        return im.transpose(Image.Transpose.ROTATE_90)
    if r == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if r == 270:
        return im.transpose(Image.Transpose.ROTATE_270)
    return im


def build_orientation_metadata(
    *,
    rot_ccw_deg: int,
    source: str,
    input_size: tuple[int, int],
    output_size: tuple[int, int],
    exif_applied: bool,
    orient_pred: dict[str, Any] | None = None,
    model_id: str | None = None,
    ms: float | None = None,
) -> dict[str, Any]:
    """Build explicit orientation correction metadata so consumers can rotate images to match output coords."""
    ccw = int(rot_ccw_deg) % 360
    cw = (360 - ccw) % 360
    return {
        "rot_cw_deg": cw,
        "rot_ccw_deg": ccw,
        "source": str(source),
        "applied_to_output_coords": True,
        "exif_applied": bool(exif_applied),
        "input_size": [int(input_size[0]), int(input_size[1])],
        "output_size": [int(output_size[0]), int(output_size[1])],
        "confidence": float(orient_pred["confidence"]) if orient_pred is not None else None,
        "probs_cw": dict(orient_pred["probs"]) if orient_pred is not None else None,
        "tta_used": str(orient_pred["tta_used"]) if orient_pred is not None else None,
        "is_blank": bool(orient_pred["is_blank"]) if orient_pred is not None else None,
        "ink_fraction": float(orient_pred["ink_fraction"]) if orient_pred is not None else None,
        "model_id": model_id if orient_pred is not None else None,
        "ms": round(float(ms), 1) if ms is not None else None,
    }


def img_to_data_url(im: Image.Image, max_side: int = 960, quality: int = 86) -> str:
    w, h = im.size
    scale = min(1.0, float(max_side) / float(max(w, h, 1)))
    if scale < 1.0:
        im = im.resize(
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_ink_mask_previews(
    im: Image.Image,
    alpha_np: np.ndarray,
    *,
    max_side: int = 1280,
) -> dict[str, str]:
    """Render clean white-background α_ink preview and cyan-tinted photo overlay."""
    ow, oh = im.size
    sc_m = min(1.0, float(max_side) / float(max(ow, oh, 1)))
    mw, mh = max(64, int(round(ow * sc_m))), max(64, int(round(oh * sc_m)))

    inv_u8 = np.clip(np.round((1.0 - alpha_np) * 255.0), 0, 255).astype(np.uint8)
    mask_pil = Image.fromarray(inv_u8, mode="L").resize((mw, mh), Image.Resampling.BILINEAR).convert("RGB")
    ink_mask_url = img_to_data_url(mask_pil, max_side=max_side, quality=88)

    base_rs = np.asarray(im.resize((mw, mh), Image.Resampling.LANCZOS), dtype=np.float32)
    a_rs = (
        np.asarray(
            Image.fromarray(np.clip(np.round(alpha_np * 255.0), 0, 255).astype(np.uint8), mode="L").resize(
                (mw, mh), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    tint = np.array([14.0, 165.0, 233.0], dtype=np.float32)[None, None, :]
    mix_w = np.clip(a_rs * 0.72, 0.0, 0.72)[:, :, None]
    blended = base_rs * (0.92 - 0.10 * (1.0 - a_rs[:, :, None])) * (1.0 - mix_w) + tint * mix_w
    tint_pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    ink_mask_tint_url = img_to_data_url(tint_pil, max_side=max_side, quality=86)
    return {"ink_mask": ink_mask_url, "ink_mask_tint": ink_mask_tint_url}


def crop_line_cutout(
    im: Image.Image,
    ln: dict[str, Any],
    *,
    style: str = "dimmed",
    max_w: int = 900,
    quality: int = 86,
    rim_rgb: tuple[int, int, int] | None = None,
) -> tuple[str, list[int]]:
    """Crop a single line cutout strip using its curved polygon.

    Styles:
      - ``"dimmed"``: outside-polygon area darkened to 22% with colored polygon rim + subtle baseline
        (ideal for QC — clipped ascenders/descenders are immediately visible).
      - ``"clean_white"``: outside-polygon area cleanly masked to local paper tone with zero overlay
        lines (ideal for distraction-free line-by-line manual tagging or HTR recognition).
      - ``"raw_bbox"``: unmasked tight bounding-box crop with subtle polygon outline.

    Returns ``(data_url, crop_bbox_px)``.
    """
    ow, oh = im.size
    poly = np.asarray(ln["polygon_px"], dtype=np.float32)
    if poly.ndim != 2 or poly.shape[0] < 3:
        return "", [0, 0, 0, 0]

    asc_ref = float(ln.get("asc_px") or (0.65 * float(ln.get("line_step_px") or ln.get("area_step_px") or 48.0)))
    pad_x = max(12.0, 0.28 * asc_ref) if style != "clean_white" else max(8.0, 0.14 * asc_ref)
    pad_y = max(10.0, 0.28 * asc_ref) if style != "clean_white" else max(6.0, 0.12 * asc_ref)

    x0 = max(0, int(math.floor(float(poly[:, 0].min()) - pad_x)))
    y0 = max(0, int(math.floor(float(poly[:, 1].min()) - pad_y)))
    x1 = min(ow, int(math.ceil(float(poly[:, 0].max()) + pad_x)))
    y1 = min(oh, int(math.ceil(float(poly[:, 1].max()) + pad_y)))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return "", [x0, y0, x1, y1]

    crop = im.crop((x0, y0, x1, y1)).convert("RGB")
    cw, ch = crop.size
    poly_local = [(float(p[0]) - x0, float(p[1]) - y0) for p in ln["polygon_px"]]

    # 2x supersampled antialiased polygon mask
    mask_2x = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(mask_2x).polygon([(px * 2.0, py * 2.0) for px, py in poly_local], fill=255)
    mask = mask_2x.resize((cw, ch), Image.Resampling.BILINEAR)
    m_in = (np.asarray(mask, dtype=np.float32) / 255.0)[:, :, None]
    arr = np.asarray(crop, dtype=np.float32)

    if rim_rgb is None:
        status = ln.get("status", "detected")
        conf = float(ln.get("confidence") or 0.0)
        if status == "extra_orli":
            r_c, g_c, b_c = (244, 63, 94)
        elif status == "reflowed":
            r_c, g_c, b_c = (59, 130, 246)
        elif status == "matched":
            r_c, g_c, b_c = (16, 185, 129) if conf >= 0.72 else (245, 158, 11)
        else:
            r_c, g_c, b_c = (14, 165, 233)
    else:
        r_c, g_c, b_c = rim_rgb

    if style == "clean_white":
        # Estimate local paper background from upper quartile inside polygon (or fallback near-white)
        inside = arr[m_in[:, :, 0] > 0.5]
        if inside.shape[0] >= 16:
            paper_rgb = np.percentile(inside, 88, axis=0).astype(np.float32)
            paper_rgb = np.clip(paper_rgb, 185.0, 255.0)
        else:
            paper_rgb = np.array([250.0, 249.0, 246.0], dtype=np.float32)
        out_arr = np.clip(arr * m_in + paper_rgb[None, None, :] * (1.0 - m_in), 0.0, 255.0).astype(np.uint8)
        crop = Image.fromarray(out_arr, mode="RGB")
        return img_to_data_url(crop, max_side=max_w, quality=quality), [x0, y0, x1, y1]

    if style == "dimmed":
        veil = np.array([15.0, 23.0, 42.0], dtype=np.float32)[None, None, :]
        dimmed = arr * 0.22 + veil * 0.78
        out_arr = np.clip(arr * m_in + dimmed * (1.0 - m_in), 0.0, 255.0).astype(np.uint8)
        crop = Image.fromarray(out_arr, mode="RGB")

    # Crisp polygon rim + subtle baseline hint for dimmed & raw_bbox styles
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    rim_w = max(2, int(round(ch / 54.0)))
    closed_poly = poly_local + [poly_local[0]]
    dr.line(closed_poly, fill=(r_c, g_c, b_c, 215 if style == "dimmed" else 175), width=rim_w)
    bl_local = [(float(p[0]) - x0, float(p[1]) - y0) for p in ln.get("baseline_px", [])]
    if len(bl_local) >= 2:
        dr.line(bl_local, fill=(r_c, g_c, b_c, 110), width=max(1, int(round(ch / 48.0))))
    crop = Image.alpha_composite(crop.convert("RGBA"), ov).convert("RGB")
    return img_to_data_url(crop, max_side=max_w, quality=quality), [x0, y0, x1, y1]


# ---------------------------------------------------------------------------
# Shared baseline geometry, local spacing (no areas needed), and alignment DP
# ---------------------------------------------------------------------------

def visual_char_width(text: str) -> float:
    """Estimate proportional visual width of a Hebrew/Latin string in character units."""
    total = 0.0
    for ch in text.strip():
        if ch.isspace():
            total += 0.42
        elif ch in ".,;:!?'\"-–—()[]":
            total += 0.38
        elif ch in "יון":
            total += 0.58
        elif ch.isdigit():
            total += 0.80
        else:
            total += 1.00
    return max(0.5, total)


def polyline_arc_length(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(pts[1:] - pts[:-1], axis=-1).sum())


def build_curved_polygon(
    pts: np.ndarray,
    asc_px: float,
    desc_px: float,
    img_w: int,
    img_h: int,
) -> list[list[float]]:
    """Build a crisp 32-point curved polygon hugging an ORLI curved baseline."""
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)
    up_n = np.stack([tang[:, 1], -tang[:, 0]], axis=-1)
    flip = up_n[:, 1] > 0.0
    up_n[flip] = -up_n[flip]

    top = pts + up_n * float(asc_px)
    bot = pts - up_n * float(desc_px)
    poly = np.concatenate([top, bot[::-1]], axis=0)
    poly[:, 0] = np.clip(poly[:, 0], 0.0, float(img_w - 1))
    poly[:, 1] = np.clip(poly[:, 1], 0.0, float(img_h - 1))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in poly]


def estimate_unlabeled_line_steps(
    orli_items: list[dict[str, Any]],
    img_h: int,
    global_step_px: float,
) -> list[float]:
    """Estimate per-line vertical spacing without area/region metadata.

    For each line, inspects horizontally overlapping neighbors above and below so
    inter-paragraph / multi-column / marginalia gaps don't inflate local line heights.
    """
    N = len(orli_items)
    if N == 0:
        return []
    min_step = 0.018 * float(img_h)
    max_step = 0.24 * float(img_h)
    fallback = float(np.clip(global_step_px, min_step, max_step))

    # First pass: collect nearest overlapping vertical neighbor distances
    raw_local: list[float | None] = [None] * N
    all_tight_gaps: list[float] = []

    for i, a in enumerate(orli_items):
        ax0, ax1, ay = a["x_min"], a["x_max"], a["y_med"]
        aw = max(1.0, ax1 - ax0)
        best_up: float | None = None
        best_dn: float | None = None
        for j, b in enumerate(orli_items):
            if i == j:
                continue
            bx0, bx1, by = b["x_min"], b["x_max"], b["y_med"]
            ov = min(ax1, bx1) - max(ax0, bx0)
            bw = max(1.0, bx1 - bx0)
            if ov < 0.22 * min(aw, bw):
                continue
            dy = by - ay
            if dy < -8.0:
                d = -dy
                if best_up is None or d < best_up:
                    best_up = d
            elif dy > 8.0:
                if best_dn is None or dy < best_dn:
                    best_dn = dy
        cands = [d for d in (best_up, best_dn) if d is not None and d <= max_step * 1.45]
        if len(cands) == 2:
            # If one side is an inter-paragraph gap (>1.65x the tighter side), trust the tighter side!
            lo, hi = min(cands), max(cands)
            val = lo if hi > 1.65 * lo else 0.5 * (lo + hi)
            raw_local[i] = val
            all_tight_gaps.append(lo)
        elif len(cands) == 1:
            raw_local[i] = cands[0]
            all_tight_gaps.append(cands[0])

    page_step = (
        float(np.clip(np.percentile(all_tight_gaps, 45), min_step, max_step))
        if all_tight_gaps
        else fallback
    )

    out: list[float] = []
    for i in range(N):
        v = raw_local[i]
        if v is None:
            out.append(page_step)
        elif v > 1.85 * page_step:
            # Isolated heading / standalone line separated by a big gap: blend gently toward page_step
            out.append(float(np.clip(0.35 * v + 0.65 * page_step, min_step, max_step)))
        else:
            out.append(float(np.clip(v, min_step, max_step)))
    return out


def analyze_orli_lines(
    im: Image.Image,
    polylines_px: list[list[list[float]]],
) -> tuple[list[dict[str, Any]], float]:
    """Compute pixel geometry, local line spacing, and foreground ink contrast for each ORLI baseline."""
    if not polylines_px:
        return [], 40.0

    ow, oh = im.size
    scale = min(1.0, 1000.0 / float(max(ow, oh, 1)))
    gw = max(64, int(round(ow * scale)))
    gh = max(64, int(round(oh * scale)))
    gray = np.asarray(im.convert("L").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32)

    items: list[dict[str, Any]] = []
    for j, pl in enumerate(polylines_px):
        pts = np.asarray(pl, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 2:
            continue
        if pts[-1, 0] < pts[0, 0]:
            pts = pts[::-1].copy()
        arc_len = polyline_arc_length(pts)
        dx = float(pts[-1, 0] - pts[0, 0])
        dy = float(pts[-1, 1] - pts[0, 1])
        ang = math.degrees(math.atan2(dy, dx))
        items.append(
            {
                "orli_idx": j,
                "pts": pts,
                "arc_len_px": max(1.0, arc_len),
                "x_min": float(pts[:, 0].min()),
                "x_max": float(pts[:, 0].max()),
                "x_mid": float(np.median(pts[:, 0])),
                "y_med": float(np.median(pts[:, 1])),
                "angle_deg": float(ang),
            }
        )

    if not items:
        return [], 40.0

    ys_sorted = sorted(it["y_med"] for it in items)
    pos_diffs = [ys_sorted[k + 1] - ys_sorted[k] for k in range(len(ys_sorted) - 1) if (ys_sorted[k + 1] - ys_sorted[k]) > 8.0]
    if pos_diffs:
        line_step_px = float(np.percentile(pos_diffs, 40))
    else:
        line_step_px = max(24.0, 0.045 * float(oh))
    line_step_px = float(np.clip(line_step_px, 0.018 * float(oh), 0.24 * float(oh)))

    gray_min = minimum_filter(gray, size=3)
    for it in items:
        pts_s = it["pts"] * scale
        seg_s = np.linalg.norm(pts_s[1:] - pts_s[:-1], axis=-1)
        tot_s = float(seg_s.sum())
        if tot_s > 1e-3:
            cum_s = np.concatenate([[0.0], np.cumsum(seg_s)])
            q_s = np.linspace(0.0, tot_s, 48, dtype=np.float32)
            pts_d = np.stack(
                [np.interp(q_s, cum_s, pts_s[:, 0]), np.interp(q_s, cum_s, pts_s[:, 1])],
                axis=-1,
            ).astype(np.float32)
        else:
            pts_d = pts_s
        tang = np.zeros_like(pts_d)
        tang[1:-1] = pts_d[2:] - pts_d[:-2]
        tang[0] = pts_d[1] - pts_d[0]
        tang[-1] = pts_d[-1] - pts_d[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)
        up_n = np.stack([tang[:, 1], -tang[:, 0]], axis=-1)
        flip = up_n[:, 1] > 0.0
        up_n[flip] = -up_n[flip]

        step_s = max(6.0, line_step_px * scale)
        h_fracs = np.linspace(0.06, 0.78, 13, dtype=np.float32)
        spts = pts_d[:, None, :] + h_fracs[None, :, None] * step_s * up_n[:, None, :]
        sx = np.clip(np.round(spts[:, :, 0]).astype(np.int32), 0, gw - 1)
        sy = np.clip(np.round(spts[:, :, 1]).astype(np.int32), 0, gh - 1)
        vals = gray[sy, sx]
        vals_dark = gray_min[sy, sx]
        bg_p85 = float(np.percentile(vals, 85))
        col_dark = np.maximum(0.0, (bg_p85 - vals_dark) / max(bg_p85, 30.0))
        col_peak = col_dark.max(axis=1)
        contrast = float(np.percentile(col_peak, 75))
        it["ink_contrast"] = round(contrast, 4)
        it["up_n_px"] = up_n
        it["row_peak_contrast"] = col_dark.max(axis=0)

    contrasts = sorted([it["ink_contrast"] for it in items], reverse=True)
    ref_contrast = float(np.median(contrasts[: max(1, (len(contrasts) + 1) // 2)]))
    for it in items:
        it["rel_contrast"] = round(it["ink_contrast"] / max(ref_contrast, 1e-4), 4)

    return items, line_step_px


def extract_target_lines(target_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten canonical sample-page/1.0 target regions -> ordered lines with geometry & metadata."""
    page = target_obj.get("page", {})
    render = target_obj.get("render", {})
    line_step_mm = float(render.get("lineStepMm", 10.0) or 10.0)
    font_mm = float(render.get("fontMm", 7.0) or 7.0)

    regions = sorted(target_obj.get("regions", []), key=lambda r: int(r.get("order", 0)))
    reg_to_area: dict[str, str] = {}
    for area in target_obj.get("areas", []):
        tr_id = area.get("textRegionId")
        if tr_id:
            reg_to_area[str(tr_id)] = str(area.get("id", tr_id))

    out: list[dict[str, Any]] = []
    idx = 0
    for r_i, reg in enumerate(regions):
        phrases = reg.get("phrases", [])
        fmt = phrases[0].get("format", "prose") if phrases else "prose"
        reg_lines = sorted(reg.get("lines", []), key=lambda ln: int(ln.get("order", 0)))
        reg_id = str(reg.get("id", f"region-{r_i+1}"))
        area_id = reg_to_area.get(reg_id, reg_id)
        for l_i, ln in enumerate(reg_lines):
            bl = ln.get("baseline") or [[0.0, 0.0], [10.0, 0.0]]
            poly = ln.get("polygon") or []
            p0, p1 = bl[0], bl[-1]
            len_mm = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            y_base = 0.5 * (float(p0[1]) + float(p1[1]))
            x_mid = 0.5 * (float(p0[0]) + float(p1[0]))
            x_min = min(float(p0[0]), float(p1[0]))
            x_max = max(float(p0[0]), float(p1[0]))
            if poly:
                ys_p = [float(p[1]) for p in poly]
                asc_mm = max(1.5, y_base - min(ys_p))
                desc_mm = max(0.8, max(ys_p) - y_base)
            else:
                asc_mm = 0.72 * font_mm
                desc_mm = 0.24 * font_mm
            text = str(ln.get("text", "")).strip()
            out.append(
                {
                    "idx": idx,
                    "id": str(ln.get("id", f"line-{idx+1}")),
                    "region_id": reg_id,
                    "area_id": area_id,
                    "region_idx": r_i,
                    "line_in_region": l_i,
                    "format": fmt,
                    "text": text,
                    "char_w": visual_char_width(text),
                    "len_mm": max(1.0, len_mm),
                    "x_min_mm": x_min,
                    "x_max_mm": x_max,
                    "x_mid_mm": x_mid,
                    "y_base_mm": y_base,
                    "asc_ratio": float(np.clip(asc_mm / max(line_step_mm, 1.0), 0.35, 0.92)),
                    "desc_ratio": float(np.clip(desc_mm / max(line_step_mm, 1.0), 0.12, 0.42)),
                    "line_step_mm": line_step_mm,
                    "page_w_mm": float(page.get("widthMm", 210.0)),
                    "page_h_mm": float(page.get("heightMm", 297.0)),
                    "base_direction": str(ln.get("baseDirection", "rtl")),
                }
            )
            idx += 1

    if out:
        xs = [t["x_mid_mm"] for t in out]
        ys = [t["y_base_mm"] for t in out]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        mean_l = float(np.mean([t["len_mm"] for t in out]))
        mean_cw = float(np.mean([t["char_w"] for t in out]))
        for i, t in enumerate(out):
            t["rel_len"] = t["len_mm"] / max(mean_l, 1e-3)
            t["rel_cw"] = t["char_w"] / max(mean_cw, 1e-3)
            t["norm_x"] = (t["x_mid_mm"] - x0) / max(x1 - x0, 1.0) if (x1 - x0) > 4.0 else 0.5
            t["norm_y"] = (t["y_base_mm"] - y0) / max(y1 - y0, 1.0) if (y1 - y0) > 4.0 else 0.5
            t["gap_above"] = (t["y_base_mm"] - out[i - 1]["y_base_mm"]) / max(line_step_mm, 1.0) if i > 0 else 1.0
    return out


def dp_1to1_align(
    tgt_lines: list[dict[str, Any]],
    orli_lines: list[dict[str, Any]],
    gap_penalty: float = 0.58,
) -> list[tuple[int | None, int | None, float]]:
    """Monotone Needleman-Wunsch sequence alignment between M target lines and K ORLI lines."""
    M = len(tgt_lines)
    K = len(orli_lines)
    if M == 0 and K == 0:
        return []
    if M == 0:
        return [(None, j, 1.0) for j in range(K)]
    if K == 0:
        return [(i, None, 1.0) for i in range(M)]

    oxs = [o["x_mid"] for o in orli_lines]
    oys = [o["y_med"] for o in orli_lines]
    ox0, ox1 = min(oxs), max(oxs)
    oy0, oy1 = min(oys), max(oys)
    mean_ol = float(np.mean([o["arc_len_px"] for o in orli_lines]))

    o_rel = [o["arc_len_px"] / max(mean_ol, 1.0) for o in orli_lines]
    o_nx = [(o["x_mid"] - ox0) / max(ox1 - ox0, 1.0) if (ox1 - ox0) > 20.0 else 0.5 for o in orli_lines]
    o_ny = [(o["y_med"] - oy0) / max(oy1 - oy0, 1.0) if (oy1 - oy0) > 20.0 else 0.5 for o in orli_lines]

    def pair_cost(i: int, j: int) -> float:
        t = tgt_lines[i]
        len_err = abs(math.log(max(t["rel_len"], 0.1) / max(o_rel[j], 0.1)))
        y_err = abs(t["norm_y"] - o_ny[j])
        x_err = abs(t["norm_x"] - o_nx[j])
        rank_err = abs((i + 0.5) / M - (j + 0.5) / K)
        con_pen = max(0.0, 0.70 - orli_lines[j]["rel_contrast"]) * 0.65
        return 0.44 * len_err + 0.24 * y_err + 0.16 * x_err + 0.16 * rank_err + con_pen

    INF = 1e9
    dp = np.full((M + 1, K + 1), INF, dtype=np.float64)
    bt = np.zeros((M + 1, K + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, M + 1):
        dp[i, 0] = i * gap_penalty
        bt[i, 0] = 2
    for j in range(1, K + 1):
        dp[0, j] = j * gap_penalty
        bt[0, j] = 3

    for i in range(1, M + 1):
        for j in range(1, K + 1):
            c_diag = dp[i - 1, j - 1] + pair_cost(i - 1, j - 1)
            c_up = dp[i - 1, j] + gap_penalty
            c_left = dp[i, j - 1] + gap_penalty
            if c_diag <= c_up and c_diag <= c_left:
                dp[i, j] = c_diag
                bt[i, j] = 1
            elif c_up <= c_left:
                dp[i, j] = c_up
                bt[i, j] = 2
            else:
                dp[i, j] = c_left
                bt[i, j] = 3

    pairs: list[tuple[int | None, int | None, float]] = []
    i, j = M, K
    while i > 0 or j > 0:
        move = int(bt[i, j])
        if move == 1:
            pairs.append((i - 1, j - 1, pair_cost(i - 1, j - 1)))
            i -= 1
            j -= 1
        elif move == 2:
            pairs.append((i - 1, None, gap_penalty))
            i -= 1
        else:
            pairs.append((None, j - 1, gap_penalty))
            j -= 1
    pairs.reverse()
    return pairs


def dp_prose_reflow(
    tgt_lines: list[dict[str, Any]],
    orli_lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Partition the target word stream across K ORLI lines proportional to ORLI pixel arc-lengths."""
    K = len(orli_lines)
    if K == 0 or not tgt_lines:
        return []

    words: list[dict[str, Any]] = []
    for t in tgt_lines:
        toks = [w for w in t["text"].split() if w]
        for wi, tok in enumerate(toks):
            words.append(
                {
                    "word": tok,
                    "w_len": visual_char_width(tok),
                    "tgt_idx": t["idx"],
                    "tgt_id": t["id"],
                    "region_idx": t["region_idx"],
                    "starts_region": (wi == 0 and t["line_in_region"] == 0 and t["region_idx"] > 0),
                }
            )
    W_cnt = len(words)
    if W_cnt < K:
        return []

    pref_w = [0.0] * (W_cnt + 1)
    for idx, wd in enumerate(words):
        pref_w[idx + 1] = pref_w[idx] + wd["w_len"] + (0.42 if idx > 0 else 0.0)
    total_cw = max(pref_w[W_cnt], 1.0)
    orli_lens = [float(o["arc_len_px"]) for o in orli_lines]
    total_px = max(sum(orli_lens), 1.0)
    target_shares = [L / total_px for L in orli_lens]

    INF = 1e12
    dp = np.full((K + 1, W_cnt + 1), INF, dtype=np.float64)
    prev = np.full((K + 1, W_cnt + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0

    for j in range(1, K + 1):
        share_j = target_shares[j - 1]
        for end_w in range(j, W_cnt - (K - j) + 1):
            for start_w in range(j - 1, end_w):
                if dp[j - 1, start_w] >= INF * 0.5:
                    continue
                seg_cw = pref_w[end_w] - pref_w[start_w] - (0.42 if start_w > 0 else 0.0)
                seg_share = max(0.0, seg_cw) / total_cw
                cost = (seg_share - share_j) ** 2
                if any(words[k]["starts_region"] for k in range(start_w + 1, end_w)):
                    cost += 0.04
                cand = dp[j - 1, start_w] + cost
                if cand < dp[j, end_w]:
                    dp[j, end_w] = cand
                    prev[j, end_w] = start_w

    if dp[K, W_cnt] >= INF * 0.5:
        return []

    spans: list[tuple[int, int]] = []
    cur = W_cnt
    for j in range(K, 0, -1):
        st = int(prev[j, cur])
        spans.append((st, cur))
        cur = st
    spans.reverse()

    out: list[dict[str, Any]] = []
    for j, (st, en) in enumerate(spans):
        seg_words = words[st:en]
        text_j = " ".join(w["word"] for w in seg_words)
        out.append(
            {
                "orli_sub_idx": j,
                "text": text_j,
                "char_w": visual_char_width(text_j),
                "target_line_ids": list(dict.fromkeys(w["tgt_id"] for w in seg_words)),
                "target_idxs": list(dict.fromkeys(w["tgt_idx"] for w in seg_words)),
            }
        )
    return out


def _eval_density_stats(pairs_cw_px: list[tuple[float, float]]) -> tuple[float, float]:
    if not pairs_cw_px:
        return 1.0, 0.0
    dens = [cw / max(px, 1.0) for cw, px in pairs_cw_px]
    mean_d = float(np.mean(dens))
    cv = float(np.std(dens) / max(mean_d, 1e-6)) if len(dens) >= 2 else 0.0
    if len(pairs_cw_px) >= 3:
        xs = np.array([p[0] for p in pairs_cw_px], dtype=np.float64)
        ys = np.array([p[1] for p in pairs_cw_px], dtype=np.float64)
        if float(np.std(xs)) > 1e-6 and float(np.std(ys)) > 1e-6:
            corr = float(np.corrcoef(xs, ys)[0, 1])
        else:
            corr = 1.0
    else:
        corr = max(0.0, 1.0 - cv)
    return cv, corr


def align_predictions_to_target(
    im_use: Image.Image,
    polylines_px: list[list[list[float]]],
    target_obj: dict[str, Any],
    *,
    alpha_np: np.ndarray | None = None,
    mode: str = "auto",
    poly_mode: str = "auto",
    rot_deg: int = 0,
    orientation: dict[str, Any] | None = None,
    model_id: str = "",
    uid: str = "",
) -> dict[str, Any]:
    """Pure alignment & polygon extraction step given ORLI predictions + target JSON."""
    ow, oh = im_use.size
    tgt_lines = extract_target_lines(target_obj)
    fg_orli, global_step_px = analyze_orli_lines(im_use, polylines_px)

    M = len(tgt_lines)
    K = len(fg_orli)

    dp_pairs = dp_1to1_align(tgt_lines, fg_orli)
    dp_cw_px = [
        (tgt_lines[ti]["char_w"], fg_orli[oi]["arc_len_px"])
        for ti, oi, _ in dp_pairs
        if ti is not None and oi is not None
    ]
    dp_cv, _ = _eval_density_stats(dp_cw_px)

    all_prose = all(t["format"] == "prose" for t in tgt_lines) if tgt_lines else False
    can_reflow = (K > 0 and M > 0) and (
        mode == "prose_reflow"
        or (mode == "auto" and K != M and all_prose and abs(K - M) <= max(2, int(round(0.45 * M))))
    )
    reflow_res = dp_prose_reflow(tgt_lines, fg_orli) if can_reflow else []
    rf_cw_px = [(r["char_w"], fg_orli[r["orli_sub_idx"]]["arc_len_px"]) for r in reflow_res] if reflow_res else []
    rf_cv, _ = _eval_density_stats(rf_cw_px) if reflow_res else (1.0, 0.0)

    if mode == "prose_reflow" and reflow_res:
        resolved_mode = "prose_reflow"
    elif mode == "index_zip":
        resolved_mode = "index_zip"
    elif mode == "1to1_dp":
        resolved_mode = (
            "exact_1to1"
            if (K == M and all(ti is not None and oi is not None for ti, oi, _ in dp_pairs))
            else "1to1_dp"
        )
    else:
        if K == M and all(ti is not None and oi is not None for ti, oi, _ in dp_pairs):
            resolved_mode = "exact_1to1"
        elif reflow_res and (rf_cv <= max(0.24, dp_cv * 1.15)):
            resolved_mode = "prose_reflow"
        else:
            resolved_mode = "1to1_dp"

    default_asc = float(np.median([t["asc_ratio"] for t in tgt_lines])) if tgt_lines else 0.70
    default_desc = float(np.median([t["desc_ratio"] for t in tgt_lines])) if tgt_lines else 0.24

    raw_specs: list[dict[str, Any]] = []
    unmatched_target_lines: list[dict[str, Any]] = []

    if resolved_mode == "prose_reflow":
        for idx_r, rf in enumerate(reflow_res):
            o_it = fg_orli[rf["orli_sub_idx"]]
            t0 = tgt_lines[rf["target_idxs"][0]] if rf["target_idxs"] else None
            raw_specs.append(
                {
                    "order": idx_r + 1,
                    "o_item": o_it,
                    "text": rf["text"],
                    "char_w": rf["char_w"],
                    "target_ids": rf["target_line_ids"],
                    "asc_r": t0["asc_ratio"] if t0 else default_asc,
                    "desc_r": t0["desc_ratio"] if t0 else default_desc,
                    "match_status": "reflowed",
                    "match_cost": 0.0,
                    "region_id": t0["region_id"] if t0 else "",
                    "area_id": t0["area_id"] if t0 else "",
                    "tgt_len_mm": None,
                }
            )
    elif resolved_mode == "index_zip":
        n_zip = min(M, K)
        for k_i in range(n_zip):
            t = tgt_lines[k_i]
            raw_specs.append(
                {
                    "order": k_i + 1,
                    "o_item": fg_orli[k_i],
                    "text": t["text"],
                    "char_w": t["char_w"],
                    "target_ids": [t["id"]],
                    "asc_r": t["asc_ratio"],
                    "desc_r": t["desc_ratio"],
                    "match_status": "matched",
                    "match_cost": None,
                    "region_id": t["region_id"],
                    "area_id": t["area_id"],
                    "tgt_len_mm": t["len_mm"],
                }
            )
        for k_i in range(n_zip, K):
            raw_specs.append(
                {
                    "order": k_i + 1,
                    "o_item": fg_orli[k_i],
                    "text": "",
                    "char_w": 0.0,
                    "target_ids": [],
                    "asc_r": default_asc,
                    "desc_r": default_desc,
                    "match_status": "extra_orli",
                    "match_cost": None,
                    "region_id": "",
                    "area_id": "",
                    "tgt_len_mm": None,
                }
            )
        for t_i in range(n_zip, M):
            unmatched_target_lines.append(
                {"id": tgt_lines[t_i]["id"], "text": tgt_lines[t_i]["text"], "region_id": tgt_lines[t_i]["region_id"]}
            )
    else:
        ord_c = 0
        for ti, oi, cost in dp_pairs:
            if ti is not None and oi is not None:
                ord_c += 1
                t = tgt_lines[ti]
                raw_specs.append(
                    {
                        "order": ord_c,
                        "o_item": fg_orli[oi],
                        "text": t["text"],
                        "char_w": t["char_w"],
                        "target_ids": [t["id"]],
                        "asc_r": t["asc_ratio"],
                        "desc_r": t["desc_ratio"],
                        "match_status": "matched",
                        "match_cost": cost,
                        "region_id": t["region_id"],
                        "area_id": t["area_id"],
                        "tgt_len_mm": t["len_mm"],
                    }
                )
            elif oi is not None:
                ord_c += 1
                raw_specs.append(
                    {
                        "order": ord_c,
                        "o_item": fg_orli[oi],
                        "text": "",
                        "char_w": 0.0,
                        "target_ids": [],
                        "asc_r": default_asc,
                        "desc_r": default_desc,
                        "match_status": "extra_orli",
                        "match_cost": cost,
                        "region_id": "",
                        "area_id": "",
                        "tgt_len_mm": None,
                    }
                )
            elif ti is not None:
                unmatched_target_lines.append(
                    {"id": tgt_lines[ti]["id"], "text": tgt_lines[ti]["text"], "region_id": tgt_lines[ti]["region_id"]}
                )

    # Per-area vertical line spacing strictly within each area/region
    area_ys: dict[str, list[float]] = {}
    for sp in raw_specs:
        aid = sp["area_id"] or sp["region_id"]
        if aid:
            area_ys.setdefault(aid, []).append(float(sp["o_item"]["y_med"]))

    area_steps_px: dict[str, float] = {}
    all_intra_diffs: list[float] = []
    min_step_px = 0.018 * float(oh)
    max_step_px = 0.24 * float(oh)
    for aid, ys in area_ys.items():
        if len(ys) < 2:
            continue
        ys_s = sorted(ys)
        diffs = [ys_s[k + 1] - ys_s[k] for k in range(len(ys_s) - 1) if (ys_s[k + 1] - ys_s[k]) > 8.0]
        if diffs:
            all_intra_diffs.extend(diffs)
            area_steps_px[aid] = float(np.clip(np.percentile(diffs, 40), min_step_px, max_step_px))

    if all_intra_diffs:
        line_step_px = float(np.clip(np.percentile(all_intra_diffs, 40), min_step_px, max_step_px))
    else:
        line_step_px = global_step_px

    aligned_lines: list[dict[str, Any]] = []
    for sp in raw_specs:
        o_item = sp["o_item"]
        char_w = float(sp["char_w"])
        aid = sp["area_id"] or sp["region_id"]
        area_count = len(area_ys.get(aid, [])) if aid else 0
        eff_step = area_steps_px.get(aid, line_step_px)
        if area_count <= 1 and not all_intra_diffs and char_w >= 3.0:
            est_char_px = o_item["arc_len_px"] / max(char_w, 1.0)
            eff_step = float(np.clip(0.55 * eff_step + 0.45 * (est_char_px * 1.85), 24.0, 0.22 * oh))
        asc_px = float(np.clip(eff_step * float(sp["asc_r"]), 12.0, 0.92 * eff_step))
        desc_px = float(np.clip(eff_step * float(sp["desc_r"]), 5.0, 0.42 * eff_step))
        poly_px = build_curved_polygon(o_item["pts"], asc_px, desc_px, ow, oh)
        bl_px = [[round(float(x), 2), round(float(y), 2)] for x, y in o_item["pts"]]
        pxs = [p[0] for p in poly_px]
        pys = [p[1] for p in poly_px]
        bbox_px = [round(min(pxs), 2), round(min(pys), 2), round(max(pxs), 2), round(max(pys), 2)] if poly_px else [0.0, 0.0, 0.0, 0.0]
        aligned_lines.append(
            {
                "order": int(sp["order"]),
                "orli_idx": int(o_item["orli_idx"]),
                "region_id": sp["region_id"],
                "area_id": sp["area_id"],
                "target_line_ids": sp["target_ids"],
                "text": sp["text"],
                "char_w": round(char_w, 2),
                "target_len_mm": round(float(sp["tgt_len_mm"]), 2) if sp["tgt_len_mm"] is not None else None,
                "arc_len_px": round(float(o_item["arc_len_px"]), 1),
                "chars_per_100px": round(100.0 * char_w / max(float(o_item["arc_len_px"]), 1.0), 3) if sp["text"] else None,
                "area_step_px": round(eff_step, 1),
                "asc_px": round(asc_px, 1),
                "desc_px": round(desc_px, 1),
                "ink_contrast": o_item["ink_contrast"],
                "rel_contrast": o_item["rel_contrast"],
                "angle_deg": round(float(o_item["angle_deg"]), 2),
                "status": sp["match_status"],
                "match_cost": round(float(sp["match_cost"]), 3) if sp["match_cost"] is not None else None,
                "baseline_px": bl_px,
                "polygon_px": poly_px,
                "bbox_px": bbox_px,
                "baseline_norm": [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in bl_px],
                "polygon_norm": [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in poly_px],
            }
        )

    polygon_source = "geometric_area_step"
    viterbi_ms: float | None = None
    if alpha_np is not None and poly_mode != "geometric" and aligned_lines:
        tv0 = time.perf_counter()
        v_res = extract_viterbi_polygons(
            [ln["baseline_px"] for ln in aligned_lines],
            alpha_np,
            (ow, oh),
            line_steps_px=[ln["area_step_px"] for ln in aligned_lines],
        )
        viterbi_ms = round((time.perf_counter() - tv0) * 1000.0, 1)
        for ln, vr in zip(aligned_lines, v_res):
            ln["polygon_px"] = vr["polygon_px"]
            ln["bbox_px"] = vr["bbox_px"]
            ln["polygon_norm"] = [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in vr["polygon_px"]]
        polygon_source = "orli_mask_viterbi"

    matched_only = [ln for ln in aligned_lines if ln["status"] in ("matched", "reflowed") and ln["chars_per_100px"]]
    if matched_only:
        dens_vals = [float(ln["chars_per_100px"]) for ln in matched_only]
        med_d = float(np.median(dens_vals))
        cw_px_final = [(ln["char_w"], ln["arc_len_px"]) for ln in matched_only]
        final_cv, final_corr = _eval_density_stats(cw_px_final)
        for ln in aligned_lines:
            if ln["chars_per_100px"] is not None and med_d > 1e-5:
                ratio_err = abs(math.log(max(ln["chars_per_100px"], 1e-4) / med_d))
                ln["density_err"] = round(ratio_err, 3)
                ln["confidence"] = round(float(np.clip(math.exp(-1.15 * ratio_err), 0.1, 0.99)), 3)
            else:
                ln["density_err"] = None
                ln["confidence"] = 0.0
    else:
        final_cv, final_corr = 1.0, 0.0

    n_matched = len(matched_only)
    cov_tgt = 1.0 if resolved_mode == "prose_reflow" else (n_matched / float(max(M, 1)))
    cov_orli = n_matched / float(max(K, 1))
    coverage = 0.5 * (cov_tgt + cov_orli)
    dens_score = float(np.clip(1.0 - max(0.0, final_cv - 0.08) / 0.45, 0.0, 1.0))
    corr_score = float(np.clip(0.5 + 0.5 * final_corr, 0.0, 1.0))
    overall_conf = round(float(np.clip(0.45 * coverage + 0.35 * dens_score + 0.20 * corr_score, 0.0, 1.0)), 4)

    if overall_conf >= 0.82 and len(unmatched_target_lines) == 0 and sum(1 for l in aligned_lines if l["status"] == "extra_orli") == 0:
        tier = "high"
    elif overall_conf >= 0.65:
        tier = "medium"
    else:
        tier = "review"

    rot_ccw = int(rot_deg) % 360
    rot_cw = (360 - rot_ccw) % 360
    orient_meta = (
        dict(orientation)
        if orientation is not None
        else build_orientation_metadata(
            rot_ccw_deg=rot_ccw,
            source="manual" if rot_ccw != 0 else "none",
            input_size=(oh, ow) if rot_ccw in (90, 270) else (ow, oh),
            output_size=(ow, oh),
            exif_applied=False,
        )
    )

    return {
        "schemaVersion": SCHEMA_ALIGNED,
        "uuid": uid,
        "sample_id": target_obj.get("id", ""),
        "model_key": model_id,
        "page_type": target_obj.get("page", {}).get("type", "note"),
        "rot_deg": rot_ccw,
        "rot_cw_deg": rot_cw,
        "orientation": orient_meta,
        "image_size": [ow, oh],
        "n_regions": len(target_obj.get("regions", [])),
        "n_target_lines": M,
        "n_orli_raw": K,
        "n_orli_fg": K,
        "n_matched": n_matched,
        "n_unmatched_target": len(unmatched_target_lines),
        "mode_requested": mode,
        "mode_resolved": resolved_mode,
        "poly_mode_requested": poly_mode,
        "polygon_source": polygon_source,
        "has_ink_mask": alpha_np is not None,
        "viterbi_ms": viterbi_ms,
        "line_step_px": round(line_step_px, 1),
        "area_steps_px": {k: round(v, 1) for k, v in area_steps_px.items()},
        "metrics": {
            "overall_confidence": overall_conf,
            "tier": tier,
            "coverage": round(coverage, 4),
            "density_cv": round(final_cv, 4),
            "length_corr": round(final_corr, 4),
        },
        "aligned_lines": aligned_lines,
        "unmatched_target_lines": unmatched_target_lines,
    }


def build_unlabeled_cutouts_from_predictions(
    im_use: Image.Image,
    polylines_px: list[list[list[float]]],
    *,
    alpha_np: np.ndarray | None = None,
    eos_reached: bool = True,
    poly_mode: str = "auto",
    rot_deg: int = 0,
    orientation: dict[str, Any] | None = None,
    model_id: str = "",
    include_crops: bool = True,
    crop_style: str = "dimmed",
    crop_max_w: int = 900,
    include_mask_previews: bool = False,
    include_raw_preview: bool = False,
    preview_max_side: int = 1280,
    orli_ms: float | None = None,
    orient_ms: float | None = None,
) -> dict[str, Any]:
    """Build ``line-cutouts/1.0`` output from raw ORLI baselines + α_ink mask (no page/areas)."""
    t_total0 = time.perf_counter()
    ow, oh = im_use.size
    orli_items, global_step_px = analyze_orli_lines(im_use, polylines_px)
    local_steps = estimate_unlabeled_line_steps(orli_items, oh, global_step_px)

    lines: list[dict[str, Any]] = []
    for idx, (o_item, eff_step) in enumerate(zip(orli_items, local_steps)):
        asc_px = float(np.clip(eff_step * 0.72, 12.0, 0.92 * eff_step))
        desc_px = float(np.clip(eff_step * 0.26, 5.0, 0.42 * eff_step))
        poly_px = build_curved_polygon(o_item["pts"], asc_px, desc_px, ow, oh)
        bl_px = [[round(float(x), 2), round(float(y), 2)] for x, y in o_item["pts"]]
        pxs = [p[0] for p in poly_px]
        pys = [p[1] for p in poly_px]
        bbox_px = [round(min(pxs), 2), round(min(pys), 2), round(max(pxs), 2), round(max(pys), 2)] if poly_px else [0.0, 0.0, 0.0, 0.0]
        lines.append(
            {
                "order": idx + 1,
                "line_id": f"line-{idx + 1:03d}",
                "orli_idx": int(o_item["orli_idx"]),
                "text": "",
                "arc_len_px": round(float(o_item["arc_len_px"]), 1),
                "line_step_px": round(float(eff_step), 1),
                "asc_px": round(asc_px, 1),
                "desc_px": round(desc_px, 1),
                "ink_contrast": o_item["ink_contrast"],
                "rel_contrast": o_item["rel_contrast"],
                "angle_deg": round(float(o_item["angle_deg"]), 2),
                "status": "detected",
                "baseline_px": bl_px,
                "polygon_px": poly_px,
                "bbox_px": bbox_px,
                "baseline_norm": [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in bl_px],
                "polygon_norm": [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in poly_px],
            }
        )

    polygon_source = "geometric_local_step"
    viterbi_ms = 0.0
    if alpha_np is not None and poly_mode != "geometric" and lines:
        tv0 = time.perf_counter()
        v_res = extract_viterbi_polygons(
            [ln["baseline_px"] for ln in lines],
            alpha_np,
            (ow, oh),
            line_steps_px=[ln["line_step_px"] for ln in lines],
        )
        viterbi_ms = round((time.perf_counter() - tv0) * 1000.0, 1)
        for ln, vr in zip(lines, v_res):
            ln["polygon_px"] = vr["polygon_px"]
            ln["bbox_px"] = vr["bbox_px"]
            ln["polygon_norm"] = [[round(x / max(ow, 1), 5), round(y / max(oh, 1), 5)] for x, y in vr["polygon_px"]]
        polygon_source = "orli_mask_viterbi"

    crops_ms = 0.0
    if include_crops and lines:
        tc0 = time.perf_counter()
        for ln in lines:
            crop_url, crop_bbox = crop_line_cutout(im_use, ln, style=crop_style, max_w=crop_max_w)
            ln["crop_bbox_px"] = crop_bbox
            ln["crop_url"] = crop_url
        crops_ms = round((time.perf_counter() - tc0) * 1000.0, 1)

    images_out: dict[str, str | None] = {}
    if include_raw_preview:
        images_out["raw"] = img_to_data_url(im_use, max_side=preview_max_side, quality=88)
    if include_mask_previews:
        if alpha_np is not None:
            images_out.update(render_ink_mask_previews(im_use, alpha_np, max_side=preview_max_side))
        else:
            images_out["ink_mask"] = None
            images_out["ink_mask_tint"] = None

    post_ms = round((time.perf_counter() - t_total0) * 1000.0, 1)
    orient_ms_val = round(float(orient_ms), 1) if orient_ms is not None else None
    total_ms = round((orient_ms_val or 0.0) + (orli_ms or 0.0) + post_ms, 1)

    rot_ccw = int(rot_deg) % 360
    rot_cw = (360 - rot_ccw) % 360
    orient_meta = (
        dict(orientation)
        if orientation is not None
        else build_orientation_metadata(
            rot_ccw_deg=rot_ccw,
            source="manual" if rot_ccw != 0 else "none",
            input_size=(oh, ow) if rot_ccw in (90, 270) else (ow, oh),
            output_size=(ow, oh),
            exif_applied=False,
            ms=orient_ms_val,
        )
    )

    res: dict[str, Any] = {
        "schemaVersion": SCHEMA_CUTOUTS,
        "model_id": model_id,
        "rot_deg": rot_ccw,
        "rot_cw_deg": rot_cw,
        "orientation": orient_meta,
        "image_size": [ow, oh],
        "eos_reached": bool(eos_reached),
        "n_lines": len(lines),
        "poly_mode_requested": poly_mode,
        "polygon_source": polygon_source,
        "crop_style": crop_style,
        "has_ink_mask": alpha_np is not None,
        "line_step_px": round(float(np.median(local_steps)), 1) if local_steps else round(global_step_px, 1),
        "timing_ms": {
            "orient": orient_ms_val,
            "orli_and_mask": round(orli_ms, 1) if orli_ms is not None else None,
            "viterbi": viterbi_ms,
            "crops": crops_ms,
            "total": total_ms,
        },
        "lines": lines,
    }
    if images_out:
        res["images"] = images_out
    return res


# ---------------------------------------------------------------------------
# Unified Thread-Safe OrliPipeline (L4/CUDA, MPS, CPU)
# ---------------------------------------------------------------------------

class OrliPipeline:
    """Thread-safe unified inference pipeline for both alignment and unlabeled line cutouts.

    Optionally runs a standalone ``OrientHebModel`` pre-stage before ORLI to rotate
    arbitrarily oriented (0°/90°/180°/270°) pages upright, and emits explicit orientation
    correction metadata (``rot_cw_deg``, ``rot_deg`` / ``rot_ccw_deg``, ``orientation``)
    so downstream consumers can rotate their image to match all output coordinates.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "auto",
        precision: str = "bf16",
        image_size: tuple[int, int] = (1920, 1440),
        max_lines: int = 64,
        model_id: str | None = None,
        orient_checkpoint: str | Path | None = None,
        orient_tta_mode: str | None = None,
        orient_detail_max_side: int = 1536,
        orient_model_id: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = pick_device(device)
        self.precision = str(precision).lower()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.default_max_lines = int(max_lines)
        self._lock = threading.Lock()

        # Enable TF32 Tensor Cores on NVIDIA Ampere/Ada (L4/A100/H100)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.manifest: dict[str, Any] = {}
        manifest_path = (self.checkpoint / "manifest.json") if self.checkpoint.is_dir() else (self.checkpoint.parent / "manifest.json")
        if manifest_path.is_file():
            try:
                self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                self.manifest = {}

        self.model_id = model_id or self.manifest.get("artifact_id") or self.checkpoint.stem
        self.model = OrliModel.from_pretrained(
            self.checkpoint,
            image_size=self.image_size,
            device=self.device,
        )
        self.model.eval()
        self.eval_dtype = self._resolve_eval_dtype()

        # Optional pre-ORLI OrientHebModel (explicit path or auto-discovered inside packaged artifact)
        resolved_orient: Path | None = None
        if orient_checkpoint is not None and str(orient_checkpoint).strip():
            resolved_orient = Path(orient_checkpoint)
        elif self.checkpoint.is_dir():
            bundled = self.checkpoint / "orient_heb"
            if (bundled / "model.safetensors").is_file():
                resolved_orient = bundled

        self.orient_checkpoint: Path | None = resolved_orient
        self.orient_tta_mode: str = str(
            orient_tta_mode
            or (self.manifest.get("orient_heb") or {}).get("tta_mode")
            or "auto"
        )
        self.orient_detail_max_side: int = int(orient_detail_max_side)
        self.orient_model: Any | None = None
        self.orient_model_id: str | None = None

        if resolved_orient is not None:
            from orient_heb.model import OrientHebModel

            self.orient_model = OrientHebModel.from_pretrained(resolved_orient, device=self.device)
            self.orient_model.eval()
            if orient_model_id:
                self.orient_model_id = str(orient_model_id)
            elif isinstance(self.manifest.get("orient_heb"), dict) and self.manifest["orient_heb"].get("artifact_id"):
                self.orient_model_id = str(self.manifest["orient_heb"]["artifact_id"])
            else:
                # Derive human-readable id (e.g. "orient-heb-v4-l4/best" from ".../orient-heb-v4-l4/checkpoints/best")
                p_res = resolved_orient.resolve()
                if p_res.is_file():
                    p_res = p_res.parent
                if p_res.parent.name == "checkpoints":
                    self.orient_model_id = f"{p_res.parent.parent.name}/{p_res.name}"
                else:
                    self.orient_model_id = p_res.name

    def _resolve_eval_dtype(self) -> torch.dtype:
        if self.precision in ("fp32", "float32"):
            return torch.float32
        if self.device.type == "cuda":
            if self.precision in ("bf16", "bfloat16") and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            if self.precision in ("fp16", "float16"):
                return torch.float16
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if self.device.type == "mps":
            return torch.bfloat16 if self.precision in ("bf16", "bfloat16") else torch.float32
        return torch.float32

    @property
    def has_ink_mask(self) -> bool:
        return bool(self.model.enable_ink_mask)

    @property
    def has_orient_heb(self) -> bool:
        return self.orient_model is not None

    def runtime_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "model_id": self.model_id,
            "checkpoint": str(self.checkpoint),
            "device": str(self.device),
            "device_type": self.device.type,
            "eval_dtype": str(self.eval_dtype).replace("torch.", ""),
            "image_size": list(self.image_size),
            "enable_ink_mask": self.has_ink_mask,
            "encoder_input_mode": str(self.model.config.encoder_input_mode),
            "mask_stem_mode": str(self.model.config.mask_stem_mode),
            "has_orient_heb": self.has_orient_heb,
            "orient_model_id": self.orient_model_id,
            "orient_tta_mode": self.orient_tta_mode if self.has_orient_heb else None,
            "schemas": [SCHEMA_ALIGNED, SCHEMA_CUTOUTS],
        }
        if self.orient_checkpoint is not None:
            info["orient_checkpoint"] = str(self.orient_checkpoint)
        if self.device.type == "cuda" and torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(self.device)
        if self.manifest:
            info["manifest"] = self.manifest
        return info

    def warmup(self) -> float:
        """Run one tiny synthetic warmup pass to compile CUDA/MPS kernels on startup."""
        t0 = time.perf_counter()
        dummy = Image.new("RGB", (640, 480), (248, 246, 240))
        if self.orient_model is not None:
            self.detect_orientation(dummy, tta_mode="off")
        self.infer_raw(dummy, max_lines=4, return_ink_mask=self.has_ink_mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def detect_orientation(
        self,
        im: Image.Image,
        *,
        tta_mode: str | None = None,
        detail_max_side: int | None = None,
    ) -> dict[str, Any]:
        """Thread-safe OrientHebModel 4-way orientation prediction on a PIL RGB image."""
        if self.orient_model is None:
            raise RuntimeError("OrientHebModel is not loaded on this OrliPipeline")
        eff_tta = str(tta_mode or self.orient_tta_mode)
        eff_side = int(detail_max_side or self.orient_detail_max_side)
        with self._lock:
            t0 = time.perf_counter()
            pred = self.orient_model.predict_pil(
                im,
                detail_max_side=eff_side,
                tta_mode=eff_tta,
                eval_dtype=self.eval_dtype,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device.type == "mps":
                torch.mps.synchronize()
            pred["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return pred

    @staticmethod
    def _resolve_manual_rot_ccw(
        rot_deg: int | None,
        rot_cw_deg: int | None,
    ) -> int | None:
        if rot_deg is not None and rot_cw_deg is not None:
            ccw_from_cw = cw_to_ccw(rot_cw_deg)
            if (int(rot_deg) % 360) != ccw_from_cw:
                raise ValueError(
                    f"Conflicting rot_deg={rot_deg} (CCW) and rot_cw_deg={rot_cw_deg} (CW)"
                )
            return ccw_from_cw
        if rot_deg is not None:
            r = int(rot_deg) % 360
            if r not in (0, 90, 180, 270):
                raise ValueError(f"Expected rot_deg in {{0, 90, 180, 270}}, got {rot_deg!r}")
            return r
        if rot_cw_deg is not None:
            return cw_to_ccw(rot_cw_deg)
        return None

    def infer_raw(
        self,
        im: Image.Image,
        *,
        max_lines: int | None = None,
        return_ink_mask: bool = True,
    ) -> dict[str, Any]:
        """Thread-safe single-pass ORLI baseline + α_ink mask forward pass."""
        want_mask = bool(return_ink_mask and self.has_ink_mask)
        ml = int(max_lines or self.default_max_lines)
        with self._lock:
            t0 = time.perf_counter()
            gen = self.model.generate(
                im,
                max_lines=ml,
                eval_dtype=self.eval_dtype,
                return_ink_mask=want_mask,
            )[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device.type == "mps":
                torch.mps.synchronize()
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        polys = [
            [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pl]
            for pl in gen["polylines_px"].numpy().tolist()
        ]
        return {
            "polylines_px": polys,
            "ink_alpha": gen.get("ink_alpha"),
            "eos_reached": bool(gen["eos_reached"]),
            "width": int(im.width),
            "height": int(im.height),
            "infer_ms": infer_ms,
        }

    def align(
        self,
        image: Image.Image | str | Path | bytes,
        target_labels: dict[str, Any],
        *,
        mode: str = "auto",
        poly_mode: str = "auto",
        rot_deg: int | None = None,
        rot_cw_deg: int | None = None,
        orient_tta: str | None = None,
        max_lines: int | None = None,
        include_crops: bool = False,
        crop_style: str = "dimmed",
        crop_max_w: int = 640,
        include_mask_previews: bool = False,
        apply_exif: bool = False,
        uid: str = "",
    ) -> dict[str, Any]:
        """Mode 1: Donated image + sample-page/1.0 target labels -> aligned labels JSON."""
        t0 = time.perf_counter()
        raw_im = load_image(image, apply_exif=apply_exif)
        in_size = (int(raw_im.width), int(raw_im.height))
        ptype = str(target_labels.get("page", {}).get("type", "note"))
        manual_rot = self._resolve_manual_rot_ccw(rot_deg, rot_cw_deg)

        orient_pred: dict[str, Any] | None = None
        orient_ms: float | None = None
        orient_source: str

        if manual_rot is not None:
            auto_rot = manual_rot
            orient_source = "manual"
        elif self.orient_model is not None:
            orient_pred = self.detect_orientation(raw_im, tta_mode=orient_tta)
            orient_ms = float(orient_pred["ms"])
            auto_rot = int(orient_pred["pil_ccw_deg"])
            orient_source = "orient_heb"
        else:
            auto_rot = 90 if (raw_im.width > raw_im.height * 1.05 and ptype in ("full", "half")) else 0
            orient_source = "heuristic"

        def _run_rot(r: int) -> tuple[Image.Image, dict[str, Any]]:
            im_r = apply_rotation(raw_im, r)
            raw_pred = self.infer_raw(im_r, max_lines=max_lines, return_ink_mask=(poly_mode != "geometric" or include_mask_previews))
            return im_r, raw_pred

        im_use, pred = _run_rot(auto_rot)
        chosen_rot = auto_rot

        # Legacy sideways-photo heuristic ONLY when OrientHebModel is not loaded
        if manual_rot is None and orient_pred is None and pred["polylines_px"]:
            angs = [
                abs(math.degrees(math.atan2(pl[-1][1] - pl[0][1], pl[-1][0] - pl[0][0])))
                for pl in pred["polylines_px"]
                if len(pl) >= 2
            ]
            if angs and float(np.median(angs)) > 48.0:
                tgt_lines_tmp = extract_target_lines(target_labels)
                best: tuple[float, int, Image.Image, dict[str, Any]] | None = None
                for cand_r in (90, 270):
                    imc, pc = _run_rot(cand_r)
                    o_all, _ = analyze_orli_lines(imc, pc["polylines_px"])
                    pairs_c = dp_1to1_align(tgt_lines_tmp, o_all)
                    cw_px_c = [
                        (tgt_lines_tmp[ti]["char_w"], o_all[oi]["arc_len_px"])
                        for ti, oi, _ in pairs_c
                        if ti is not None and oi is not None
                    ]
                    _, corr_c = _eval_density_stats(cw_px_c)
                    score_c = corr_c - 0.15 * abs(len(o_all) - len(tgt_lines_tmp))
                    if best is None or score_c > best[0]:
                        best = (score_c, cand_r, imc, pc)
                if best is not None:
                    _, chosen_rot, im_use, pred = best

        orient_meta = build_orientation_metadata(
            rot_ccw_deg=chosen_rot,
            source=orient_source,
            input_size=in_size,
            output_size=(int(im_use.width), int(im_use.height)),
            exif_applied=apply_exif,
            orient_pred=orient_pred,
            model_id=self.orient_model_id,
            ms=orient_ms,
        )

        al = align_predictions_to_target(
            im_use,
            pred["polylines_px"],
            target_labels,
            alpha_np=pred["ink_alpha"],
            mode=mode,
            poly_mode=poly_mode,
            rot_deg=chosen_rot,
            orientation=orient_meta,
            model_id=self.model_id,
            uid=uid,
        )

        # Auto-detect 180-degree upside-down photos using negative barcode correlation
        # When OrientHebModel is active and highly confident (>=0.90), trust neural orientation;
        # allow barcode 180° rescue only on low-confidence / blank predictions or heuristic fallback.
        allow_barcode_flip = (
            manual_rot is None
            and (
                orient_pred is None
                or bool(orient_pred["is_blank"])
                or float(orient_pred["confidence"]) < 0.90
            )
        )
        if (
            allow_barcode_flip
            and al["n_target_lines"] >= 3
            and float(al["metrics"]["length_corr"]) < -0.45
            and float(al["metrics"]["overall_confidence"]) < 0.78
        ):
            flip_rot = (chosen_rot + 180) % 360
            im_f, pred_f = _run_rot(flip_rot)
            flip_meta = build_orientation_metadata(
                rot_ccw_deg=flip_rot,
                source="orient_heb+barcode_flip" if orient_pred is not None else "heuristic+barcode_flip",
                input_size=in_size,
                output_size=(int(im_f.width), int(im_f.height)),
                exif_applied=apply_exif,
                orient_pred=orient_pred,
                model_id=self.orient_model_id,
                ms=orient_ms,
            )
            al_f = align_predictions_to_target(
                im_f,
                pred_f["polylines_px"],
                target_labels,
                alpha_np=pred_f["ink_alpha"],
                mode=mode,
                poly_mode=poly_mode,
                rot_deg=flip_rot,
                orientation=flip_meta,
                model_id=self.model_id,
                uid=uid,
            )
            if float(al_f["metrics"]["overall_confidence"]) > float(al["metrics"]["overall_confidence"]) + 0.10:
                im_use, pred, al = im_f, pred_f, al_f

        if include_crops:
            for ln in al["aligned_lines"]:
                crop_url, crop_bbox = crop_line_cutout(im_use, ln, style=crop_style, max_w=crop_max_w)
                ln["crop_bbox_px"] = crop_bbox
                ln["crop_url"] = crop_url

        if include_mask_previews and pred["ink_alpha"] is not None:
            al["images"] = render_ink_mask_previews(im_use, pred["ink_alpha"])

        al["timing_ms"] = {
            "orient": round(orient_ms, 1) if orient_ms is not None else None,
            "orli_and_mask": pred["infer_ms"],
            "viterbi": al["viterbi_ms"],
            "total": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return al

    def extract_cutouts(
        self,
        image: Image.Image | str | Path | bytes,
        *,
        poly_mode: str = "auto",
        rot_deg: int | None = None,
        rot_cw_deg: int | None = None,
        orient_tta: str | None = None,
        max_lines: int | None = None,
        include_crops: bool = True,
        crop_style: str = "dimmed",
        crop_max_w: int = 900,
        include_mask_previews: bool = False,
        include_raw_preview: bool = False,
        preview_max_side: int = 1280,
        apply_exif: bool = True,
    ) -> dict[str, Any]:
        """Mode 2: Unlabeled image (no page/areas/labels) -> ordered line cutouts JSON."""
        raw_im = load_image(image, apply_exif=apply_exif)
        in_size = (int(raw_im.width), int(raw_im.height))
        manual_rot = self._resolve_manual_rot_ccw(rot_deg, rot_cw_deg)

        orient_pred: dict[str, Any] | None = None
        orient_ms: float | None = None
        orient_source: str

        if manual_rot is not None:
            chosen_rot = manual_rot
            orient_source = "manual"
        elif self.orient_model is not None:
            orient_pred = self.detect_orientation(raw_im, tta_mode=orient_tta)
            orient_ms = float(orient_pred["ms"])
            chosen_rot = int(orient_pred["pil_ccw_deg"])
            orient_source = "orient_heb"
        else:
            chosen_rot = 0
            orient_source = "heuristic"

        im_use = apply_rotation(raw_im, chosen_rot)
        pred = self.infer_raw(im_use, max_lines=max_lines, return_ink_mask=True)

        # Legacy sideways-photo heuristic ONLY when OrientHebModel is not loaded
        if manual_rot is None and orient_pred is None and pred["polylines_px"]:
            angs = [
                abs(math.degrees(math.atan2(pl[-1][1] - pl[0][1], pl[-1][0] - pl[0][0])))
                for pl in pred["polylines_px"]
                if len(pl) >= 2
            ]
            if angs and float(np.median(angs)) > 48.0:
                chosen_rot = 90
                im_use = apply_rotation(raw_im, chosen_rot)
                pred = self.infer_raw(im_use, max_lines=max_lines, return_ink_mask=True)

        orient_meta = build_orientation_metadata(
            rot_ccw_deg=chosen_rot,
            source=orient_source,
            input_size=in_size,
            output_size=(int(im_use.width), int(im_use.height)),
            exif_applied=apply_exif,
            orient_pred=orient_pred,
            model_id=self.orient_model_id,
            ms=orient_ms,
        )

        return build_unlabeled_cutouts_from_predictions(
            im_use,
            pred["polylines_px"],
            alpha_np=pred["ink_alpha"],
            eos_reached=pred["eos_reached"],
            poly_mode=poly_mode,
            rot_deg=chosen_rot,
            orientation=orient_meta,
            model_id=self.model_id,
            include_crops=include_crops,
            crop_style=crop_style,
            crop_max_w=crop_max_w,
            include_mask_previews=include_mask_previews,
            include_raw_preview=include_raw_preview,
            preview_max_side=preview_max_side,
            orli_ms=pred["infer_ms"],
            orient_ms=orient_ms,
        )


def image_content_hash(im: Image.Image) -> str:
    """Fast stable digest for caching raw ORLI+mask results across UI style toggles."""
    thumb = im.resize((128, 128), Image.Resampling.BILINEAR).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{im.width}x{im.height}:".encode("ascii"))
    h.update(thumb.tobytes())
    return h.hexdigest()[:20]


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Standalone ORLI inference pipeline (align & cutouts)")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("align", "cutouts"):
        sp = sub.add_parser(name)
        sp.add_argument("--checkpoint", required=True, help="Path to .safetensors or packaged artifact dir")
        sp.add_argument("--orient-checkpoint", default="", help="Optional path to OrientHebModel checkpoint dir or .safetensors")
        sp.add_argument("--orient-tta", default="auto", choices=["off", "auto", "detail", "full"])
        sp.add_argument("--image", required=True, help="Path to input image")
        if name == "align":
            sp.add_argument("--target", required=True, help="Path to sample-page/1.0 JSON target labels")
            sp.add_argument("--mode", default="auto", choices=["auto", "1to1_dp", "prose_reflow", "index_zip"])
        sp.add_argument("--poly-mode", default="auto", choices=["auto", "geometric"])
        sp.add_argument("--rot", default="auto", help="PIL CCW rotation override in degrees (auto|0|90|180|270)")
        sp.add_argument("--rot-cw", default="auto", help="Clockwise rotation override in degrees (auto|0|90|180|270)")
        sp.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
        sp.add_argument("--precision", default="bf16", choices=["bf16", "fp32", "fp16"])
        sp.add_argument("--include-crops", action="store_true")
        sp.add_argument("--crop-style", default="dimmed", choices=["dimmed", "clean_white", "raw_bbox"])
        sp.add_argument("--out", default="", help="Optional output JSON path (defaults to stdout)")

    args = p.parse_args(argv)
    rot_deg = None if str(args.rot).lower() == "auto" else int(args.rot)
    rot_cw_deg = None if str(args.rot_cw).lower() == "auto" else int(args.rot_cw)
    pipe = OrliPipeline(
        args.checkpoint,
        device=args.device,
        precision=args.precision,
        orient_checkpoint=args.orient_checkpoint or None,
        orient_tta_mode=args.orient_tta,
    )

    if args.cmd == "align":
        target_obj = json.loads(Path(args.target).read_text(encoding="utf-8"))
        res = pipe.align(
            Path(args.image),
            target_obj,
            mode=args.mode,
            poly_mode=args.poly_mode,
            rot_deg=rot_deg,
            rot_cw_deg=rot_cw_deg,
            include_crops=bool(args.include_crops),
            crop_style=args.crop_style,
        )
    else:
        res = pipe.extract_cutouts(
            Path(args.image),
            poly_mode=args.poly_mode,
            rot_deg=rot_deg,
            rot_cw_deg=rot_cw_deg,
            include_crops=bool(args.include_crops),
            crop_style=args.crop_style,
        )

    out_txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt)


if __name__ == "__main__":
    main()
