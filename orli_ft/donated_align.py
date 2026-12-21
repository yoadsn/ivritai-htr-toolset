"""Donated HTR dataset inspection, caching, and viewer payload builder.

Delegates all core inference, two-signal alignment, per-area spacing, CC-aware Viterbi
seam carving, and polygon cutout cropping to ``orli_ft.pipeline`` so the ``#donated-align``
tab, ``#line-cutouts`` tab, and standalone L4/CUDA inference server execute the exact same code.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from document_synth.synth import _hebrew_font_bytes, _hebrew_font_catalog, _hebrew_visual_text, _printed_hebrew_fonts
from orli_ft.data import _rainbow_rgb, render_orli_overlay
from orli_ft.model import DEFAULT_PRETRAINED_PATH, OrliModel
from orli_ft.pipeline import (
    OrliPipeline,
    align_predictions_to_target,
    analyze_orli_lines as _analyze_orli_lines,
    apply_rotation as _apply_rotation,
    build_curved_polygon as _build_curved_polygon,
    crop_line_cutout,
    dp_1to1_align as _dp_1to1_align,
    dp_prose_reflow as _dp_prose_reflow,
    extract_target_lines as _extract_target_lines,
    img_to_data_url as _img_to_data_url,
    polyline_arc_length as _polyline_arc_length,
    render_ink_mask_previews,
    visual_char_width as _visual_char_width,
)

DEFAULT_DONATED_DIR = Path(
    os.environ.get(
        "ORLI_DONATED_DIR",
        "orli_ft/ORLI_DONATED_DIR_NOT_CONFIGURED",
    )
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "donated_cache"
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"

# Available ORLI checkpoints for donated-sample evaluation & unlabeled line cutouts
DONATED_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "v7b_final": {
        "label": "ORLI v7b · Crisp Bleed · Final Step 1000",
        "path": DEFAULT_RUNS_DIR / "orli-v7b-crisp-bleed-1000" / "checkpoints" / "latest.safetensors",
    },
    "v6_final": {
        "label": "ORLI v6 · Calibrated R_lum + Multi-Scale Cutout · Final Step 1500 (Overall 99.4% · Heb 100.0% · Bleed 100% 0 FP · Mask F1 91.7%)",
        "path": DEFAULT_RUNS_DIR / "orli-v6-calibrated-1500" / "checkpoints" / "latest.safetensors",
    },
    "v6_best_mask": {
        "label": "ORLI v6 · Calibrated R_lum + Multi-Scale Cutout · Best Mask Step 1300 (Mask F1 92.6% / IoU 86.3% · Overall 98.9% · Bleed 0 FP)",
        "path": DEFAULT_RUNS_DIR / "orli-v6-calibrated-1500" / "checkpoints" / "best_mask.safetensors",
    },
    "v6_best_overall": {
        "label": "ORLI v6 · Calibrated R_lum + Multi-Scale Cutout · Best Overall Step 1000 (Overall 99.43% · Heb 100.0% · Layout 97.7% · Bleed 0 FP)",
        "path": DEFAULT_RUNS_DIR / "orli-v6-calibrated-1500" / "checkpoints" / "best.safetensors",
    },
    "v5_final": {
        "label": "ORLI v5 · R_lum + Multi-Scale Cutout · Final Step 1500 (Overall 97.9% · Mask F1 91.6% · Bleed 0 FP)",
        "path": DEFAULT_RUNS_DIR / "orli-v5-rlum-ms-1500" / "checkpoints" / "latest.safetensors",
    },
    "snapir_layout_best": {
        "label": "ORLI v3 · Layout and lists · Best layout",
        "path": DEFAULT_RUNS_DIR / "20261216_orli_lists_gutter" / "checkpoints" / "best_layout.safetensors",
    },
    "snapir_overall_best": {
        "label": "ORLI v3 · Layout and lists · Best overall (step 500)",
        "path": DEFAULT_RUNS_DIR / "20261216_orli_lists_gutter" / "checkpoints" / "best.safetensors",
    },
    "snapir_final": {
        "label": "ORLI v3 · Layout and lists · Final (step 1000)",
        "path": DEFAULT_RUNS_DIR / "20261216_orli_lists_gutter" / "checkpoints" / "latest.safetensors",
    },
    "v2_cutout_best": {
        "label": "ORLI v2 + Cutout Head · Best Mask Step 1200 (Mask F1 92.5% · Bleed 0 FP · Baselines 98.94%)",
        "path": DEFAULT_RUNS_DIR / "20261214_orli_v2_cutout_mask_mps_1500" / "checkpoints" / "best_mask.safetensors",
    },
    "v2_cutout_latest": {
        "label": "ORLI v2 + Cutout Head · Final Step 1500 (Mask Loss 0.257 · Bleed 0 FP · Baselines 98.94%)",
        "path": DEFAULT_RUNS_DIR / "20261214_orli_v2_cutout_mask_mps_1500" / "checkpoints" / "latest.safetensors",
    },
    "v2_best": {
        "label": "ORLI v2 · Step 1600 Best (98.94% F1 · τ=1.000 · Bleed 100% · No Mask Head)",
        "path": DEFAULT_RUNS_DIR / "20261213_orli_hebrew_v2_mps_2500" / "checkpoints" / "best.safetensors",
    },
    "v2_latest": {
        "label": "ORLI v2 · Step 2500 Final (98.59% F1 · Marg 99.97% · Bleed 100% · No Mask Head)",
        "path": DEFAULT_RUNS_DIR / "20261213_orli_hebrew_v2_mps_2500" / "checkpoints" / "latest.safetensors",
    },
    "orli_base": {
        "label": "ORLI Base (Pretrained)",
        "path": DEFAULT_PRETRAINED_PATH,
    },
}


def default_donated_model_key() -> str:
    """Return the newest locally available ORLI checkpoint key (preferring v6)."""
    for key in ("v6_final", "v6_best_mask", "v6_best_overall", "v5_final", "v2_cutout_best", "orli_base"):
        spec = DONATED_MODEL_SPECS.get(key)
        if spec and Path(spec["path"]).is_file():
            return key
    return "v6_final"

_PIPELINE_CACHE: dict[str, OrliPipeline] = {}
_HEB_FONT_BYTES: bytes | None = None


def _get_hebrew_font(px_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _HEB_FONT_BYTES
    if _HEB_FONT_BYTES is None:
        printed = _printed_hebrew_fonts()
        hand, other = _hebrew_font_catalog()
        pool = printed or hand or other
        if pool:
            _HEB_FONT_BYTES = _hebrew_font_bytes(pool[0])
    if _HEB_FONT_BYTES is not None:
        try:
            return ImageFont.truetype(io.BytesIO(_HEB_FONT_BYTES), max(10, int(px_size)))
        except Exception:
            pass
    for fallback in (
        "/System/Library/Fonts/Supplemental/Arial Hebrew.ttf",
        "/System/Library/Fonts/SFHebrew.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        if Path(fallback).is_file():
            try:
                return ImageFont.truetype(fallback, max(10, int(px_size)))
            except Exception:
                pass
    return ImageFont.load_default()


def get_orli_pipeline(model_key: str = "v2_cutout_best") -> OrliPipeline:
    """Return a cached, thread-safe ``OrliPipeline`` shared across Align and Line Cutouts."""
    if model_key not in DONATED_MODEL_SPECS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {list(DONATED_MODEL_SPECS)}")
    if model_key not in _PIPELINE_CACHE:
        ckpt = Path(DONATED_MODEL_SPECS[model_key]["path"])
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        _PIPELINE_CACHE[model_key] = OrliPipeline(
            ckpt,
            device="auto",
            precision="bf16",
            image_size=(1920, 1440),
            model_id=model_key,
        )
    return _PIPELINE_CACHE[model_key]


def _load_orli_model(model_key: str) -> OrliModel:
    return get_orli_pipeline(model_key).model


def _infer_and_cache(
    uid: str,
    donated_dir: Path,
    model_key: str,
    rot_deg: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_rerun: bool = False,
) -> tuple[dict[str, Any], Image.Image, dict[str, Any]]:
    """Load donated sample + cached (or freshly inferred) ORLI baselines & α_ink mask."""
    jp = donated_dir / f"{uid}.json"
    jpg = donated_dir / f"{uid}.jpg"
    if not jp.is_file() or not jpg.is_file():
        raise FileNotFoundError(f"Donated sample {uid!r} not found in {donated_dir}")

    target_obj = json.loads(jp.read_text(encoding="utf-8"))
    raw_im = Image.open(jpg).convert("RGB")
    ptype = target_obj.get("page", {}).get("type", "note")

    if rot_deg is None:
        auto_rot = 90 if (raw_im.width > raw_im.height * 1.05 and ptype in ("full", "half")) else 0
    else:
        auto_rot = int(rot_deg) % 360

    mdir = cache_dir / model_key
    mdir.mkdir(parents=True, exist_ok=True)

    def _cache_path(r: int) -> Path:
        return mdir / (f"{uid}.json" if r == auto_rot and rot_deg is None else f"{uid}_r{r}.json")

    def _run_at(r: int) -> tuple[dict[str, Any], Image.Image]:
        cp = _cache_path(r)
        im_r = _apply_rotation(raw_im, r)
        if cp.is_file() and not force_rerun:
            cached = json.loads(cp.read_text(encoding="utf-8"))
            if int(cached.get("rot_deg", 0)) == r and int(cached.get("width", 0)) == im_r.width:
                return cached, im_r
        pipe = get_orli_pipeline(model_key)
        raw_pred = pipe.infer_raw(im_r, max_lines=64, return_ink_mask=pipe.has_ink_mask)
        polys = raw_pred["polylines_px"]
        n_tgt = sum(len(reg.get("lines", [])) for reg in target_obj.get("regions", []))
        mask_file: str | None = None
        if raw_pred["ink_alpha"] is not None:
            mask_path = cp.with_name(cp.stem + "_mask.png")
            m_u8 = np.clip(np.round(raw_pred["ink_alpha"] * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(m_u8, mode="L").save(mask_path)
            mask_file = mask_path.name
        rec = {
            "uuid": uid,
            "sample_id": target_obj.get("id", ""),
            "page_type": ptype,
            "n_regions": len(target_obj.get("regions", [])),
            "n_target": n_tgt,
            "n_pred": len(polys),
            "diff": len(polys) - n_tgt,
            "eos": bool(raw_pred["eos_reached"]),
            "rot_deg": r,
            "width": im_r.width,
            "height": im_r.height,
            "polylines_px": polys,
            "ink_mask_file": mask_file,
        }
        cp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        return rec, im_r

    pred_rec, im_use = _run_at(auto_rot)

    if rot_deg is None and pred_rec["polylines_px"]:
        angs = [
            abs(math.degrees(math.atan2(pl[-1][1] - pl[0][1], pl[-1][0] - pl[0][0])))
            for pl in pred_rec["polylines_px"]
            if len(pl) >= 2
        ]
        if angs and float(np.median(angs)) > 48.0:
            tgt_lines_tmp = _extract_target_lines(target_obj)
            best_pair: tuple[float, dict[str, Any], Image.Image] | None = None
            for cand_r in (90, 270):
                rc, imc = _run_at(cand_r)
                o_all, _ = _analyze_orli_lines(imc, rc["polylines_px"])
                M_t = len(tgt_lines_tmp)
                pairs_c = _dp_1to1_align(tgt_lines_tmp, o_all)
                cw_px_c = [
                    (tgt_lines_tmp[ti]["char_w"], o_all[oi]["arc_len_px"])
                    for ti, oi, _ in pairs_c
                    if ti is not None and oi is not None
                ]
                if len(cw_px_c) >= 3:
                    xs_c = np.array([p[0] for p in cw_px_c], dtype=np.float64)
                    ys_c = np.array([p[1] for p in cw_px_c], dtype=np.float64)
                    corr_c = (
                        float(np.corrcoef(xs_c, ys_c)[0, 1])
                        if (np.std(xs_c) > 1e-6 and np.std(ys_c) > 1e-6)
                        else 0.0
                    )
                else:
                    corr_c = 0.0
                score_c = corr_c - 0.15 * abs(len(o_all) - M_t)
                if best_pair is None or score_c > best_pair[0]:
                    best_pair = (score_c, rc, imc)
            if best_pair is not None:
                pred_rec, im_use = best_pair[1], best_pair[2]

    return target_obj, im_use, pred_rec


def align_donated_sample(
    uid: str,
    *,
    donated_dir: Path = DEFAULT_DONATED_DIR,
    model_key: str = "v2_cutout_best",
    mode: str = "auto",
    poly_mode: str = "auto",
    rot_deg: int | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Run full two-signal alignment on one donated sample (backed by ``orli_ft.pipeline``)."""
    target_obj, im_use, pred_rec = _infer_and_cache(
        uid,
        donated_dir=donated_dir,
        model_key=model_key,
        rot_deg=rot_deg,
        cache_dir=cache_dir,
        force_rerun=force_rerun,
    )

    alpha_np: np.ndarray | None = None
    mask_fname = pred_rec.get("ink_mask_file")
    if mask_fname:
        mask_path = (cache_dir / model_key) / str(mask_fname)
        if mask_path.is_file():
            alpha_np = np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0

    al = align_predictions_to_target(
        im_use,
        pred_rec["polylines_px"],
        target_obj,
        alpha_np=alpha_np,
        mode=mode,
        poly_mode=poly_mode,
        rot_deg=int(pred_rec["rot_deg"]),
        model_id=model_key,
        uid=uid,
    )

    # Auto-detect 180-degree upside-down photos using negative barcode correlation
    if (
        rot_deg is None
        and al["n_target_lines"] >= 3
        and float(al["metrics"]["length_corr"]) < -0.45
        and float(al["metrics"]["overall_confidence"]) < 0.78
    ):
        flip_rot = (int(pred_rec["rot_deg"]) + 180) % 360
        flipped = align_donated_sample(
            uid,
            donated_dir=donated_dir,
            model_key=model_key,
            mode=mode,
            poly_mode=poly_mode,
            rot_deg=flip_rot,
            cache_dir=cache_dir,
            force_rerun=force_rerun,
        )
        if float(flipped["metrics"]["overall_confidence"]) > float(al["metrics"]["overall_confidence"]) + 0.10:
            return flipped

    al["target_obj"] = target_obj
    al["_image_pil"] = im_use
    al["_ink_alpha"] = alpha_np
    return al


def render_target_layout_card(target_obj: dict[str, Any], max_side: int = 760) -> Image.Image:
    """Render the canonical sample-page/1.0 target JSON layout (in mm) as an inspection image."""
    page = target_obj.get("page", {})
    w_mm = max(20.0, float(page.get("widthMm", 210.0)))
    h_mm = max(20.0, float(page.get("heightMm", 297.0)))
    scale = float(max_side) / float(max(w_mm, h_mm))
    W = max(120, int(round(w_mm * scale)))
    H = max(120, int(round(h_mm * scale)))

    im = Image.new("RGB", (W, H), (252, 251, 248))
    dr = ImageDraw.Draw(im, "RGBA")

    for area in target_obj.get("areas", []):
        poly = area.get("polygon") or []
        if len(poly) >= 3:
            xy = [(p[0] * scale, p[1] * scale) for p in poly]
            if area.get("kind") == "margin":
                dr.polygon(xy, fill=(241, 245, 249, 130), outline=(203, 213, 225, 160))
            elif area.get("kind") == "body":
                fill_c = (239, 246, 255, 100) if area.get("textRegionId") else (255, 255, 255, 0)
                dr.polygon(xy, fill=fill_c, outline=(226, 232, 240, 180))

    render_info = target_obj.get("render", {})
    font_px = max(12, int(round(float(render_info.get("fontMm", 7.0)) * scale * 0.88)))
    font = _get_hebrew_font(font_px)

    regions = sorted(target_obj.get("regions", []), key=lambda r: int(r.get("order", 0)))
    all_lines = [(r, ln) for r in regions for ln in sorted(r.get("lines", []), key=lambda l: int(l.get("order", 0)))]
    n_tot = max(1, len(all_lines))

    for r in regions:
        rpoly = r.get("polygon") or []
        if len(rpoly) >= 3:
            dr.polygon([(p[0] * scale, p[1] * scale) for p in rpoly], outline=(59, 130, 246, 170), width=2)

    for idx, (_, ln) in enumerate(all_lines):
        r_c, g_c, b_c = _rainbow_rgb(idx / float(max(1, n_tot - 1)))
        poly = ln.get("polygon") or []
        if len(poly) >= 3:
            dr.polygon([(p[0] * scale, p[1] * scale) for p in poly], fill=(r_c, g_c, b_c, 32), outline=(r_c, g_c, b_c, 150))
        bl = ln.get("baseline") or []
        if len(bl) >= 2:
            xy = [(p[0] * scale, p[1] * scale) for p in bl]
            dr.line(xy, fill=(r_c, g_c, b_c, 235), width=2)
            txt = str(ln.get("text", "")).strip()
            if txt:
                vis_txt = _hebrew_visual_text(txt)
                try:
                    bb = font.getbbox(vis_txt)
                    tw = (bb[2] - bb[0]) if bb else 40
                    th = (bb[3] - bb[1]) if bb else font_px
                except Exception:
                    tw, th = 40, font_px
                x_right = max(p[0] for p in xy)
                x_left = min(p[0] for p in xy)
                y_b = 0.5 * (xy[0][1] + xy[-1][1])
                tx = max(x_left, x_right - tw)
                ty = max(2.0, y_b - th - 1.0)
                dr.text((tx, ty), vis_txt, font=font, fill=(15, 23, 42, 235))
            bx = min(W - 22, max(2, max(p[0] for p in xy) + 3))
            by = max(2, min(H - 14, xy[0][1] - 10))
            lbl = str(idx + 1)
            dr.rectangle((bx - 2, by - 1, bx + 6 * len(lbl) + 2, by + 11), fill=(15, 23, 42, 200))
            dr.text((bx, by), lbl, fill=(255, 255, 255, 255))

    return im


def render_aligned_gt_overlay(
    aligned: dict[str, Any],
    *,
    show_ghost_text: bool = True,
    show_polygons: bool = True,
    max_side: int = 960,
) -> Image.Image:
    """Render matched curved polygons, baselines, and sized Hebrew ghost-text directly on the real photo."""
    im = aligned["_image_pil"].convert("RGB")
    ow, oh = im.size
    scale = min(1.0, float(max_side) / float(max(ow, oh)))
    rw = max(64, int(round(ow * scale)))
    rh = max(64, int(round(oh * scale)))
    base = im.resize((rw, rh), Image.Resampling.LANCZOS) if scale < 1.0 else im.copy()

    ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    for ln in aligned.get("aligned_lines", []):
        status = ln["status"]
        conf = float(ln.get("confidence") or 0.0)
        if status == "extra_orli":
            r_c, g_c, b_c = (225, 29, 72)
        elif status == "reflowed":
            r_c, g_c, b_c = (37, 99, 235)
        elif conf >= 0.72:
            r_c, g_c, b_c = (16, 185, 129)
        else:
            r_c, g_c, b_c = (245, 158, 11)

        poly = [(p[0] * scale, p[1] * scale) for p in ln["polygon_px"]]
        bl = [(p[0] * scale, p[1] * scale) for p in ln["baseline_px"]]

        if show_polygons and len(poly) >= 3:
            dr.polygon(poly, fill=(r_c, g_c, b_c, 42), outline=(r_c, g_c, b_c, 195))

        if len(bl) >= 2:
            dr.line(bl, fill=(15, 23, 42, 140), width=4)
            dr.line(bl, fill=(r_c, g_c, b_c, 245), width=2)
            sx, sy = bl[0]
            dr.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=(r_c, g_c, b_c, 255), outline=(255, 255, 255, 235))
            lbl = str(ln["order"])
            bx = max(2, min(rw - 24, sx - 16 if sx > 22 else sx + 4))
            by = max(2, min(rh - 14, sy - 10))
            dr.rectangle((bx - 2, by - 1, bx + 6 * len(lbl) + 2, by + 11), fill=(15, 23, 42, 210))
            dr.text((bx, by), lbl, fill=(255, 255, 255, 255))

            if show_ghost_text and ln.get("text"):
                vis_txt = _hebrew_visual_text(ln["text"])
                line_w_px = max(24.0, (bl[-1][0] - bl[0][0]))
                target_h = max(11, min(28, int(round(ln["asc_px"] * scale * 0.78))))
                font = _get_hebrew_font(target_h)
                try:
                    bb = font.getbbox(vis_txt)
                    tw = max(1, (bb[2] - bb[0]) if bb else int(line_w_px))
                    th = max(10, (bb[3] - bb[1]) if bb else target_h)
                    if tw > line_w_px * 1.15 and target_h > 10:
                        shrink = max(10, int(round(target_h * (line_w_px / float(tw)) * 0.96)))
                        font = _get_hebrew_font(shrink)
                        bb = font.getbbox(vis_txt)
                        tw = max(1, (bb[2] - bb[0]) if bb else int(line_w_px))
                        th = max(10, (bb[3] - bb[1]) if bb else shrink)
                except Exception:
                    tw, th = int(line_w_px), target_h
                mid_x = 0.5 * (bl[0][0] + bl[-1][0])
                top_y = min(p[1] for p in poly) if poly else (bl[0][1] - target_h)
                tx = max(4.0, min(float(rw - tw - 4), mid_x - 0.5 * tw))
                ty = max(2.0, top_y - th - 3.0)
                dr.rectangle((tx - 3, ty - 1, tx + tw + 3, ty + th + 2), fill=(255, 255, 255, 205), outline=(r_c, g_c, b_c, 160))
                dr.text((tx, ty), vis_txt, font=font, fill=(15, 23, 42, 245))

    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")


def crop_aligned_line_strip(im: Image.Image, ln: dict[str, Any], max_w: int = 640) -> str:
    """Crop a tight polygon-cutout strip where everything outside the polygon is strongly darkened."""
    data_url, _ = crop_line_cutout(im, ln, style="dimmed", max_w=max_w, quality=86)
    return data_url


def list_donated_samples(
    *,
    donated_dir: Path = DEFAULT_DONATED_DIR,
    model_key: str = "v2_cutout_best",
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Summarize all donated samples in `donated_dir` with cached/aligned quality metrics."""
    if not donated_dir.is_dir():
        return {"donated_dir": str(donated_dir), "exists": False, "samples": [], "summary": {}}

    samples: list[dict[str, Any]] = []
    mdir = cache_dir / model_key
    for jp in sorted(donated_dir.glob("*.json")):
        uid = jp.stem
        if not jp.with_suffix(".jpg").is_file():
            continue
        has_cache = (
            (mdir / f"{uid}.json").is_file()
            or (mdir / f"{uid}_r270.json").is_file()
            or (mdir / f"{uid}_r90.json").is_file()
        )
        if has_cache:
            al = align_donated_sample(
                uid,
                donated_dir=donated_dir,
                model_key=model_key,
                poly_mode="geometric",
                cache_dir=cache_dir,
            )
            samples.append(
                {
                    "uuid": uid,
                    "sample_id": al["sample_id"],
                    "page_type": al["page_type"],
                    "n_regions": al["n_regions"],
                    "n_target": al["n_target_lines"],
                    "n_orli_raw": al["n_orli_raw"],
                    "n_orli_fg": al["n_orli_fg"],
                    "n_matched": al["n_matched"],
                    "n_unmatched": al["n_unmatched_target"],
                    "rot_deg": al["rot_deg"],
                    "mode_resolved": al["mode_resolved"],
                    "confidence": al["metrics"]["overall_confidence"],
                    "density_cv": al["metrics"]["density_cv"],
                    "length_corr": al["metrics"]["length_corr"],
                    "tier": al["metrics"]["tier"],
                    "cached": True,
                }
            )
        else:
            obj = json.loads(jp.read_text(encoding="utf-8"))
            n_tgt = sum(len(r.get("lines", [])) for r in obj.get("regions", []))
            samples.append(
                {
                    "uuid": uid,
                    "sample_id": obj.get("id", ""),
                    "page_type": obj.get("page", {}).get("type", "note"),
                    "n_regions": len(obj.get("regions", [])),
                    "n_target": n_tgt,
                    "n_orli_raw": None,
                    "n_orli_fg": None,
                    "n_matched": None,
                    "n_unmatched": None,
                    "rot_deg": 0,
                    "mode_resolved": None,
                    "confidence": None,
                    "density_cv": None,
                    "length_corr": None,
                    "tier": "pending",
                    "cached": False,
                }
            )

    evaluated = [s for s in samples if s["cached"]]
    n_ev = len(evaluated)
    summary = {
        "total": len(samples),
        "evaluated": n_ev,
        "exact_raw": sum(1 for s in evaluated if s["n_orli_raw"] == s["n_target"]),
        "exact_fg": sum(1 for s in evaluated if s["n_orli_fg"] == s["n_target"]),
        "tier_high": sum(1 for s in evaluated if s["tier"] == "high"),
        "tier_medium": sum(1 for s in evaluated if s["tier"] == "medium"),
        "tier_review": sum(1 for s in evaluated if s["tier"] == "review"),
        "reflowed_pages": sum(1 for s in evaluated if s["mode_resolved"] == "prose_reflow"),
        "avg_confidence": round(float(np.mean([s["confidence"] for s in evaluated])), 4) if n_ev else None,
        "avg_density_cv": round(float(np.mean([s["density_cv"] for s in evaluated])), 4) if n_ev else None,
        "avg_length_corr": round(float(np.mean([s["length_corr"] for s in evaluated])), 4) if n_ev else None,
    }
    models = [
        {"key": k, "label": v["label"], "available": Path(v["path"]).is_file()}
        for k, v in DONATED_MODEL_SPECS.items()
    ]
    return {
        "donated_dir": str(donated_dir),
        "exists": True,
        "model_key": model_key,
        "models": models,
        "summary": summary,
        "samples": samples,
    }


def build_donated_sample_payload(
    uid: str,
    *,
    donated_dir: Path = DEFAULT_DONATED_DIR,
    model_key: str = "v2_cutout_best",
    mode: str = "auto",
    poly_mode: str = "auto",
    rot_deg: int | None = None,
    show_ghost_text: bool = True,
    show_polygons: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Build complete viewer JSON payload (overlays + target card + ink mask preview + per-line crops + exportable GT)."""
    al = align_donated_sample(
        uid,
        donated_dir=donated_dir,
        model_key=model_key,
        mode=mode,
        poly_mode=poly_mode,
        rot_deg=rot_deg,
        cache_dir=cache_dir,
    )
    im_use = al["_image_pil"]
    alpha_np = al.get("_ink_alpha")
    aligned_img = render_aligned_gt_overlay(
        al, show_ghost_text=show_ghost_text, show_polygons=show_polygons, max_side=960
    )
    raw_bls = [ln["baseline_px"] for ln in al["aligned_lines"]]
    orli_img = render_orli_overlay(im_use, raw_bls, gt_px=None, max_side=960)
    target_card = render_target_layout_card(al["target_obj"], max_side=720)

    ink_mask_url: str | None = None
    ink_mask_tint_url: str | None = None
    if alpha_np is not None:
        mprev = render_ink_mask_previews(im_use, alpha_np, max_side=1280)
        ink_mask_url = mprev["ink_mask"]
        ink_mask_tint_url = mprev["ink_mask_tint"]

    lines_with_crops: list[dict[str, Any]] = []
    for ln in al["aligned_lines"]:
        row = dict(ln)
        row["crop_url"] = crop_aligned_line_strip(im_use, ln, max_w=640)
        lines_with_crops.append(row)

    export_gt = {
        "schemaVersion": al["schemaVersion"],
        "uuid": al["uuid"],
        "sample_id": al["sample_id"],
        "model_key": al["model_key"],
        "page_type": al["page_type"],
        "rot_deg": al["rot_deg"],
        "image_size": al["image_size"],
        "mode_resolved": al["mode_resolved"],
        "polygon_source": al["polygon_source"],
        "line_step_px": al["line_step_px"],
        "area_steps_px": al["area_steps_px"],
        "metrics": al["metrics"],
        "lines": [
            {
                "order": ln["order"],
                "region_id": ln["region_id"],
                "area_id": ln["area_id"],
                "target_line_ids": ln["target_line_ids"],
                "text": ln["text"],
                "status": ln["status"],
                "confidence": ln["confidence"],
                "area_step_px": ln["area_step_px"],
                "baseline_px": ln["baseline_px"],
                "polygon_px": ln["polygon_px"],
                "baseline_norm": ln["baseline_norm"],
                "polygon_norm": ln["polygon_norm"],
            }
            for ln in al["aligned_lines"]
            if ln["status"] in ("matched", "reflowed")
        ],
    }

    return {
        "uuid": al["uuid"],
        "sample_id": al["sample_id"],
        "model_key": al["model_key"],
        "page_type": al["page_type"],
        "rot_deg": al["rot_deg"],
        "image_size": al["image_size"],
        "n_regions": al["n_regions"],
        "n_target_lines": al["n_target_lines"],
        "n_orli_raw": al["n_orli_raw"],
        "n_orli_fg": al["n_orli_fg"],
        "n_matched": al["n_matched"],
        "n_unmatched_target": al["n_unmatched_target"],
        "mode_requested": al["mode_requested"],
        "mode_resolved": al["mode_resolved"],
        "poly_mode_requested": al["poly_mode_requested"],
        "polygon_source": al["polygon_source"],
        "has_ink_mask": al["has_ink_mask"],
        "viterbi_ms": al["viterbi_ms"],
        "line_step_px": al["line_step_px"],
        "area_steps_px": al["area_steps_px"],
        "metrics": al["metrics"],
        "images": {
            "aligned": _img_to_data_url(aligned_img, max_side=960, quality=88),
            "orli": _img_to_data_url(orli_img, max_side=960, quality=86),
            "target": _img_to_data_url(target_card, max_side=720, quality=88),
            "raw": _img_to_data_url(im_use, max_side=1280, quality=88),
            "ink_mask": ink_mask_url,
            "ink_mask_tint": ink_mask_tint_url,
        },
        "aligned_lines": lines_with_crops,
        "unmatched_target_lines": al["unmatched_target_lines"],
        "export_gt": export_gt,
    }
