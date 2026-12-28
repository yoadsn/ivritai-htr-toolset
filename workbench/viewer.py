"""Unified local workbench for synthetic pages, InkSep, and ORLI.

Run with:
    uv run python -m workbench.viewer
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from ink_sep.losses import METRIC_META, compute_batch_metrics
from ink_sep.model import InkSepUNet, describe_architecture, predict_padded, predict_tiled
from ink_sep.page3d import BG_DEPTH_MODES, PAGE_3D_MODES
from ink_sep.page_detector import (
    InkRegionDetector,
    apply_paper_fill,
    composite_rois_to_canvas,
    describe_pipeline_architecture,
    describe_stage1_architecture,
    extract_ink_rois,
    predict_page,
    render_stage1_overlay,
)
from ink_sep.stage1_data import (
    STAGE1_ASPECT_BUCKETS,
    VAL_STAGE1_SPECS,
    generate_stage1_sample,
)
from document_synth.synth import (
    ANNOTATIONS,
    BLEEDS,
    CLUTTERS,
    COMPOSITIONS,
    CURLS,
    DEGRADES,
    DOMAINS,
    IN_THE_WILD_DIR,
    PENS,
    REAL_PAGE,
    RULINGS,
    STROKE_SCALES,
    SynthConfig,
    generate_patch,
    list_in_the_wild_samples,
    list_real_sources,
    sample_real_page_crop_with_meta,
)

HERE = Path(__file__).resolve().parent.parent / "ink_sep"
HTML_PATH = Path(__file__).resolve().with_name("viewer.html")
FEEDBACK_DIR = HERE / "feedback"
SAMPLES_DIR = FEEDBACK_DIR / "samples"
FEEDBACK_JSONL = FEEDBACK_DIR / "feedback.jsonl"
RUNS_DIR = HERE / "runs"
ORLI_RUNS_DIR = HERE.parent / "orli_ft" / "runs"
ORIENT_RUNS_DIR = HERE.parent / "orient_heb" / "runs"
ORLI_FEEDBACK_DIR = HERE.parent / "orli_ft" / "feedback"
ORLI_FEEDBACK_SAMPLES_DIR = ORLI_FEEDBACK_DIR / "samples"
ORLI_FEEDBACK_JSONL = ORLI_FEEDBACK_DIR / "feedback.jsonl"
HTR_FEEDBACK_DIR = HERE.parent / "data" / "htr_feedback"

_LOCK = threading.Lock()
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{2,120}$")
_SAFE_STEP_DIR = re.compile(r"^step_\d{6}$")
_ALLOWED_FILES = {
    "raster.png",
    "alpha_gt.png",
    "alpha_gray.png",
    "alpha_overlay.png",
    "skel_gt.png",
    "skel_overlay.png",
    "distractor_gt.png",
    "distractor_overlay.png",
    "annotated.png",
}

STAGE1_METRIC_META: dict[str, dict[str, str]] = {
    "val_loss": {"label": "Val Total Loss", "short": "Weighted BCE + Tversky + Page", "formula": "L_bce + 0.85·L_tversky + 0.5·L_page", "color": "#146b56", "direction": "lower"},
    "loss_bce": {"label": "Region BCE", "short": "Recall-biased weighted BCE", "formula": "5× core + 3× region + 3.5× decoy + 2× off-page", "color": "#2563eb", "direction": "lower"},
    "val_bce": {"label": "Val Region BCE", "short": "Recall-biased weighted BCE", "formula": "5× core + 3× region + 3.5× decoy + 2× off-page", "color": "#2563eb", "direction": "lower"},
    "loss_tversky": {"label": "Tversky Loss", "short": "Recall-heavy overlap (α=0.25, β=0.75)", "formula": "1 − TP / (TP + 0.25·FP + 0.75·FN)", "color": "#d97706", "direction": "lower"},
    "val_tversky": {"label": "Val Tversky", "short": "Recall-heavy overlap (α=0.25, β=0.75)", "formula": "1 − TP / (TP + 0.25·FP + 0.75·FN)", "color": "#d97706", "direction": "lower"},
    "loss_page": {"label": "Page Mask Loss", "short": "Aux primary page BCE + Dice", "formula": "0.5·BCE + 0.5·Dice vs primary page_mask", "color": "#7c3aed", "direction": "lower"},
    "val_page_loss": {"label": "Val Page Loss", "short": "Aux primary page BCE + Dice", "formula": "0.5·BCE + 0.5·Dice vs primary page_mask", "color": "#7c3aed", "direction": "lower"},
    "ink_pixel_recall": {"label": "Ink Pixel Recall", "short": "% of GT ink covered by H_ink >= 0.25", "formula": "100·|pred ∩ ink_core| / |ink_core|", "color": "#146b56", "direction": "higher"},
    "spread_ink_recall": {"label": "2-Page Spread Recall", "short": "Ink recall on open 2-page spreads", "formula": "Ink Pixel Recall restricted to two_page_spread", "color": "#0284c7", "direction": "higher"},
    "region_f1": {"label": "Region F1", "short": "Dilated ink-region Dice/F1", "formula": "F1(H_ink >= 0.40, ink_region_gt)", "color": "#7c3aed", "direction": "higher"},
    "region_iou": {"label": "Region IoU", "short": "Dilated ink-region IoU", "formula": "IoU(H_ink >= 0.40, ink_region_gt)", "color": "#9333ea", "direction": "higher"},
    "page_iou": {"label": "Primary Page IoU", "short": "Aux page_mask segmentation IoU", "formula": "IoU(page_prob >= 0.50, page_mask_gt)", "color": "#d97706", "direction": "higher"},
    "offpage_fpr": {"label": "Off-Page FPR", "short": "% of surrounds/thumbs/covers/UI kept", "formula": "100·mean(H_ink >= 0.25 on page_mask=0)", "color": "#dc2626", "direction": "lower"},
    "decoy_media_fpr": {"label": "Decoy-Media FPR", "short": "% of secondary text sheets falsely kept", "formula": "100·mean(H_ink >= 0.25 on decoy_mask=1)", "color": "#be185d", "direction": "lower"},
    "real_0p1_bot_cov": {"label": "0_p1 Bottom Line Cov", "short": "% of 0_p1.jpg bottom text covered", "formula": "H_ink >= 0.25 on bottom line above floral cloth", "color": "#059669", "direction": "higher"},
    "real_0p1_thumb_txt_cov": {"label": "0_p1 Thumb-Zone Cov", "short": "% of text directly above thumb covered", "formula": "H_ink >= 0.25 on text above bottom-left thumb", "color": "#0d9488", "direction": "higher"},
    "real_0p1_right_floral_fpr": {"label": "0_p1 Right Floral FPR", "short": "% of right pink floral strip leaked", "formula": "H_ink >= 0.25 on x >= 0.92W", "color": "#b91c1c", "direction": "lower"},
}
ALL_METRIC_META: dict[str, dict[str, str]] = {**METRIC_META, **STAGE1_METRIC_META}

STAGE1_PRESETS: list[dict] = [
    {"id": "s1_auto", "label": "Stage 1 Training Mix", "config": {"bucket": "640x480", "composition": "auto", "domain": "mixed", "clutter": "auto", "page_3d": "auto", "pen": "auto", "ruling": "auto", "force_decoy": "auto", "force_thumb": "auto"}},
    {"id": "s1_decoy_2d", "label": "Secondary Decoy Sheet (2D)", "config": {"bucket": "640x480", "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "woven_fabric", "page_3d": "off", "pen": "auto", "ruling": "auto", "force_decoy": "on", "force_thumb": "off"}},
    {"id": "s1_decoy_3d", "label": "Secondary Decoy + 3D Arch", "config": {"bucket": "640x480", "composition": "page_on_surround", "domain": "multiscript", "clutter": "floral_desk", "page_3d": "arch", "pen": "auto", "ruling": "auto", "force_decoy": "on", "force_thumb": "on"}},
    {"id": "s1_spread_3d", "label": "Open 2-Page Spread (3D)", "config": {"bucket": "480x640", "composition": "two_page_spread", "domain": "hebrew_hand", "clutter": "woven_fabric", "page_3d": "unfolded_fold", "pen": "auto", "ruling": "auto", "force_decoy": "on", "force_thumb": "off"}},
    {"id": "s1_floral_thumb", "label": "0_p1-Style Floral + Thumb", "config": {"bucket": "640x480", "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "floral_desk", "page_3d": "off", "pen": "ballpoint", "ruling": "ruled_hanging", "force_decoy": "off", "force_thumb": "on"}},
    {"id": "s1_faint_sparse", "label": "Faint Pencil Sparse Note", "config": {"bucket": "640x480", "composition": "sparse_partial", "domain": "hebrew_hand", "clutter": "off", "page_3d": "off", "pen": "faint_pencil", "ruling": "ruled", "force_decoy": "off", "force_thumb": "off"}},
    {"id": "s1_digital_ui", "label": "Digital Screen + UI Chrome", "config": {"bucket": "640x480", "composition": "digital_screen", "domain": "digital_notes", "clutter": "ui_chrome", "page_3d": "off", "pen": "stylus", "ruling": "blank", "force_decoy": "off", "force_thumb": "off"}},
    {"id": "s1_pure_neg", "label": "Pure Negative + Cover/Decoy", "config": {"bucket": "640x480", "composition": "page_on_surround", "domain": "pure_negative", "clutter": "stationery_cover", "page_3d": "flat_tilted", "pen": "auto", "ruling": "dense_grid", "force_decoy": "on", "force_thumb": "off"}},
]

PRESETS = [
    {
        "id": "training_mix",
        "label": "Training Mix (v4 Full-Page Slice)",
        "config": {
            "domain": "mixed",
            "pen": "auto",
            "stroke_scale": "auto",
            "ruling": "auto",
            "bleed": "auto",
            "curl": "auto",
            "clutter": "auto",
            "annotations": "auto",
            "degrade": "auto",
            "composition": "auto",
        },
    },
    {
        "id": "v4_carpet_edge",
        "label": "v4: Wild 19 Carpet Edge",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "blank",
            "bleed": "off",
            "curl": "mild",
            "clutter": "woven_fabric",
            "annotations": "off",
            "degrade": "mild",
            "composition": "page_on_surround",
        },
    },
    {
        "id": "v4_sparse_bottom",
        "label": "v4: Wild 19/07 Sparse Edge",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "blank",
            "bleed": "off",
            "curl": "mild",
            "clutter": "printed_furniture",
            "annotations": "off",
            "degrade": "mild",
            "composition": "sparse_partial",
        },
    },
    {
        "id": "real_page_twin",
        "label": "0_p1.jpg Twin",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "ruled_hanging",
            "bleed": "light",
            "curl": "mild",
            "clutter": "floral_desk",
            "annotations": "on",
            "degrade": "mild",
        },
    },
    {
        "id": "stationery_cover_stack",
        "label": "Patterned Stationery Cover",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "ruled_hanging",
            "bleed": "light",
            "curl": "mild",
            "clutter": "stationery_cover",
            "annotations": "on",
            "degrade": "mild",
            "texture_split": "train",
        },
    },
    {
        "id": "same_color_rules",
        "label": "Same-Color Hard Rules",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "ruled_hard",
            "bleed": "strong",
            "curl": "strong",
            "clutter": "off",
            "annotations": "on",
            "degrade": "heavy",
        },
    },
    {
        "id": "bleed_torture",
        "label": "Strong Bleed-Through",
        "config": {
            "domain": "hebrew_all",
            "pen": "graphite",
            "stroke_scale": "fine",
            "ruling": "ruled",
            "bleed": "strong",
            "curl": "mild",
            "clutter": "stains_creases",
            "annotations": "auto",
            "degrade": "mild",
        },
    },
    {
        "id": "pure_neg_clutter",
        "label": "Pure Negative (α=0)",
        "config": {
            "domain": "pure_negative",
            "pen": "auto",
            "stroke_scale": "auto",
            "ruling": "ruled_hard",
            "bleed": "strong",
            "curl": "strong",
            "clutter": "all_clutter",
            "annotations": "off",
            "degrade": "heavy",
        },
    },
    {
        "id": "multiscript_grid",
        "label": "Multi-Script + Grid",
        "config": {
            "domain": "multiscript",
            "pen": "fountain",
            "stroke_scale": "medium",
            "ruling": "grid",
            "bleed": "light",
            "curl": "mild",
            "clutter": "stains_creases",
            "annotations": "off",
            "degrade": "mild",
        },
    },
    {
        "id": "casia_online",
        "label": "CASIA Online Strokes",
        "config": {
            "domain": "casia_online",
            "pen": "gel",
            "stroke_scale": "fine",
            "ruling": "ruled",
            "bleed": "light",
            "curl": "mild",
            "clutter": "finger_shadow",
            "annotations": "off",
            "degrade": "mild",
        },
    },
    {
        "id": "asemic_cursive",
        "label": "Asemic Pseudo-Script",
        "config": {
            "domain": "asemic",
            "pen": "ballpoint",
            "stroke_scale": "medium",
            "ruling": "dots",
            "bleed": "light",
            "curl": "mild",
            "clutter": "stains_creases",
            "annotations": "on",
            "degrade": "mild",
        },
    },
    {
        "id": "v2_yellow_dense_grid",
        "label": "v2: Dense Grid + Fabric (wild_05/19)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "faint_pencil",
            "stroke_scale": "fine",
            "ruling": "dense_grid",
            "bleed": "off",
            "curl": "mild",
            "clutter": "woven_fabric",
            "annotations": "on",
            "degrade": "mild",
        },
    },
    {
        "id": "v2_printed_table",
        "label": "v2: Printed Table & Stamps (wild_07/26)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "printed_table",
            "bleed": "light",
            "curl": "mild",
            "clutter": "printed_furniture",
            "annotations": "on",
            "degrade": "mild",
        },
    },
    {
        "id": "v2_binder_index",
        "label": "v2: Binder Holes & Index Card (wild_03/21)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "index_card",
            "bleed": "off",
            "curl": "mild",
            "clutter": "binder_stacked",
            "annotations": "on",
            "degrade": "mild",
        },
    },
    {
        "id": "v2_digital_tablet",
        "label": "v2: Digital Tablet + UI Chrome (wild_27)",
        "config": {
            "domain": "digital_notes",
            "pen": "stylus",
            "stroke_scale": "medium",
            "ruling": "blank",
            "bleed": "off",
            "curl": "off",
            "clutter": "ui_chrome",
            "annotations": "on",
            "degrade": "clean_digital",
        },
    },
    {
        "id": "v2_shaded_niqqud",
        "label": "v2: Shaded Bands + Niqqud (wild_10)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "graphite",
            "stroke_scale": "medium",
            "ruling": "shaded_bands",
            "bleed": "off",
            "curl": "mild",
            "clutter": "printed_furniture",
            "annotations": "off",
            "degrade": "mild",
        },
    },
    {
        "id": "v3_micro_zoomed_out",
        "label": "v3: Micro Zoomed-Out Script (wild_15)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "micro",
            "ruling": "blank",
            "bleed": "light",
            "curl": "mild",
            "clutter": "stains_creases",
            "annotations": "off",
            "degrade": "mild",
        },
    },
    {
        "id": "v3_micro_ledger_coil",
        "label": "v3: Micro Ledger + Big Title & Coil (wild_23/26/30)",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "micro",
            "ruling": "printed_table",
            "bleed": "off",
            "curl": "mild",
            "clutter": "binder_stacked",
            "annotations": "off",
            "degrade": "mild",
        },
    },
    {
        "id": "exp_3d_unfolded_fold",
        "label": "3D Exp: Unfolded Crease + Table/Floor",
        "config": {
            "domain": "hebrew_hand",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "ruled_hanging",
            "bleed": "light",
            "curl": "off",
            "clutter": "woven_fabric",
            "annotations": "off",
            "degrade": "mild",
            "composition": "full_dense",
            "page_3d": "unfolded_fold",
            "bg_depth": "table_and_floor",
        },
    },
    {
        "id": "exp_3d_rolled_corner",
        "label": "3D Exp: Rolled Corner + Cover",
        "config": {
            "domain": "hebrew_hand",
            "pen": "gel",
            "stroke_scale": "fine",
            "ruling": "ruled",
            "bleed": "off",
            "curl": "off",
            "clutter": "stationery_cover",
            "annotations": "off",
            "degrade": "mild",
            "composition": "full_dense",
            "page_3d": "rolled_corner",
            "bg_depth": "table",
        },
    },
    {
        "id": "exp_3d_arch_far_floor",
        "label": "3D Exp: Curved Sheet + Far Floor",
        "config": {
            "domain": "math_notes",
            "pen": "ballpoint",
            "stroke_scale": "fine",
            "ruling": "dense_grid",
            "bleed": "off",
            "curl": "off",
            "clutter": "woven_fabric",
            "annotations": "off",
            "degrade": "mild",
            "composition": "full_dense",
            "page_3d": "combo",
            "bg_depth": "far_floor",
        },
    },
]


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode("ascii")


def _rgba_overlay(mask_f32: np.ndarray, rgb: tuple[int, int, int], gain: float = 1.0) -> Image.Image:
    h, w = mask_f32.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = rgb[0]
    rgba[:, :, 1] = rgb[1]
    rgba[:, :, 2] = rgb[2]
    rgba[:, :, 3] = np.clip(mask_f32 * gain * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _alpha_gray_image(alpha: np.ndarray) -> Image.Image:
    gray = np.clip((1.0 - alpha) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(gray, mode="L")


def _render_annotated(raster: Image.Image, boxes: list[dict]) -> Image.Image:
    img = raster.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    palette = [(220, 38, 38), (217, 119, 6), (37, 99, 235), (147, 51, 234), (13, 148, 136)]
    for i, b in enumerate(boxes):
        col = palette[i % len(palette)]
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        draw.rectangle((x0, y0, x1, y1), outline=col, width=2)
        tag = f"#{i + 1}" + (f" {b['tag']}" if b.get("tag") else "")
        ty = max(0, y0 - 14)
        tw = max(20, len(tag) * 6 + 6)
        draw.rectangle((x0, ty, min(img.width - 1, x0 + tw), min(img.height - 1, ty + 14)), fill=col)
        draw.text((x0 + 3, ty + 1), tag, fill=(255, 255, 255))
    return img


def config_from_mapping(data: dict) -> SynthConfig:
    def get_str(key: str, default: str) -> str:
        val = data.get(key, default)
        if isinstance(val, list):
            val = val[0] if val else default
        return str(val)

    def get_int(key: str, default: int) -> int:
        val = data.get(key, default)
        if isinstance(val, list):
            val = val[0] if val else default
        return int(val)

    return SynthConfig(
        seed=get_int("seed", 42),
        size=get_int("size", 384),
        domain=get_str("domain", "mixed"),
        pen=get_str("pen", "auto"),
        stroke_scale=get_str("stroke_scale", "auto"),
        ruling=get_str("ruling", "auto"),
        bleed=get_str("bleed", "auto"),
        curl=get_str("curl", "auto"),
        clutter=get_str("clutter", "auto"),
        annotations=get_str("annotations", "auto"),
        degrade=get_str("degrade", "auto"),
        composition=get_str("composition", "patch"),
        exotic_split=get_str("exotic_split", "train"),
        page_3d=get_str("page_3d", "auto"),
        bg_depth=get_str("bg_depth", "auto"),
    ).validate()


def build_sample_payload(cfg: SynthConfig) -> dict:
    t0 = time.perf_counter()
    res = generate_patch(cfg)
    gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    alpha_overlay = _rgba_overlay(res["alpha_gt"], (16, 185, 129), gain=1.0)
    alpha_gray = _alpha_gray_image(res["alpha_gt"])
    skel_overlay = _rgba_overlay(res["skel_gt"], (239, 68, 68), gain=1.0)
    dist_overlay = _rgba_overlay(res["distractor_gt"], (245, 158, 11), gain=0.85)

    return {
        "config": res["config"],
        "resolved": res["resolved"],
        "gen_ms": gen_ms,
        "raster": _data_url(res["raster"]),
        "alpha_overlay": _data_url(alpha_overlay),
        "alpha_gray": _data_url(alpha_gray),
        "skel_overlay": _data_url(skel_overlay),
        "distractor_overlay": _data_url(dist_overlay),
    }


def build_stage1_sample_payload(q: dict) -> dict:
    """Generate a full-page Stage 1 synthetic sample with ink_region, page_mask, decoy_mask & ROI previews."""
    def _one(key: str, default: str) -> str:
        val = q.get(key, default)
        if isinstance(val, list):
            val = val[0] if val else default
        return str(val)

    seed = int(_one("seed", "101"))
    bucket = _one("bucket", "640x480")
    if "x" in bucket:
        bh_s, bw_s = bucket.lower().split("x", 1)
        th, tw = int(bh_s), int(bw_s)
    else:
        th, tw = 640, 480
    th = max(256, min(896, (th // 32) * 32))
    tw = max(256, min(896, (tw // 32) * 32))

    comp = _one("composition", "auto")
    comp_arg = None if comp in ("auto", "patch", "") else comp
    domain = _one("domain", "mixed")
    clutter = _one("clutter", "auto")
    page_3d = _one("page_3d", "auto")
    pen = _one("pen", "auto")
    ruling = _one("ruling", "auto")
    tex_split = _one("texture_split", "train")

    def _tri(val: str) -> bool | None:
        if val == "on":
            return True
        if val == "off":
            return False
        return None

    force_decoy = _tri(_one("force_decoy", "auto"))
    force_thumb = _tri(_one("force_thumb", "auto"))

    t0 = time.perf_counter()
    s = generate_stage1_sample(
        seed=seed,
        target_h=th,
        target_w=tw,
        texture_split=tex_split,
        exotic_split="train",
        composition=comp_arg,
        domain=domain,
        clutter=clutter,
        page_3d=page_3d,
        pen=pen,
        ruling=ruling,
        force_thumb=force_thumb,
        force_decoy=force_decoy,
        allow_rot90=False,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    rgb_u8 = s["rgb_u8"]
    reg = s["ink_region"][0].numpy()
    core = s["ink_core"][0].numpy()
    pm = s["page_mask"][0].numpy()
    dec = s["decoy_mask"][0].numpy()
    rois = extract_ink_rois(reg, thresh=0.25, pad_px=24)

    comb = render_stage1_overlay(rgb_u8, reg, pm, rois=rois, thresh=0.25)
    if dec.any():
        arr = np.asarray(comb, dtype=np.uint8).copy()
        m = dec > 0.5
        arr[m] = (arr[m].astype(np.float32) * 0.62 + np.array([255.0, 82.0, 42.0]) * 0.38).astype(np.uint8)
        comb = Image.fromarray(arr)

    return {
        "stage": "stage1",
        "width": tw,
        "height": th,
        "seed": seed,
        "gen_ms": elapsed_ms,
        "meta": {
            **s["meta"],
            "n_rois": len(rois),
            "decoy_pct": round(float(dec.mean()) * 100.0, 2),
            "size": f"{tw}×{th}",
        },
        "rois": rois,
        "raster": _data_url(Image.fromarray(rgb_u8, mode="RGB")),
        "combined_roi_overlay": _data_url(comb),
        "ink_region_overlay": _data_url(_rgba_overlay(reg, (34, 210, 115), gain=0.72)),
        "page_mask_overlay": _data_url(_rgba_overlay(pm, (14, 165, 233), gain=0.45)),
        "decoy_overlay": _data_url(_rgba_overlay(dec, (249, 115, 22), gain=0.82)),
        "ink_core_overlay": _data_url(_rgba_overlay(core, (220, 38, 38), gain=0.95)),
    }


def _normalize_boxes(raw_boxes: list, size: int) -> list[dict]:
    clean = []
    for item in raw_boxes or []:
        if not isinstance(item, dict):
            continue
        x0 = max(0, min(size - 1, int(round(float(item.get("x0", 0))))))
        y0 = max(0, min(size - 1, int(round(float(item.get("y0", 0))))))
        x1 = max(0, min(size, int(round(float(item.get("x1", 0))))))
        y1 = max(0, min(size, int(round(float(item.get("y1", 0))))))
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        clean.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "x0_norm": round(x0 / size, 4),
                "y0_norm": round(y0 / size, 4),
                "x1_norm": round(x1 / size, 4),
                "y1_norm": round(y1 / size, 4),
                "tag": str(item.get("tag", "")).strip()[:40],
                "remark": str(item.get("remark", "")).strip()[:1000],
            }
        )
    return clean


def save_feedback(payload: dict, feedback_dir: Path = FEEDBACK_DIR) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("Missing sample config")
    cfg = config_from_mapping(payload["config"])
    general_remark = str(payload.get("general_remark", "")).strip()[:4000]
    boxes = _normalize_boxes(payload.get("boxes", []), cfg.size)
    if not boxes and not general_remark:
        raise ValueError("Add at least one bounding box or a text remark before saving")

    res = generate_patch(cfg)
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    sample_id = f"{stamp}_s{cfg.seed}_{uuid.uuid4().hex[:4]}"

    samples_dir = feedback_dir / "samples"
    sample_dir = samples_dir / sample_id
    jsonl_path = feedback_dir / "feedback.jsonl"

    alpha_u8 = np.clip(res["alpha_gt"] * 255.0, 0, 255).round().astype(np.uint8)
    skel_u8 = np.clip(res["skel_gt"] * 255.0, 0, 255).round().astype(np.uint8)
    dist_u8 = np.clip(res["distractor_gt"] * 255.0, 0, 255).round().astype(np.uint8)

    alpha_overlay = _rgba_overlay(res["alpha_gt"], (16, 185, 129), gain=1.0)
    alpha_gray = _alpha_gray_image(res["alpha_gt"])
    skel_overlay = _rgba_overlay(res["skel_gt"], (239, 68, 68), gain=1.0)
    dist_overlay = _rgba_overlay(res["distractor_gt"], (245, 158, 11), gain=0.85)
    annotated = _render_annotated(res["raster"], boxes)

    rel_base = f"samples/{sample_id}"
    record = {
        "id": sample_id,
        "created_at": now.isoformat(),
        "config": res["config"],
        "resolved": res["resolved"],
        "general_remark": general_remark,
        "boxes": boxes,
        "files": {
            "raster": f"{rel_base}/raster.png",
            "annotated": f"{rel_base}/annotated.png",
            "alpha_gt": f"{rel_base}/alpha_gt.png",
            "alpha_gray": f"{rel_base}/alpha_gray.png",
            "alpha_overlay": f"{rel_base}/alpha_overlay.png",
            "skel_gt": f"{rel_base}/skel_gt.png",
            "skel_overlay": f"{rel_base}/skel_overlay.png",
            "distractor_gt": f"{rel_base}/distractor_gt.png",
            "distractor_overlay": f"{rel_base}/distractor_overlay.png",
        },
    }

    with _LOCK:
        sample_dir.mkdir(parents=True, exist_ok=True)
        res["raster"].save(sample_dir / "raster.png")
        annotated.save(sample_dir / "annotated.png")
        Image.fromarray(alpha_u8, mode="L").save(sample_dir / "alpha_gt.png")
        alpha_gray.save(sample_dir / "alpha_gray.png")
        alpha_overlay.save(sample_dir / "alpha_overlay.png")
        Image.fromarray(skel_u8, mode="L").save(sample_dir / "skel_gt.png")
        skel_overlay.save(sample_dir / "skel_overlay.png")
        Image.fromarray(dist_u8, mode="L").save(sample_dir / "distractor_gt.png")
        dist_overlay.save(sample_dir / "distractor_overlay.png")
        (sample_dir / "meta.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def list_feedback(feedback_dir: Path = FEEDBACK_DIR) -> list[dict]:
    jsonl_path = feedback_dir / "feedback.jsonl"
    if not jsonl_path.is_file():
        return []
    items = []
    with _LOCK:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    items.reverse()
    return items


def get_feedback_item(sample_id: str, feedback_dir: Path = FEEDBACK_DIR) -> dict:
    if not _SAFE_ID.match(sample_id):
        raise ValueError("Invalid feedback sample id")
    meta_path = feedback_dir / "samples" / sample_id / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Feedback sample {sample_id!r} not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def delete_feedback_item(sample_id: str, feedback_dir: Path = FEEDBACK_DIR) -> bool:
    if not _SAFE_ID.match(sample_id):
        raise ValueError("Invalid feedback sample id")
    jsonl_path = feedback_dir / "feedback.jsonl"
    sample_dir = feedback_dir / "samples" / sample_id
    removed = False
    with _LOCK:
        if jsonl_path.is_file():
            kept = []
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("id") == sample_id:
                    removed = True
                else:
                    kept.append(json.dumps(rec, ensure_ascii=False))
            jsonl_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        if sample_dir.is_dir():
            shutil.rmtree(sample_dir)
            removed = True
    return removed


@lru_cache(maxsize=1)
def _arch_model() -> InkSepUNet:
    return InkSepUNet()


@lru_cache(maxsize=1)
def _arch_stage1_model() -> InkRegionDetector:
    return InkRegionDetector(fpn_dim=128, pretrained_backbone=False, drop_path_rate=0.0)


def describe_orli_architecture(input_h: int = 1920, input_w: int = 1440) -> dict:
    """Return an interactive graph spec for ORLI v6 (Base ORLI + 9-ch R_lum Front-End + Multi-Scale Cutout Head).

    Includes the untouched base ORLI modules (148.59M params) plus both sets of additions
    clearly flagged with ``added_cutout=True``:
      1. Shadow-flattening front-end: OrliEncoderInputPrep + split RlumStem (+9.2K params)
      2. Single-pass multi-scale cutout head: rlum_ms LocalLogContrastStem (12->48 ch) + InkMaskFPNHead
         (+658K params, binary-halo distractor loss) + CC-Aware Viterbi Seam Carver
    """
    h = max(256, min(2048, (int(input_h) // 32) * 32))
    w = max(256, min(2048, (int(input_w) // 32) * 32))
    h2, w2 = h // 2, w // 2
    h4, w4 = h // 4, w // 4
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16
    h32, w32 = h // 32, w // 32
    # Neck output_ds_factors = (1, 2, 2) applied to (1/8, 1/16, 1/32)
    m0_h, m0_w = h8, w8
    m1_h, m1_w = h16 // 2, w16 // 2
    m2_h, m2_w = h32 // 2, w32 // 2
    mem_tokens = m0_h * m0_w + m1_h * m1_w + m2_h * m2_w

    base_params = 148_585_817
    rlum_extra_params = 9_216
    cutout_stem_params = 26_112
    cutout_fpn_params = 631_585
    try:
        import torch.nn as _nn
        from orli_ft.model import InkMaskFPNHead, RlumStem

        _s = RlumStem(_nn.Conv2d(3, 96, kernel_size=4, stride=4), extra_channels=6)
        rlum_extra_params = sum(p.numel() for p in _s.extra_conv.parameters())
        _m = InkMaskFPNHead(neck_dim=256, num_neck_levels=3, stage0_dim=96, stem_mode="rlum_ms")
        cutout_stem_params = sum(p.numel() for p in _m.detail_stem.parameters())
        cutout_fpn_params = sum(p.numel() for p in _m.parameters()) - cutout_stem_params
    except Exception:
        pass
    cutout_total_params = cutout_stem_params + cutout_fpn_params
    added_total_params = rlum_extra_params + cutout_total_params
    total_params = base_params + added_total_params

    def pct(n: int) -> float:
        return round(100.0 * n / total_params, 2)

    nodes = [
        {
            "id": "orli_input",
            "name": "Whole-Page Resize & Normalize",
            "short": "Resize RGB",
            "kind": "Input",
            "stage": "input",
            "scale": "1/1",
            "in_shape": "[B, 3, H_orig, W_orig]",
            "out_shape": f"[B, 3, {h}, {w}]",
            "params": 0,
            "role": "Resizes any page photo or scan to ORLI's fixed encoder resolution and applies ImageNet normalization.",
            "ops": [
                f"PIL / torchvision Resize([{h}, {w}]) (direct H×W resize; no padding)",
                "Scale to [0, 1] float32 / bfloat16",
                "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
            ],
            "why": "Fixed spatial dimensions keep the hybrid neck's 2D sin-cos positional embeddings and encoder KV-cache sequence length constant across arbitrary page sizes; baseline coordinates are predicted in normalized [0, 1] space and rescaled back to (W_orig, H_orig) at output.",
        },
        {
            "id": "orli_rlum_prep",
            "name": "OrliEncoderInputPrep + Split RlumStem (+ADDED in v4)",
            "short": "9-ch R_lum Prep + Stem",
            "kind": "Added · v4",
            "added_cutout": True,
            "added_badge": "+ ADDED · v4",
            "added_banner": "+ ADDED ON TOP OF BASE ORLI (v4) · Shadow-flattening encoder front-end with exact Step-0 warm-start parity from 3-ch orli_base",
            "stage": "input",
            "scale": "1/1 → 1/4",
            "in_shape": f"[B, 3, {h}, {w}]",
            "out_shape": f"9-ch → [B, 96, {h4}, {w4}]",
            "params": rlum_extra_params,
            "role": "ADDED ON TOP OF BASE ORLI (v4): Computes InkSep-style 9-channel [norm_RGB, ΔI, centered R_lum] cues BEFORE ConvNeXtV2 and feeds them through a split patchify stem (pretrained rgb_conv + zero-initialized extra_conv) so both baselines and ink masks see ink inside dark curved gutter/cast shadows.",
            "ops": [
                "Recover RGB ∈ [0, 1] in FP32 from ImageNet-normalized input (zero caller API change)",
                "ΔI = log(G₁₈(RGB)+1e−3) − log(RGB+1e−3) clamped [-2.5, 4.0] (blurred at 1/2 res σ=9, reflect-padded)",
                "R_lum = ((RGB / (G₈₀(L)+0.04)).clamp(0, 1.5) − 1.0) / 0.25 (blurred at 1/4 res σ=20, reflect-padded)",
                "Split RlumStem: pretrained rgb_conv(3→96, 4×4 s=4) + zero-init extra_conv(6→96, 4×4 s=4, +9,216 params)",
                "v4 training regime: extra_conv gets 3.0× LR, rgb_conv + Stage 0 get 0.25× LR, Stages 1–3 stay frozen",
            ],
            "why": "On raw RGB, dark curved spine shadows (like 0_p1.jpg top-left) blinded both the ink mask and fine-tuned baselines. Splitting the stem gives bit-for-bit Step-0 identity with orli_base while letting AdamW assign independent LR/moments to the new R_lum/ΔI channels without catastrophic forgetting.",
        },
        {
            "id": "orli_enc_stem",
            "name": "ConvNeXtV2-Tiny Stages 0–1 (1/4 → 1/8)",
            "short": "ConvNeXtV2 S0–S1",
            "kind": "Encoder",
            "stage": "enc1",
            "scale": "1/8",
            "in_shape": f"[B, 96, {h4}, {w4}]",
            "out_shape": f"[B, 192, {h8}, {w8}]",
            "params": 1_241_088,
            "role": "High-resolution feature extractor preserving thin baseline ink strokes, ascenders/descenders, and tight inter-line gaps. In v4, Stage 0 adapts gently (0.25× LR) to merge R_lum cues while Stage 1 stays frozen.",
            "ops": [
                f"Base rgb_conv + LayerNorm2d → [B, 96, {h4}, {w4}] (summed with v4 extra_conv in RlumStem)",
                f"Stage 0: 3 × ConvNeXtV2Block(96, 7×7 dwconv, GRN) → [+ADDED 1/4 tap to InkMaskFPNHead · trainable in v4 deep-freeze]",
                f"Downsample 2×2 s=2 (96→192) + Stage 1: 3 × ConvNeXtV2Block(192) → 1/8 tap to Neck [frozen in v4 deep-freeze]",
            ],
            "why": "Base ORLI taps out_indices=(1, 2, 3) (strides 8, 16, 32). Exposing Stage 0 (stride 4) gives InkMaskFPNHead high-res backbone features AND provides direct pixel-level gradient supervision back into v4's RlumStem while keeping 99.1% of the pretrained encoder (Stages 1–3) locked.",
        },
        {
            "id": "orli_enc_s2",
            "name": "ConvNeXtV2-Tiny Stage 2 (1/16)",
            "short": "ConvNeXtV2 S2 · 1/16",
            "kind": "Encoder",
            "stage": "enc2",
            "scale": "1/16",
            "in_shape": f"[B, 192, {h8}, {w8}]",
            "out_shape": f"[B, 384, {h16}, {w16}]",
            "params": 11_137_152,
            "role": "Mid-level 9-block backbone stage capturing horizontal word bands, diacritics, and line spacing.",
            "ops": [
                "LayerNorm2d + Conv 2×2 stride 2 (192→384)",
                "9 × ConvNeXtV2Block(384, 7×7 dwconv, 4× MLP, Global Response Norm)",
            ],
            "why": "Large 7×7 depthwise kernels + GRN capture full word-level structure across scripts (Hebrew, Latin, Arabic, Coptic, East Asian) without saturating features.",
        },
        {
            "id": "orli_enc_s3",
            "name": "ConvNeXtV2-Tiny Stage 3 (1/32)",
            "short": "ConvNeXtV2 S3 · 1/32",
            "kind": "Encoder",
            "stage": "enc3",
            "scale": "1/32",
            "in_shape": f"[B, 384, {h16}, {w16}]",
            "out_shape": f"[B, 768, {h32}, {w32}]",
            "params": 15_486_720,
            "role": "Deepest semantic backbone stage capturing columns, marginalia, headers, and paragraph geometry.",
            "ops": [
                "LayerNorm2d + Conv 2×2 stride 2 (384→768)",
                "3 × ConvNeXtV2Block(768, 7×7 dwconv, 4× MLP, GRN)",
            ],
            "why": "Provides compact coarse tokens (60×45 at 1920×1440) where global 2D self-attention is cheap enough to reason across the entire page.",
        },
        {
            "id": "orli_neck_aifi",
            "name": "OrliHybridNeck · 1/32 2D Self-Attention (AIFI)",
            "short": "Neck 2D Attn (1/32)",
            "kind": "Bottleneck",
            "stage": "neck",
            "scale": "1/32",
            "in_shape": f"S1/S2/S3 → [B, 256, {h32}, {w32}]",
            "out_shape": f"[B, 256, {h32}, {w32}]",
            "params": 1_135_360,
            "role": "Projects all 3 encoder scales to 256 ch and runs global 2D self-attention on the 1/32 feature map.",
            "ops": [
                "1×1 Conv + GroupNorm projections: 192/384/768 → 256 ch",
                "SpatialTransformerEncoder (1 layer, 8 heads, FFN 1024, GELU)",
                "2D Sin-Cos positional embedding injected on Q & K",
            ],
            "why": "RT-DETR / D-FINE style intra-scale attention lets every page region see columns, gutters, and headers globally before fusing back down to finer scales.",
        },
        {
            "id": "orli_neck_fpn",
            "name": "OrliHybridNeck · FPN + PAN Multi-Scale Fusion",
            "short": "Neck FPN + PAN",
            "kind": "Preprocessor",
            "stage": "neck",
            "scale": "1/8..1/32",
            "in_shape": f"3 scales × 256 ch",
            "out_shape": f"3 fused maps × 256 ch",
            "params": 13_643_776,
            "role": "Bidirectional top-down (FPN) and bottom-up (PAN) convolutional fusion across 1/8, 1/16, and 1/32 scales.",
            "ops": [
                "Top-down FPN: 1×1 lateral conv + nearest upsample + concat + FusionConvBlock(depth=2)",
                "Bottom-up PAN: 3×3 stride-2 downsample + concat + FusionConvBlock(depth=2)",
                "GroupNorm + SiLU throughout (batch-size independent)",
            ],
            "why": "Combines global page-order semantics from 1/32 with sharp spatial line positions from 1/8 so both the decoder and local refiner see aligned multi-scale cues.",
        },
        {
            "id": "orli_neck_mem",
            "name": "Visual Memory Tokenizer (Multi-Scale)",
            "short": "Visual Memory",
            "kind": "Attention Gate",
            "stage": "neck",
            "scale": "Multi",
            "in_shape": f"3 × [B, 256, H_i, W_i]",
            "out_shape": f"[B, {mem_tokens:,}, 576]",
            "params": 579_264,
            "role": "Builds the flattened multi-scale visual memory sequence attended by the autoregressive decoder and sampled by the local refiner.",
            "ops": [
                f"Output downsample factors (1×, 2×, 2×) → ({m0_h}×{m0_w}, {m1_h}×{m1_w}, {m2_h}×{m2_w})",
                "1×1 Conv projection: 256 → 576 (decoder_embed_dim)",
                "Add 2D sin-cos PE + learned 3-level embeddings → concat along sequence dim",
            ],
            "why": "Encodes the page ONCE per image (cached in cross-attention K/V caches), so generating 30–100+ lines autoregressively only runs lightweight single-token decoder steps.",
        },
        {
            "id": "orli_tok_embed",
            "name": "CurveTokenEmbedding (Autoregressive Prompt)",
            "short": "Line Prompt Embed",
            "kind": "Preprocessor",
            "stage": "dec",
            "scale": "Seq",
            "in_shape": "[B, S, 4 + 21]",
            "out_shape": "[B, S, 576]",
            "params": 14_400,
            "role": "Turns each previously emitted baseline into the next decoder input token (step 0 begins with [BOS, 0…]).",
            "ops": [
                "Token class one-hot (4d: PAD=0, BOS=1, EOS=2, LINE=3) → Linear(4→576)",
                "Previous 21D local-frame curve vector → Linear(21→576)",
                "Sum token + curve embeddings → [B, S, 576]",
            ],
            "why": "Feeding the exact geometry of every previously detected line lets the causal decoder know which lines are already covered and which line comes next in reading order.",
        },
        {
            "id": "orli_decoder",
            "name": "12-Layer Llama-Style Cross-Attention Decoder",
            "short": "12L Fusion Decoder",
            "kind": "Decoder",
            "stage": "dec",
            "scale": "Seq",
            "in_shape": f"[B, S, 576] + Mem [{mem_tokens:,}]",
            "out_shape": "4 × [B, S, 576] (L3/6/9/12)",
            "params": 84_964_440,
            "role": "Autoregressively predicts the reading-order sequence of lines via causal self-attention over past lines and cross-attention over visual memory.",
            "ops": [
                "12 × FusionLayer: Gated Cross-Attention (to Visual Memory) + Causal GQA Self-Attention (9 Q / 3 KV heads, 1D RoPE up to 768 lines)",
                "SwiGLU MLP (576 → 1536 → 576) + RMSNorm",
                "KV-cached encoder & decoder states; taps hidden states at layers [2, 5, 8, 11] (4 depths)",
            ],
            "why": "Carries 57% of ORLI's parameters. Emitting lines sequentially with causal self-attention makes reading order an end-to-end learned sequence prediction (handling columns, headers, and RTL column order) rather than a fragile post-hoc sort.",
        },
        {
            "id": "orli_anchors_iter",
            "name": "CurveRegressionHead · 8-Anchor + 4-Stage Refinement",
            "short": "Anchor + 4× Refine",
            "kind": "Output Head",
            "stage": "head",
            "scale": "Seq",
            "in_shape": "4 × [B, S, 576]",
            "out_shape": "Curve [B, S, 21] + Cls [B, S, 4]",
            "params": 17_129_388,
            "role": "Selects one of 8 k-center baseline anchors, iteratively refines the 21D local-frame curve across 4 decoder depths, and predicts LINE vs EOS.",
            "ops": [
                "Anchor classifier (576→8): picks from 8 k-center priors (6 horizontal L→R, 2 vertical T→B)",
                "4 × Iterative refinement MLPs: c_{k+1} = σ(σ⁻¹(c_k) + Δc_k) in logit space",
                "Token head (576→4): predicts LINE (continue) or EOS (stop page)",
            ],
            "why": "DETR/D-FINE style iterative inverse-sigmoid refinement converges to accurate baseline geometry much faster than single-shot regression. Note: Zenodo June weights were trained with bf16 inverse-sigmoid clamping (requires orli@7996f29 + bf16-true).",
        },
        {
            "id": "orli_local_refine",
            "name": "Local Feature Sampler & Refiner",
            "short": "Local Curve Refiner",
            "kind": "Output Head",
            "stage": "head",
            "scale": "Multi",
            "in_shape": "Curve [B, S, 21] + Mem",
            "out_shape": "Refined Curve [B, S, 21]",
            "params": 3_254_229,
            "role": "Samples visual memory bilinearly right along the 16 predicted points of the baseline to snap micro-alignment onto the actual ink.",
            "ops": [
                "Decode 21D local-frame curve → 16 normalized (x, y) sample points",
                "F.grid_sample across all 3 visual memory scales → 48 local visual tokens",
                "Single-query MultiheadAttention + MLP residual offset Δc in inverse-sigmoid space",
            ],
            "why": "Coarse global cross-attention locates the right line in reading order; sampling directly along the 16 curve points gives sub-line visual feedback to fix slight vertical drift or curved baselines.",
        },
        {
            "id": "orli_output",
            "name": "Ordered 16-Point Baseline Polylines",
            "short": "Ordered Baselines",
            "kind": "Output Head",
            "stage": "output",
            "scale": "1/1",
            "in_shape": "Refined Curve [N, 21]",
            "out_shape": "N × 16 pts [N, 16, 2]",
            "params": 0,
            "role": "Decodes each 21D vector (cx, cy, L/√2, sin θ, cos θ, d₀..d₁₅) into 16 (x, y) pixel points scaled to (W_orig, H_orig) in predicted reading order.",
            "ops": [
                "Local-frame decode: p_i = c + (s_i − 0.5)·L·u + d_i·n  (s_i ∈ [0, 1], 16 pts)",
                "Clamp [0, 1] × (W_orig, H_orig) → integer pixel coordinates",
                "Stops when EOS fires (or at max_predicted_lines); feeds curve back to step t+1",
            ],
            "why": "Every emitted line is stored in exact model generation order (reading order). Intra-line point direction (L→R for horizontal, T→B for vertical) follows the PAGE XML/ALTO training convention rather than script writing direction.",
        },
        {
            "id": "orli_cutout_stem",
            "name": "LocalLogContrast rlum_ms Stem (12→48 ch · 1/2 Res · ADDED for Cutout)",
            "short": "rlum_ms Stem (12→48)",
            "kind": "Added · v5/v6",
            "added_cutout": True,
            "added_badge": "+ ADDED · v5/v6",
            "stage": "cutout",
            "scale": "1/2",
            "in_shape": f"[B, 3, {h}, {w}] + enc R_lum",
            "out_shape": f"[B, 48, {h2}, {w2}]",
            "params": cutout_stem_params,
            "role": "ADDED ON TOP OF ORLI (upgraded in v5/v6): Multi-scale 12-channel detail stem reusing the encoder's wide shadow-flattening R_lum (G₈₀) and stroke ΔI (G₁₈) while adding a crisp micro-edge ΔI (G₅) cue to separate faint pencil nibs from diffused paper bleed-through.",
            "ops": [
                "12-ch perceptual cues: RGB (3) + micro-edge ΔI(G₅) (3) + stroke ΔI(G₁₈) (3) + shared shadow-canceling R_lum(G₈₀) (3)",
                f"Conv 3×3 stride-2 (12→48) + GroupNorm + GELU + Conv 3×3 (48→48) → [B, 48, {h2}, {w2}]",
                "Zero duplicate wide blur: shares OrliEncoderInputPrep's cached G₈₀ R_lum & G₁₈ ΔI tensors",
            ],
            "why": "ConvNeXtV2's 4×4 patchify stem starts at stride 4 (480×360), blurring 1–2px inter-row gutters and faint strokes. The 26.1K-param 12→48 ch rlum_ms stem preserves razor-sharp 960×720 nib edges (lifting Mask IoU from 80.0% in v4 to 86.3% in v6) without a separate InkSep backbone.",
        },
        {
            "id": "orli_cutout_fpn",
            "name": "InkMaskFPNHead · Bleed-Aware α_ink Decoder (ADDED for Cutout)",
            "short": "InkMaskFPNHead (α_ink)",
            "kind": "Added · Cutout",
            "added_cutout": True,
            "added_badge": "+ ADDED · CUTOUT",
            "stage": "cutout",
            "scale": "1/2",
            "in_shape": f"Neck(1/8..1/32) + S0(1/4) + Stem(1/2)",
            "out_shape": f"α_ink [B, 1, {h2}, {w2}]",
            "params": cutout_fpn_params,
            "role": "ADDED ON TOP OF ORLI: Top-down FPN decoder merging HybridNeck semantics with ConvNeXtV2 Stage 0 (1/4) and rlum_ms (1/2, 48 ch) to predict foreground α_ink in the same forward pass. Trained in v5/v6 with binary 3×3 ink-halo protected distractor loss, faint-ink/shadow rebalance, and human-calibrated bleed physics.",
            "ops": [
                f"Project & fuse OrliHybridNeck pyramid (1/8, 1/16, 1/32 · 256→96 ch) at [B, 96, {h8}, {w8}]",
                f"Upsample 2× + concat Stage 0 tap (96→64 ch) + Residual 3×3 GN-GELU block → [B, 96, {h4}, {w4}]",
                f"Upsample 2× + concat rlum_ms stem (48 ch) + 2× 3×3 refinement → Conv 1×1 → α_ink [B, 1, {h2}, {w2}]",
                "v6 training: --detach-mask-neck + 3×3 binary-halo distractor penalty + 16× empty-page cls_loss floor + calibrated non-uniform bleed",
            ],
            "why": "Replaces standalone InkSep Stage 1+2 using only +658K params (+0.44% of ORLI). Binary 3×3 halo protection prevents adjacent bleed/rulings from eroding faint strokes, while the 16× empty-page cls_loss floor eliminates premature BOS→EOS collapse.",
        },
        {
            "id": "orli_cutout_viterbi",
            "name": "CC-Aware Viterbi Seam Carver (ADDED for Cutout Polygons)",
            "short": "CC-Viterbi Cutout Polygons",
            "kind": "Added · Cutout",
            "added_cutout": True,
            "added_badge": "+ ADDED · CUTOUT",
            "stage": "cutout",
            "scale": "1/1",
            "in_shape": f"Baselines [N,16,2] + α_ink [{h2}×{w2}]",
            "out_shape": "N × 48-pt Tight Curved Polygons",
            "params": 0,
            "role": "ADDED POST-PROCESSOR (orli_ft/seam_polygon.py · ~12 ms CPU): Fuses ORLI's ordered baselines with InkMaskFPNHead's α_ink map to carve strictly non-overlapping, ink-hugging curved cutout polygons around Hebrew ascenders/descenders.",
            "ops": [
                "Connected-component stroke ownership on α_ink ≥ 0.22 (assigns each ink CC to its baseline core)",
                "Baseline-warped Viterbi DP seam carving between adjacent rows with one-sided CC repulsion barriers (u₀=0.28)",
                "Ink-snapped outer envelopes + non-inflating clip bounds (no blank-line expansion, smooth short-line rims)",
            ],
            "why": "Pure geometric offset polygons clip long Hebrew descenders (ן, ף, ק) or tall ascenders (ל) and overlap on tight rows. CC-aware Viterbi routes gutters cleanly below line-i descenders and above line-(i+1) ascenders, cutting only bridging collisions at their thinnest ink neck.",
        },
    ]

    for n in nodes:
        n["param_pct"] = pct(int(n["params"]))

    edges = [
        # v4 Added R_lum + Delta_I encoder front-end (orange dashed)
        {"from": "orli_input", "to": "orli_rlum_prep", "kind": "cutout"},
        {"from": "orli_rlum_prep", "to": "orli_enc_stem", "kind": "cutout"},
        {"from": "orli_enc_stem", "to": "orli_enc_s2", "kind": "down"},
        {"from": "orli_enc_s2", "to": "orli_enc_s3", "kind": "down"},
        {"from": "orli_enc_stem", "to": "orli_neck_fpn", "kind": "skip"},
        {"from": "orli_enc_s2", "to": "orli_neck_fpn", "kind": "skip"},
        {"from": "orli_enc_s3", "to": "orli_neck_aifi", "kind": "main"},
        {"from": "orli_neck_aifi", "to": "orli_neck_fpn", "kind": "up"},
        {"from": "orli_neck_fpn", "to": "orli_neck_mem", "kind": "up"},
        {"from": "orli_neck_mem", "to": "orli_decoder", "kind": "gated_skip"},
        {"from": "orli_neck_mem", "to": "orli_local_refine", "kind": "gate"},
        {"from": "orli_tok_embed", "to": "orli_decoder", "kind": "main"},
        {"from": "orli_decoder", "to": "orli_anchors_iter", "kind": "head"},
        {"from": "orli_anchors_iter", "to": "orli_local_refine", "kind": "head"},
        {"from": "orli_local_refine", "to": "orli_output", "kind": "head"},
        {"from": "orli_local_refine", "to": "orli_tok_embed", "kind": "loop"},
        # Added Cutout Detection dataflow (clearly highlighted in orange dashed style)
        {"from": "orli_input", "to": "orli_cutout_stem", "kind": "cutout"},
        {"from": "orli_enc_stem", "to": "orli_cutout_fpn", "kind": "cutout"},
        {"from": "orli_neck_fpn", "to": "orli_cutout_fpn", "kind": "cutout"},
        {"from": "orli_cutout_stem", "to": "orli_cutout_fpn", "kind": "cutout"},
        {"from": "orli_cutout_fpn", "to": "orli_cutout_viterbi", "kind": "cutout"},
        {"from": "orli_output", "to": "orli_cutout_viterbi", "kind": "cutout"},
    ]

    return {
        "model_key": "orli",
        "name": "ORLI v6 · 9-ch R_lum Front-End + Multi-Scale Cutout Head (rlum_ms)",
        "subtitle": (
            f"Base ORLI ({base_params:,}) + R_lum Stem (+{rlum_extra_params:,}) + "
            f"rlum_ms Cutout FPN (+{cutout_total_params:,}) = +{added_total_params:,} (+{100.0 * added_total_params / base_params:.2f}%)"
        ),
        "input_h": h,
        "input_w": w,
        "total_params": total_params,
        "base_params": base_params,
        "added_rlum_params": rlum_extra_params,
        "added_cutout_params": cutout_total_params,
        "added_total_params": added_total_params,
        "fp16_mb": round(total_params * 2 / (1024 * 1024), 1),
        "nodes": nodes,
        "edges": edges,
    }


def describe_orient_heb_architecture(input_h: int = 768, input_w: int = 768) -> dict:
    """Return an interactive graph spec for Orient Heb (proposed Option B dual-stream orientation model).

    Pre-ORLI 4-way Hebrew page orientation classifier ({0°, 90°, 180°, 270°}) combining:
      - Stream 1 (Glance): Square letterboxed 9-ch R_lum ConvNeXtV2-Atto + aux α_ink FPN +
        directional margin projections + ink-bbox-relative CoordConv 8×8 RoI grid.
      - Stream 2 (Detail): Ink-guided K=10 native-resolution crops (6 interior + 4 block edges) ->
        shared ConvNeXtV2-Atto script CNN + gated Attention MIL pooling (+ optional 4-way TTA).
      - Fusion: Modality-dropout dual-stream MLP -> calibrated 4-way orientation + rotate once before ORLI.
    """
    side = max(384, min(1024, (int(max(input_h, input_w)) // 32) * 32))
    h, w = side, side
    h4, w4 = h // 4, w // 4
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16
    h32, w32 = h // 32, w // 32

    # Exact parameter counts for implemented OrientHebModel (ConvNeXtV2-Atto dual-stream, ~8.18M params)
    glance_enc_params = 3_390_640   # ConvNeXtV2-Atto (9-ch gated non-zero R_lum stem + 4 stages: 40/80/160/320)
    alpha_fpn_params = 110_817      # Lightweight 3-level FPN (1/16, 1/8, 1/4) -> 1-ch aux α_ink mask
    margin_proj_params = 96_896     # Noise-robust 5th/95th quantile 1D row/col ConvNet -> [B, 128]
    roi_grid_params = 492_416       # Ink-bbox CoordConv + 8×8 RoI-Align spatial grid encoder -> [B, 256]
    detail_cnn_params = 3_413_200   # Shared ConvNeXtV2-Atto (4-ch gated [ΔI_RGB, α_ink] + 2×2 quad proj) on K=12 crops
    mil_pool_params = 328_833       # Gated Attention MIL aggregator (640 -> 256)
    fusion_params = 346_496         # LayerNorm + modality-dropout gated fusion MLP (640 -> 384 -> 256)
    head_params = 3_596             # Fused 4-way head + Glance/Detail aux 4-way heads
    try:
        from orient_heb.model import OrientHebModel as _OrientHebModel

        _oh = _OrientHebModel(pretrained_backbone=False)
        glance_enc_params = sum(p.numel() for p in _oh.glance_enc.parameters())
        alpha_fpn_params = sum(p.numel() for p in _oh.alpha_head.parameters())
        margin_proj_params = sum(p.numel() for p in _oh.margin_enc.parameters())
        roi_grid_params = sum(p.numel() for p in _oh.roi_grid.parameters())
        detail_cnn_params = sum(p.numel() for p in _oh.detail_enc.parameters()) + sum(
            p.numel() for p in _oh.detail_quad_proj.parameters()
        )
        mil_pool_params = sum(p.numel() for p in _oh.detail_mil.parameters())
        fusion_params = sum(p.numel() for p in _oh.fusion.parameters())
        head_params = (
            sum(p.numel() for p in _oh.head.parameters())
            + sum(p.numel() for p in _oh.glance_head.parameters())
            + sum(p.numel() for p in _oh.detail_head.parameters())
        )
    except Exception:
        pass

    total_params = (
        glance_enc_params
        + alpha_fpn_params
        + margin_proj_params
        + roi_grid_params
        + detail_cnn_params
        + mil_pool_params
        + fusion_params
        + head_params
    )

    def pct(n: int) -> float:
        return round(100.0 * n / total_params, 2)

    nodes = [
        {
            "id": "oh_input",
            "name": "Raw Photo Input & Square Letterbox",
            "short": "Native RGB + Sq Letterbox",
            "kind": "Input",
            "stage": "input",
            "scale": "1/1",
            "in_shape": "[B, 3, H_orig, W_orig]",
            "out_shape": f"Sq [B, 3, {h}, {w}] + Native",
            "params": 0,
            "role": "Feeds an aspect-preserving square letterbox into Stream 1 (Glance) while keeping the full native-resolution photo untouched for Stream 2 (Detail crops).",
            "ops": [
                f"Aspect-preserving resize so max(H_orig, W_orig) = {side}, centered on neutral paper-gray square canvas ({h}×{w})",
                "Keep native full-res RGB buffer in memory for high-res Hebrew glyph/punctuation sampling",
                "Zero aspect-ratio squashing: a 90° photo rotation produces an exact 90° pixel-grid rotation",
            ],
            "why": "Square letterboxing mathematically kills the aspect-ratio shortcut (W > H no longer leaks 90°/270°), handles both portrait sheets and landscape two-page spreads symmetrically, and prevents 1.78× glyph distortion.",
        },
        {
            "id": "oh_rlum_prep",
            "name": "Isotropic 9-ch R_lum + ΔI Preprocessor",
            "short": "9-ch R_lum + ΔI Prep",
            "kind": "Preprocessor",
            "stage": "prep",
            "scale": "1/1",
            "in_shape": f"[B, 3, {h}, {w}]",
            "out_shape": f"[B, 9, {h}, {w}]",
            "params": 0,
            "role": "Computes the exact same shadow-flattening Beer-Lambert ΔI and wide luminance-reflectance R_lum channels as ORLI, using strictly isotropic Gaussian blurs.",
            "ops": [
                "ch 0..2: ImageNet-normalized RGB",
                "ch 3..5: Local stroke contrast ΔI = log(G(RGB)+1e-3) − log(RGB+1e-3) (isotropic)",
                "ch 6..8: Broad shadow-flattening reflectance R_lum = ((RGB / (G_wide(L)+0.04)) − 1) / 0.25",
            ],
            "why": "100% rotation-invariant (isotropic kernels) while neutralizing heavy desk shadows, folded page gradients, and uneven phone flash before the Glance encoder ever sees a pixel.",
        },
        {
            "id": "oh_glance_enc",
            "name": "Glance Backbone · ConvNeXtV2-Atto (4-Rot Native)",
            "short": "Glance ConvNeXtV2-Atto",
            "kind": "Encoder",
            "stage": "enc",
            "scale": "1/4 → 1/32",
            "in_shape": f"[B, 9, {h}, {w}]",
            "out_shape": f"S1[{h4}×{w4}]..S4[{h32}×{w32}]",
            "params": glance_enc_params,
            "role": "Fast ~10 ms whole-page backbone trained uniformly on all 4 rotations {0°, 90°, 180°, 270°} to separate foreground writing from distractors and encode page layout.",
            "ops": [
                "9-ch GatedExtraChannelStem: pretrained RGB + small non-zero init (0.05·σ) & learnable gate (0.25) on ΔI/R_lum (2.5× LR, 0 WD)",
                f"4 ConvNeXtV2-Atto stages: 40 ch (1/4={h4}×{w4}), 80 ch (1/8={h8}×{w8}), 160 ch (1/16={h16}×{w16}), 320 ch (1/32={h32}×{w32})",
                "Trained equally across {0°, 90°, 180°, 270°} with zero upright bias and zero coupling to ORLI checkpoints",
            ],
            "why": "Small non-zero gated init guarantees immediate gradient flow into ΔI/R_lum channels without destabilizing pretrained RGB, while decoupling Orient Heb from ORLI v6/v7b/v8 weights.",
        },
        {
            "id": "oh_alpha_head",
            "name": "Crisp 1/2-Res α_ink Head (FPN + MicroEdgeHalfStem)",
            "short": "Crisp 1/2-Res α_ink Head",
            "kind": "Decoder",
            "stage": "dec",
            "scale": "1/2",
            "in_shape": f"RGB(1/2) + S1(1/4) + S2(1/8) + S3(1/16)",
            "out_shape": f"α_ink [B, 1, {h // 2}, {w // 2}]",
            "params": alpha_fpn_params,
            "role": "Predicts a razor-sharp 1/2-res 4-rotation-valid foreground α_ink map using InkSep/ORLI's stride-2 micro-edge stem to preserve thin 1–2 px strokes & faint pencil while suppressing ruling, bleed, and desks.",
            "ops": [
                f"MicroEdgeHalfStem: 7-ch [RGB, ΔI_micro(σ=3), hp_lum] stride-2 -> 32 ch at {h // 2}×{w // 2}",
                f"Top-down FPN (S3/S2/S1 -> 64 ch) upsampled to 1/2 res + concat MicroEdgeHalfStem -> 1-ch sigmoid",
                "InkSep/ORLI crisp mask loss: binary-floor fg-weighted BCE + Charbonnier L1 + pure-neg-safe Dice + 3×3 binary-halo distractor + 1% OHEM",
            ],
            "why": "ConvNeXt's stride-4 stem blurs 1–2 px thin strokes; fusing a stride-2 micro-edge stem + 3×3 binary-halo distractor loss preserves crisp thin Hebrew nib edges across all 4 rotations.",
        },
        {
            "id": "oh_margin_proj",
            "name": "Noise-Robust Quantile Margin & Axis Projections (Stream 1)",
            "short": "1D Quantile Margins",
            "kind": "Attention Gate",
            "stage": "glance",
            "scale": "1/2 → 1D",
            "in_shape": f"Cleaned α_ink [B, 1, {h // 2}, {w // 2}]",
            "out_shape": "Margin Vec [B, 128]",
            "params": margin_proj_params,
            "role": "Encodes human cues #2 & #3 directly: horizontal vs. vertical line periodicity, straight right margin vs. ragged left edge, and bullet columns.",
            "ops": [
                "Detached haze-zeroed (thresh 0.30) + stroke-preserving isolated-speckle filter (>=2/9 neighbors; keeps 1-px strokes intact!)",
                "Per-row & per-col 4-ch profiles on tight 128×128 ink bbox: [mean ink, max ink, soft 5th-pct coord, soft 95th-pct coord]",
                "Two symmetric 1D ConvNets preserving 4 ordered spatial bins (NOT GAP) -> concat -> 128-d directional layout embedding",
            ],
            "why": "Zeroing background sigmoid haze snaps the ink bbox tightly to the text block without eroding thin 1-px strokes, giving clean margin & line-band signals.",
        },
        {
            "id": "oh_roi_grid",
            "name": "Ink-BBox CoordConv + 8×8 Spatial Grid (Stream 1)",
            "short": "Ink-BBox 8×8 RoI Grid",
            "kind": "Bottleneck",
            "stage": "glance",
            "scale": "1/16 → 8×8",
            "in_shape": "S3/S4 + α_ink + (x_rel, y_rel)",
            "out_shape": "Layout Vec [B, 256] + Aux [4]",
            "params": roi_grid_params,
            "role": "Preserves macro top/bottom and left/right spatial asymmetries (headers, dates, short paragraph-ending lines on the right) relative to the text block.",
            "ops": [
                "Gate S3/S4 features by α_ink (with 0.15 floor for faint ink) so surrounding desk/carpet contributes minimal noise",
                "Append CoordConv (x_rel, y_rel) ∈ [-1, 1] normalized to the 2nd–98th percentile ink bounding box",
                "Vectorized GPU grid_sample into 8×8 spatial grid (NOT GAP) -> 3×3 strided convs -> 256-d Layout Vec + Glance 4-way aux logits",
            ],
            "why": "Plain Global Average Pooling erases where ink sits on the page, making upright and 180° look identical. Text-block-relative 8×8 pooling keeps right-vs-left and top-vs-bottom layout structure intact.",
        },
        {
            "id": "oh_crop_sampler",
            "name": "Vectorized GPU Ink-Guided Crop Sampler + Fallback (Stream 2)",
            "short": "GPU Ink Crop Sampler (K=12)",
            "kind": "Attention Gate",
            "stage": "detail",
            "scale": "Native 1/1",
            "in_shape": "Native RGB + α_ink",
            "out_shape": "K=12 × [7, 192, 192]",
            "params": 0,
            "role": "100% vectorized GPU sampler extracting K=12 tightly zoomed native-resolution patches (zero CPU↔GPU round-trips) with explicit full-page fallback for faint pencil notes.",
            "ops": [
                "Tighter zoom window (base_r ∈ [0.065, 0.115] = 13–23% of page) -> ~2–4 crisp legible Hebrew lines per crop",
                "6 interior dense-ink crops + 4 ink-block boundary crops (L/R/T/B edges) + 2 full-page strided fallback crops (+ 15% train random crops)",
                "Single packed F.grid_sample on GPU + local isotropic ΔI_micro(σ=4) -> [B·12, 7, 192, 192] = [norm_RGB(3), ΔI_micro(3), α_ink(1)]",
            ],
            "why": "Tighter zoom preserves commas, periods, bullets, and cursive loops even on sparse pages, while packing norm_RGB in ch 0..2 keeps pretrained ConvNeXtV2 RGB filters 100% in-distribution from Step 0.",
        },
        {
            "id": "oh_detail_cnn",
            "name": "Shared Script Detail CNN · ConvNeXtV2-Atto + 2×2 Quad (Stream 2)",
            "short": "Script Detail CNN (×12)",
            "kind": "Encoder",
            "stage": "detail",
            "scale": "192×192",
            "in_shape": "[B·12, 7, 192, 192]",
            "out_shape": "[B, 12, 640]",
            "params": detail_cnn_params,
            "role": "Reads fine Hebrew cursive/print glyph asymmetry (ר/ד/ה/ח/ת roofs, ל ascenders, ק/ך/ן/ף/ץ descenders), low end-of-word punctuation, and right-side bullets.",
            "ops": [
                "Batched forward over all K=12 crops in one GPU call (bf16 on L4)",
                "7-ch GatedExtraChannelStem ([norm_RGB -> pretrained rgb_conv, ΔI_micro + α_ink -> gated extra_conv]) + GAP (320) + 2×2 quad pool (320) = 640-d",
                "Differential LR: 0.4× on pretrained ConvNeXtV2 bodies, 1.0× on fresh heads, 2.5× on extra gated stems; ZERO H/V flips",
            ],
            "why": "Feeding real norm_RGB to pretrained rgb_conv + micro-edge ΔI/α_ink to the gated stem with 2×2 quadrant pooling unlocks fast Hebrew letterform & punctuation learning.",
        },
        {
            "id": "oh_mil_pool",
            "name": "Gated Attention MIL Aggregator (+ Exact 4-Way TTA)",
            "short": "Attention MIL (+ 4× TTA)",
            "kind": "Bottleneck",
            "stage": "detail",
            "scale": "Set K=12",
            "in_shape": "[B, 12, 640]",
            "out_shape": "Detail Vec [B, 256] + Aux [4]",
            "params": mil_pool_params,
            "role": "Pools the K=12 crop representations with learned confidence weights so clear Hebrew words/punctuation dominate over numbers, doodles, or fallback background crops.",
            "ops": [
                "Ilse-style gated attention w_k = softmax(wᵀ (tanh(V h_k) ⊙ σ(U h_k))) over the K=12 crops",
                "Weighted embedding sum -> 256-d Detail Vec + standalone Detail 4-way aux logits (logged separately for Glance vs Detail ablation)",
                "Exact 4-way equivariant TTA when conf < 0.95: P_eq(c) = ¼ Σ_k P(model(rot_cw(x,k)) = (c − k) mod 4) (unit-tested on asymmetric L-arrow)",
            ],
            "why": "Attention MIL down-weights fallback or uninformative crops automatically, while sign-verified 4-way TTA eliminates class bias on borderline 0° vs 180° pages.",
        },
        {
            "id": "oh_fusion",
            "name": "Dual-Stream Fusion + Modality Dropout",
            "short": "Fusion + Modality Drop",
            "kind": "Decoder",
            "stage": "fusion",
            "scale": "Global",
            "in_shape": "Margin[128] + Layout[256] + Detail[256]",
            "out_shape": "Fused Vec [B, 256]",
            "params": fusion_params,
            "role": "Combines Glance layout/margin evidence with Detail script/punctuation evidence while preventing either stream from becoming a crutch during training.",
            "ops": [
                "Modality dropout during training: 30% drop Glance (forces Detail to solve justified/centered prose alone), 15% drop Detail (forces Glance to master layout/axis)",
                "LayerNorm per stream + gated residual MLP (640 -> 384 -> 256)",
                "Joint loss: L_CE(fused) + 0.5·L_CE(glance) + 0.5·L_CE(detail) + λ·L_mask(α_ink)",
            ],
            "why": "Without modality dropout, a joint network lazily relies on ragged-left RTL margins and fails on justified prose or centered poems. Dropping Glance 30% of the time guarantees a strong script reader.",
        },
        {
            "id": "oh_head",
            "name": "4-Way Orientation Head + Calibrated Confidence",
            "short": "4-Way Head + Conf",
            "kind": "Output Head",
            "stage": "head",
            "scale": "4-Class",
            "in_shape": "Fused [B, 256]",
            "out_shape": "rot_cw ∈ {0,90,180,270} + P[4]",
            "params": head_params,
            "role": "Predicts the clockwise correction rotation needed to make the page upright along with temperature-calibrated probabilities for safe downstream gating.",
            "ops": [
                "Linear(256 -> 4) logits -> temperature-scaled softmax P(0°, 90°, 180°, 270°)",
                "Exposed in /v1/align & /v1/cutouts responses: orientation_deg, orientation_confidence, orientation_probs",
                "Blank/unreadable guard: if α_ink foreground fraction < threshold, return 0° with low confidence",
            ],
            "why": "Explicit probabilities let callers inspect borderline cases and allow /v1/align to combine neural orientation with target-label length-barcode correlation when confidence < 0.90.",
        },
        {
            "id": "oh_handoff",
            "name": "Lossless Rotate Once → ORLI Pipeline",
            "short": "Rotate Once → ORLI",
            "kind": "Output Head",
            "stage": "output",
            "scale": "1/1",
            "in_shape": "Raw RGB + rot_cw",
            "out_shape": "Upright RGB → ORLI (1× Decode)",
            "params": 0,
            "role": "Applies lossless 90°/180°/270° transpose once before ORLI runs, replacing fragile aspect-ratio heuristics and eliminating multi-pass autoregressive retries.",
            "ops": [
                "Lossless PIL transpose to upright canonical orientation before ORLI preprocessing",
                "In /v1/align: if neural conf < 0.90, tie-break top-2 orientations using target_labels barcode correlation",
                "Total pre-ORLI latency: ~15–20 ms on NVIDIA L4 (bf16) vs ~300–600 ms per wasted ORLI decode",
            ],
            "why": "ORLI's baseline decoder and Viterbi seam carver always receive an upright Hebrew page on the very first pass, improving both accuracy and worst-case latency.",
        },
    ]

    for n in nodes:
        n["param_pct"] = pct(int(n["params"]))

    edges = [
        # Front-end + Glance Encoder
        {"from": "oh_input", "to": "oh_rlum_prep", "kind": "main"},
        {"from": "oh_rlum_prep", "to": "oh_glance_enc", "kind": "down"},
        {"from": "oh_glance_enc", "to": "oh_alpha_head", "kind": "down"},
        # Stream 1 (Glance Layout & Margins)
        {"from": "oh_alpha_head", "to": "oh_margin_proj", "kind": "gate"},
        {"from": "oh_alpha_head", "to": "oh_roi_grid", "kind": "gate"},
        {"from": "oh_glance_enc", "to": "oh_roi_grid", "kind": "skip"},
        # Stream 2 (Detail High-Res Script & Punctuation)
        {"from": "oh_input", "to": "oh_crop_sampler", "kind": "cutout"},
        {"from": "oh_alpha_head", "to": "oh_crop_sampler", "kind": "gate"},
        {"from": "oh_crop_sampler", "to": "oh_detail_cnn", "kind": "cutout"},
        {"from": "oh_detail_cnn", "to": "oh_mil_pool", "kind": "cutout"},
        # Fusion & ORLI Handoff
        {"from": "oh_margin_proj", "to": "oh_fusion", "kind": "up"},
        {"from": "oh_roi_grid", "to": "oh_fusion", "kind": "up"},
        {"from": "oh_mil_pool", "to": "oh_fusion", "kind": "cutout"},
        {"from": "oh_fusion", "to": "oh_head", "kind": "head"},
        {"from": "oh_head", "to": "oh_handoff", "kind": "head"},
    ]

    return {
        "model_key": "orient_heb",
        "name": "Orient Heb · Dual-Stream 4-Way Hebrew Orientation (Option B)",
        "subtitle": (
            f"Pre-ORLI Square Glance ({h}×{w}, 9-ch R_lum + Aux α_ink) + "
            "Vectorized GPU Detail Crops (K=12: 6 int + 4 edge + 2 fallback)"
        ),
        "input_h": h,
        "input_w": w,
        "total_params": total_params,
        "fp16_mb": round(total_params * 2 / (1024 * 1024), 1),
        "nodes": nodes,
        "edges": edges,
    }


def describe_alignheb_architecture(input_w: int = 160) -> dict:
    """Describe the implemented paired encoder for a 32px-high input strip."""
    from alignheb.encoder import Encoder

    model = Encoder()
    w = max(4, min(1600, int(input_w)))
    w2, w4 = (w + 1) // 2, (w + 3) // 4
    total = sum(p.numel() for p in model.parameters())
    specs = [
        ("ah_input", "Input strip", "Input", f"[B, 1, 32, {w}]", f"[B, 1, 32, {w}]", 0,
         "A single grayscale ink strip; both views use exactly the same encoder weights.",
         ["Training: 160×32 synthetic ink, 32 pairs per batch", "Inference: tight ink normalized to 24px height, padded to 32px"], "Preserve horizontal sequence and local strokes."),
        ("ah_first", "Conv blocks 1–2", "Encoder", f"[B, 1, 32, {w}]", f"[B, 32, 8, {w4}]", 7240,
         "Extract stroke features and reduce both spatial axes by 4.",
         [f"3×3 Conv 1→24, stride 2 → [B, 24, 16, {w2}]", f"3×3 Conv 24→32, stride 2 → [B, 32, 8, {w4}]", "Each convolution: no bias, BatchNorm2d and ReLU"], "Four-pixel horizontal stride retains localization."),
        ("ah_middle", "Conv blocks 3–4", "Encoder", f"[B, 32, 8, {w4}]", f"[B, 64, 2, {w4}]", 41696,
         "Combine local strokes while compressing height only.",
         ["3×3 Conv 32→48 and 48→64, each stride (2, 1)", "Each convolution: BatchNorm2d and ReLU"], "Keep the horizontal stride at 4 pixels."),
        ("ah_last", "Conv blocks 5–6", "Encoder", f"[B, 64, 2, {w4}]", f"[B, 96, 2, {w4}]", 115552,
         "Add neighboring horizontal context without further downsampling.",
         ["3×3 Conv 64→80 and 80→96, stride 1", "Each convolution: BatchNorm2d and ReLU", "Total horizontal receptive field: 39px"], "Overlapping descriptors encode local strokes and neighboring characters."),
        ("ah_collapse", "Height collapse", "Encoder", f"[B, 96, 2, {w4}]", f"[B, {w4}, 64]", 12352,
         "Turn the 2D map into a sequence of 64-dimensional descriptors.",
         ["Conv 2×1, 96→64, with bias", "Squeeze the height dimension and transpose"], "One descriptor every four input pixels."),
        ("ah_pool", "Glyph-center pooling", "Preprocessor", "[2B, 40, 64] (training)", "[2B, 8, 64]", 0,
         "Training only: softly pool descriptors around the generated letter centers.",
         ["Training uses 160px strips / 40 frames, regardless of the selected inference width", "Gaussian-shaped softmax weights; σ = 2.4px", "The centers are approximate after shear"], "Provides paired local supervision without cropping the input into individual letters."),
        ("ah_contrast", "Contrastive loss", "Output Head", "[B×8, 64] × 2", "[B×8, B×8]", 0,
         "Bring corresponding positions across font views together and distinguish different letters.",
         ["L2-normalize pooled descriptors and divide cosine similarity by 0.09", "Mask off-diagonal examples with the same letter", "Average cross-entropy in A→B and B→A directions"], "Reduce font/style reliance without treating repeated letters as false negatives."),
        ("ah_letters", "Letter head", "Output Head", "[2B×8, 64]", "[2B×8, 27]", 1755,
         "Training-only auxiliary letter classifier.",
         ["Linear 64→27 on unnormalized pooled vectors", "Cross-entropy against the synthetic letter labels"], "Encourage retention of letter identity. The head is not used for inference."),
        ("ah_infer", "Dense alignment", "Decoder", f"[B, {w4}, 64]", "DTW path → spans", 0,
         "At inference normalize descriptors and compare the source and reference via DTW.",
         ["Reverse feature order for RTL; do not mirror pixels", "Squared descriptor distances feed existing DTW and seam projection", "DTW and word-span labels are not used for training"], "Align real cutouts without letter-center annotations."),
    ]
    nodes = [dict(id=id_, name=name, short=name, kind=kind, scale="stride 4" if id_ != "ah_input" else "input",
                  in_shape=inp, out_shape=out, params=params, param_pct=round(params*100/total, 2),
                  role=role, ops=ops, why=why)
             for id_, name, kind, inp, out, params, role, ops, why in specs]
    edges = [dict(from_=a, to=b, kind=k) for a, b, k in [
        ("ah_input", "ah_first", "main"), ("ah_first", "ah_middle", "down"),
        ("ah_middle", "ah_last", "down"), ("ah_last", "ah_collapse", "main"),
        ("ah_collapse", "ah_pool", "main"), ("ah_pool", "ah_contrast", "head"),
        ("ah_pool", "ah_letters", "head"), ("ah_collapse", "ah_infer", "main")]]
    for edge in edges:
        edge["from"] = edge.pop("from_")
    return dict(model_key="alignheb", name="AlignHeb · Paired Strip Encoder",
                subtitle="Shared CNN · 4px horizontal stride · 39px receptive field · supervised synthetic pairs",
                total_params=total, fp16_mb=round(total*2/(1024*1024), 1), nodes=nodes, edges=edges)


@lru_cache(maxsize=24)
def get_arch_spec(input_h: int = 384, input_w: int = 384, model_key: str = "stage2") -> dict:
    if model_key == "alignheb":
        return describe_alignheb_architecture(input_w)
    if model_key == "orient_heb":
        return describe_orient_heb_architecture(input_h=input_h, input_w=input_w)
    if model_key == "orli":
        return describe_orli_architecture(input_h=input_h, input_w=input_w)
    if model_key == "stage1":
        h = max(64, min(2048, (int(input_h) // 32) * 32))
        w = max(64, min(2048, (int(input_w) // 32) * 32))
        return describe_stage1_architecture(_arch_stage1_model(), input_h=h, input_w=w)
    if model_key == "pipeline":
        h = max(256, min(2048, int(input_h)))
        w = max(256, min(2048, int(input_w)))
        return describe_pipeline_architecture(_arch_stage1_model(), _arch_model(), page_h=h, page_w=w)
    h = max(64, min(2048, (int(input_h) // 16) * 16))
    w = max(64, min(2048, (int(input_w) // 16) * 16))
    spec = describe_architecture(_arch_model(), input_h=h, input_w=w)
    spec["model_key"] = "stage2"
    spec["subtitle"] = "Purely local 9-ch R_lum ConvNeXt + 1/16 2D-RoPE Attention + Oktay Spatial Attention Gates"
    return spec


def _detect_run_stage(cfg: dict, st: dict) -> str:
    s = str(st.get("stage") or cfg.get("stage") or "")
    if s == "stage1_ink_region":
        return "stage1_ink_region"
    arch = str((cfg.get("model") or {}).get("arch", "")) if isinstance(cfg.get("model"), dict) else ""
    if "InkRegionDetector" in arch:
        return "stage1_ink_region"
    return "stage2_ink_sep"


def _pid_alive(pid: int | None) -> bool:
    # PID 1 in a synced Cloud Run status belongs to its container, not
    # the local host's always-running init process.
    if not pid or not str(pid).isdigit() or int(pid) <= 1:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _read_json_safe(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_runs_root(custom_runs_dir: str | None = None, default_dir: Path = RUNS_DIR) -> Path:
    if not custom_runs_dir:
        return default_dir.resolve()
    p = Path(custom_runs_dir).expanduser()
    if not p.is_absolute():
        p = (HERE.parent / p).resolve()
    else:
        p = p.resolve()
    return p


def _resolve_run_dir(run_id: str, runs_dir: Path = RUNS_DIR, custom_run_path: str | None = None) -> Path:
    if custom_run_path:
        p = Path(custom_run_path).expanduser()
        p = (HERE.parent / p).resolve() if not p.is_absolute() else p.resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Run folder not found: {p}")
        return p
    if not _SAFE_ID.match(run_id):
        raise ValueError("Invalid run id")
    cand = (runs_dir / run_id).resolve()
    if not cand.is_dir():
        raise FileNotFoundError(f"Run {run_id!r} not found in {runs_dir}")
    return cand


def _scan_snapshot_steps(run_dir: Path) -> list[int]:
    steps_set: set[int] = set()
    idx = _read_json_safe(run_dir / "snapshots" / "index.json")
    if isinstance(idx, dict) and isinstance(idx.get("steps"), list):
        steps_set.update(int(s) for s in idx["steps"])
    snaps = run_dir / "snapshots"
    if snaps.is_dir():
        for child in snaps.iterdir():
            if child.is_dir() and _SAFE_STEP_DIR.match(child.name):
                steps_set.add(int(child.name.split("_")[1]))
    return sorted(steps_set)


def list_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    root = runs_dir.resolve()
    if not root.is_dir():
        return []
    # Also support pointing directly at a single run folder
    candidates: list[Path] = []
    if (root / "config.json").is_file() or (root / "status.json").is_file():
        candidates = [root]
    else:
        for child in root.iterdir():
            if child.is_dir() and ((child / "config.json").is_file() or (child / "status.json").is_file()):
                candidates.append(child)

    out = []
    for rdir in candidates:
        cfg = _read_json_safe(rdir / "config.json") or {}
        st = _read_json_safe(rdir / "status.json") or {}
        if not isinstance(cfg, dict):
            cfg = {}
        if not isinstance(st, dict):
            st = {}
        pid = st.get("pid") or cfg.get("pid")
        alive = _pid_alive(pid)
        raw_state = str(st.get("state") or "unknown")
        effective_state = raw_state
        if raw_state in ("running", "initializing") and not alive:
            effective_state = "stopped_or_crashed"
        snap_steps = _scan_snapshot_steps(rdir)
        stage = _detect_run_stage(cfg, st)
        ckpt_dir = rdir / "checkpoints"
        has_ckpt = ckpt_dir.is_dir() and any((ckpt_dir / f"{n}.pt").is_file() for n in ("best", "latest"))
        out.append(
            {
                "run_id": rdir.name,
                "run_name": st.get("run_name") or cfg.get("run_name") or rdir.name,
                "stage": stage,
                "has_checkpoint": has_ckpt,
                "path": str(rdir),
                "state": effective_state,
                "raw_state": raw_state,
                "pid": pid,
                "pid_alive": alive,
                "device": st.get("device") or cfg.get("device") or "unknown",
                "step": int(st.get("step", 0)),
                "total_steps": int(st.get("total_steps") or cfg.get("steps") or (cfg.get("args") or {}).get("steps") or 0),
                "progress_pct": float(st.get("progress_pct", 0.0)),
                "updated_at": st.get("updated_at") or cfg.get("created_at") or "",
                "best_val_f1": st.get("best_val_f1"),
                "latest_val": st.get("latest_val") or {},
                "latest_train": st.get("latest_train") or {},
                "snapshot_count": len(snap_steps),
                "latest_snapshot_step": snap_steps[-1] if snap_steps else None,
            }
        )
    out.sort(key=lambda r: (r["updated_at"], r["run_id"]), reverse=True)
    return out


def get_run_detail(run_id: str, runs_dir: Path = RUNS_DIR, custom_run_path: str | None = None) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    cfg = _read_json_safe(rdir / "config.json") or {}
    st = _read_json_safe(rdir / "status.json") or {}
    probes = _read_json_safe(rdir / "snapshots" / "probes.json") or []
    snap_steps = _scan_snapshot_steps(rdir)

    pid = (st.get("pid") if isinstance(st, dict) else None) or (cfg.get("pid") if isinstance(cfg, dict) else None)
    alive = _pid_alive(pid)
    if isinstance(st, dict):
        raw_state = str(st.get("state") or "unknown")
        st = dict(st)
        st["pid_alive"] = alive
        st["effective_state"] = (
            "stopped_or_crashed" if raw_state in ("running", "initializing") and not alive else raw_state
        )

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    mpath = rdir / "metrics.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("kind") == "val":
                val_rows.append(row)
            else:
                train_rows.append(row)

    ckpt_dir = rdir / "checkpoints"
    checkpoints: list[str] = []
    if ckpt_dir.is_dir():
        for ck_name in ("latest", "best"):
            if (ckpt_dir / f"{ck_name}.pt").is_file():
                checkpoints.append(ck_name)

    stage = _detect_run_stage(cfg if isinstance(cfg, dict) else {}, st if isinstance(st, dict) else {})
    return {
        "run_id": rdir.name,
        "stage": stage,
        "path": str(rdir),
        "config": cfg,
        "status": st,
        "train_metrics": train_rows,
        "val_metrics": val_rows,
        "probes": probes,
        "snapshot_steps": snap_steps,
        "checkpoints": checkpoints,
        "metric_meta": ALL_METRIC_META,
    }


def _probe_copy_name(p: dict) -> str:
    pid = str(p.get("id", ""))
    label = str(p.get("label", ""))
    # Extract clean filename for Wild probes like "Wild 10: 10_bf470203_3_p1.jpg"
    if pid.startswith("wild_") and ":" in label:
        return label.split(":", 1)[1].strip()
    if pid.startswith("real_0p1"):
        suffix = pid[len("real_0p1_") :] if pid.startswith("real_0p1_") else pid
        return f"0_p1.jpg ({suffix})"
    return pid or label


def get_run_snapshot(
    run_id: str,
    step: int,
    runs_dir: Path = RUNS_DIR,
    custom_run_path: str | None = None,
) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    step_dir = rdir / "snapshots" / f"step_{int(step):06d}"
    if not step_dir.is_dir():
        raise FileNotFoundError(f"Snapshot step {step} not found")
    meta = _read_json_safe(step_dir / "meta.json") or {"step": int(step), "probes": {}}
    probes = _read_json_safe(rdir / "snapshots" / "probes.json") or []
    cfg = _read_json_safe(rdir / "config.json") or {}
    st = _read_json_safe(rdir / "status.json") or {}
    stage = _detect_run_stage(cfg if isinstance(cfg, dict) else {}, st if isinstance(st, dict) else {})

    # Stage 1 runs write direct gallery PNGs into step_XXXXXX/ (no probes.json)
    if stage == "stage1_ink_region" or not probes:
        s1_specs = [
            ("real_0p1_full.png", "real_0p1_full", "0_p1.jpg Full Page", "Zero-shot Stage 1 ink-region heatmap + ROI box on real 0_p1.jpg"),
            ("real_0p1_bottom_strip.png", "real_0p1_bottom", "0_p1.jpg Bottom & Thumb Zoom", "Zoomed bottom edge above floral cloth & real bottom-left thumb"),
            ("wild_all30_grid.png", "wild_all30", "Wild-30 Zero-Shot (All 30 Real Pages)", "Unseen real-world spreads, faint pencil, desks, carpets, thumbs & UI"),
            ("wild_probe_grid.png", "wild_probe", "Wild Zero-Shot Probes (12 Pages)", "Stratified real-world pages during training"),
            ("val_synth_grid.png", "val_synth", "Holdout Synth Val (Decoys & Spreads)", "2D/3D secondary decoy media, two-page spreads, faint pencil & UI"),
        ]
        s1_items = []
        for fn, pid, label, subtitle in s1_specs:
            if (step_dir / fn).is_file():
                s1_items.append(
                    {
                        "id": pid,
                        "label": label,
                        "copy_name": fn,
                        "subtitle": subtitle,
                        "kind": "stage1_gallery",
                        "has_gt": False,
                        "stats": {},
                        "files": {"gallery": f"step_{int(step):06d}/{fn}"},
                    }
                )
        return {
            "step": int(step),
            "stage": "stage1_ink_region",
            "created_at": meta.get("created_at"),
            "has_gates": False,
            "gates_file": None,
            "probes": s1_items,
        }

    items = []
    for p in probes:
        pid = p["id"]
        entry = {
            "id": pid,
            "label": p["label"],
            "copy_name": _probe_copy_name(p),
            "subtitle": p.get("subtitle", ""),
            "kind": p.get("kind", "synth"),
            "has_gt": bool(p.get("has_gt")),
            "stats": (meta.get("probes") or {}).get(pid, {}),
            "files": {
                "input": f"probes/{pid}_input.png",
                "pred_alpha": f"step_{int(step):06d}/{pid}_pred_alpha.png",
                "pred_overlay": f"step_{int(step):06d}/{pid}_pred_overlay.png",
            },
        }
        if p.get("has_gt"):
            entry["files"]["gt_alpha"] = f"probes/{pid}_gt_alpha.png"
            entry["files"]["gt_overlay"] = f"probes/{pid}_gt_overlay.png"
            entry["files"]["error_map"] = f"step_{int(step):06d}/{pid}_error_map.png"
        items.append(entry)

    gates_file = f"step_{int(step):06d}/gates_real_0p1_floral.png"
    has_gates = (rdir / "snapshots" / gates_file).is_file()

    return {
        "step": int(step),
        "created_at": meta.get("created_at"),
        "has_gates": has_gates,
        "gates_file": gates_file if has_gates else None,
        "probes": items,
    }


def resolve_snapshot_file(
    run_id: str,
    rel_path: str,
    runs_dir: Path = RUNS_DIR,
    custom_run_path: str | None = None,
) -> Path:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    snaps_root = (rdir / "snapshots").resolve()
    target = (snaps_root / unquote(rel_path).lstrip("/")).resolve()
    try:
        target.relative_to(snaps_root)
    except ValueError as exc:
        raise ValueError("Path escapes snapshots directory") from exc
    if target.suffix.lower() not in (".png", ".json"):
        raise ValueError("Unsupported file type")
    if not target.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {rel_path}")
    return target


class TrainingActiveError(RuntimeError):
    """Raised when on-demand inference is requested while a training run is active."""


_INFER_LOCK = threading.Lock()
_INFER_CACHE: dict[str, object] = {"key": None, "model": None, "step": None, "device": None}
_STAGE1_CACHE: dict[str, object] = {"key": None, "model": None, "step": None, "device": None}


def _select_infer_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _render_pred_overlay_u8(rgb_u8: np.ndarray, alpha: np.ndarray, skel: np.ndarray) -> Image.Image:
    base = rgb_u8.astype(np.float32) * 0.45 + 255.0 * 0.55
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    s = np.clip(skel, 0.0, 1.0)[..., None]
    green = np.array([16.0, 185.0, 129.0], dtype=np.float32)
    red = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    out = base * (1.0 - 0.58 * a) + green * (0.58 * a)
    out = out * (1.0 - 0.85 * s) + red * (0.85 * s)
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), mode="RGB")


def _render_error_map_u8(rgb_u8: np.ndarray, alpha_pred: np.ndarray, skel_pred: np.ndarray, alpha_gt: np.ndarray) -> Image.Image:
    pred = (alpha_pred > 0.30) | (skel_pred > 0.45)
    gt = alpha_gt > 0.30
    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt
    out = (rgb_u8.astype(np.float32) * 0.30 + 255.0 * 0.70)
    out[tp] = np.array([16.0, 185.0, 129.0], dtype=np.float32)
    out[fp] = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    out[fn] = np.array([59.0, 130.0, 246.0], dtype=np.float32)
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), mode="RGB")


def _render_ink_gray_u8(alpha: np.ndarray) -> Image.Image:
    arr = ((1.0 - np.clip(alpha, 0.0, 1.0)) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _is_training_active(rdir: Path, runs_dir: Path) -> str | None:
    """Only block inference on the selected run, not unrelated or stale cloud runs."""
    st = _read_json_safe(rdir / "status.json") or {}
    cfg = _read_json_safe(rdir / "config.json") or {}
    raw_state = str(st.get("state") or "")
    if raw_state in ("running", "initializing"):
        upd = st.get("updated_at")
        if upd:
            try:
                dt = (datetime.now(timezone.utc) - datetime.fromisoformat(str(upd))).total_seconds()
                if 0 <= dt < 600:
                    return f"Run {rdir.name} is currently training (updated {int(max(0, dt))}s ago)."
            except Exception:
                pass
        # Cloud Run container PID 1 is not the host's PID 1. Check a local
        # process only when it is actually this run's training command.
        pid = st.get("pid") or cfg.get("pid")
        if _pid_alive(pid):
            try:
                import subprocess
                cmd = subprocess.check_output(
                    ["ps", "-p", str(pid), "-o", "command="], text=True, timeout=2
                )
                if any(name in cmd for name in (
                    "train.py", "train_stage1.py", "ink_sep.train", "ink_sep.train_stage1",
                )) and rdir.name in cmd:
                    return f"Run {rdir.name} is actively training (PID {pid})."
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return None


def _ood_val_specs() -> list[dict]:
    return [
        {"id": "ood_photo_ho_1", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Photo Holdout 1 (pure surround)", "copy_name": "ood_photo_ho_1", "cfg": {"seed": 95000, "size": 384, "domain": "pure_negative", "clutter": "woven_fabric", "degrade": "crisp_scan", "texture_split": "holdout", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_photo_ho_2", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Photo Holdout 2 (Hebrew + photo surround)", "copy_name": "ood_photo_ho_2", "cfg": {"seed": 95004, "size": 384, "domain": "hebrew_hand", "clutter": "woven_fabric", "degrade": "mild", "texture_split": "holdout", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_photo_ho_3", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Photo Holdout 3 (multiscript + floral/photo)", "copy_name": "ood_photo_ho_3", "cfg": {"seed": 95009, "size": 384, "domain": "multiscript", "clutter": "floral_desk", "degrade": "crisp_scan", "texture_split": "holdout", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_exotic_ho_1", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Dead-Script Holdout 1 (ruled crisp)", "copy_name": "ood_exotic_ho_1", "cfg": {"seed": 96000, "size": 384, "domain": "exotic_scripts", "stroke_scale": "medium", "ruling": "ruled", "degrade": "crisp_scan", "texture_split": "off", "exotic_split": "holdout", "page_3d": "off"}},
        {"id": "ood_exotic_ho_2", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Dead-Script Holdout 2 (dense grid)", "copy_name": "ood_exotic_ho_2", "cfg": {"seed": 96002, "size": 384, "domain": "exotic_scripts", "stroke_scale": "medium", "ruling": "dense_grid", "degrade": "crisp_scan", "texture_split": "off", "exotic_split": "holdout", "page_3d": "off"}},
        {"id": "ood_math_1", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Math Notes 1 (handwritten ruled)", "copy_name": "ood_math_1", "cfg": {"seed": 6201, "size": 384, "domain": "math_notes", "stroke_scale": "fine", "ruling": "ruled", "degrade": "mild", "texture_split": "off", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_math_2", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Math Notes 2 (Hebrew+Math grid)", "copy_name": "ood_math_2", "cfg": {"seed": 6245, "size": 384, "domain": "math_notes", "stroke_scale": "fine", "ruling": "dense_grid", "degrade": "mild", "texture_split": "off", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_math_3", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Math Notes 3 (typeset proof crisp)", "copy_name": "ood_math_3", "cfg": {"seed": 6260, "size": 384, "domain": "math_notes", "stroke_scale": "fine", "ruling": "blank", "degrade": "crisp_scan", "texture_split": "off", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_stationery_1", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Stationery Cover 1 (striped cover + photo mat)", "copy_name": "ood_stationery_1", "cfg": {"seed": 97001, "size": 384, "domain": "hebrew_hand", "ruling": "ruled_hanging", "clutter": "stationery_cover", "degrade": "mild", "texture_split": "holdout", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_stationery_2", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Stationery Cover 2 (pure negative cover)", "copy_name": "ood_stationery_2", "cfg": {"seed": 97002, "size": 384, "domain": "pure_negative", "ruling": "ruled", "clutter": "stationery_cover", "degrade": "crisp_scan", "texture_split": "holdout", "exotic_split": "off", "page_3d": "off"}},
        {"id": "ood_hard_shadow_1", "group": "OOD Holdouts (Photo / Dead Scripts / Math)", "label": "Hard Shadow + Edge-Hugging Text + Cover", "copy_name": "ood_hard_shadow_1", "cfg": {"seed": 97003, "size": 384, "domain": "hebrew_hand", "ruling": "ruled_hanging", "clutter": "stationery_cover", "degrade": "heavy", "texture_split": "holdout", "exotic_split": "off", "hard_shadows": True, "page_3d": "off"}},
    ]


def list_orli_runs(runs_dir: Path = ORLI_RUNS_DIR) -> list[dict]:
    """List standalone ORLI finetuning runs under orli_ft/runs/."""
    root = runs_dir.resolve()
    if not root.is_dir():
        return []
    candidates: list[Path] = []
    if (root / "config.json").is_file() or (root / "status.json").is_file():
        candidates = [root]
    else:
        for child in root.iterdir():
            if child.is_dir() and ((child / "config.json").is_file() or (child / "status.json").is_file()):
                candidates.append(child)

    out: list[dict] = []
    for rdir in candidates:
        cfg = _read_json_safe(rdir / "config.json") or {}
        st = _read_json_safe(rdir / "status.json") or {}
        if not isinstance(cfg, dict):
            cfg = {}
        if not isinstance(st, dict):
            st = {}
        pid = st.get("pid") or cfg.get("pid")
        alive = _pid_alive(pid)
        raw_state = str(st.get("state") or "unknown")
        effective_state = raw_state
        if raw_state in ("running", "initializing") and not alive:
            effective_state = "stopped_or_crashed"
        snap_steps = _scan_snapshot_steps(rdir)
        ckpt_dir = rdir / "checkpoints"
        ckpts = sorted(p.name for p in ckpt_dir.glob("*.safetensors")) if ckpt_dir.is_dir() else []
        latest_val = st.get("latest_val") or {}
        out.append(
            {
                "run_id": rdir.name,
                "run_name": st.get("run_name") or cfg.get("run_name") or rdir.name,
                "path": str(rdir),
                "state": effective_state,
                "raw_state": raw_state,
                "pid": pid,
                "pid_alive": alive,
                "device": st.get("device") or cfg.get("device") or "unknown",
                "precision": st.get("precision") or cfg.get("precision") or "bf16",
                "image_size": st.get("image_size") or cfg.get("image_size") or [1920, 1440],
                "freeze_encoder": bool(cfg.get("freeze_encoder", True)),
                "step": int(st.get("step", 0)),
                "total_steps": int(st.get("total_steps") or cfg.get("steps") or 0),
                "progress_pct": float(st.get("progress_pct", 0.0)),
                "best_val_f1": st.get("best_val_f1"),
                "best_hebrew_f1": st.get("best_hebrew_f1"),
                "latest_overall_f1": (latest_val.get("overall") or {}).get("f1") if isinstance(latest_val, dict) else None,
                "latest_hebrew_f1": (latest_val.get("hebrew") or {}).get("f1") if isinstance(latest_val, dict) else None,
                "latest_other_f1": (latest_val.get("other") or {}).get("f1") if isinstance(latest_val, dict) else None,
                "snapshot_steps": snap_steps,
                "checkpoints": ckpts,
                "updated_at": st.get("updated_at") or cfg.get("created_at") or "",
            }
        )
    out.sort(key=lambda r: (r["state"] == "running", r["updated_at"], r["run_id"]), reverse=True)
    return out


def get_orli_run_detail(run_id: str, runs_dir: Path = ORLI_RUNS_DIR, custom_run_path: str | None = None) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    cfg = _read_json_safe(rdir / "config.json") or {}
    st = _read_json_safe(rdir / "status.json") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    if not isinstance(st, dict):
        st = {}
    pid = st.get("pid") or cfg.get("pid")
    alive = _pid_alive(pid)
    raw_state = str(st.get("state") or "unknown")
    effective_state = raw_state
    if raw_state in ("running", "initializing") and not alive:
        effective_state = "stopped_or_crashed"
    st = {**st, "effective_state": effective_state, "pid_alive": alive}

    train_metrics: list[dict] = []
    val_metrics: list[dict] = []
    mpath = rdir / "metrics.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "val":
                val_metrics.append(rec)
            else:
                train_metrics.append(rec)

    snap_idx = _read_json_safe(rdir / "snapshots" / "index.json") or {}
    snap_steps = _scan_snapshot_steps(rdir)
    ckpt_dir = rdir / "checkpoints"
    ckpts = sorted(p.name for p in ckpt_dir.glob("*.safetensors")) if ckpt_dir.is_dir() else []

    return {
        "run_id": rdir.name,
        "path": str(rdir),
        "config": cfg,
        "status": st,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "snapshot_steps": snap_steps,
        "snapshot_entries": snap_idx.get("entries", []) if isinstance(snap_idx, dict) else [],
        "checkpoints": ckpts,
    }


def get_orli_run_snapshot(
    run_id: str,
    step: int,
    runs_dir: Path = ORLI_RUNS_DIR,
    custom_run_path: str | None = None,
) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    sdir = rdir / "snapshots" / f"step_{int(step):06d}"
    meta = _read_json_safe(sdir / "meta.json")
    fallback_from_step0 = False
    if not isinstance(meta, dict):
        # For --train-mask-only runs, step > 0 saves *_mask.jpg while reusing Step 0's frozen baseline probes
        if sdir.is_dir() and any(sdir.glob("*_mask.jpg")):
            base_meta = _read_json_safe(rdir / "snapshots" / "step_000000" / "meta.json")
            if isinstance(base_meta, dict):
                meta = {**base_meta, "step": int(step)}
                fallback_from_step0 = True
        if not isinstance(meta, dict):
            raise FileNotFoundError(f"ORLI snapshot step {step} not found")
    # Normalize relative paths to snapshot-root-relative paths for clean URL serving
    step_prefix = f"step_{int(step):06d}"
    probes_out: list[dict] = []
    for p in meta.get("probes", []):
        p2 = dict(p)
        files = dict(p.get("files") or {})
        norm_files: dict[str, str] = {}
        for k, rel in files.items():
            rel_s = str(rel)
            if rel_s.startswith("../"):
                norm_files[k] = rel_s[3:]
            elif fallback_from_step0 and k == "overlay":
                norm_files[k] = f"step_000000/{rel_s}"
            else:
                norm_files[k] = f"{step_prefix}/{rel_s}"
        pid = str(p.get("id") or "")
        if pid and (sdir / f"{pid}_mask.jpg").is_file():
            norm_files["mask"] = f"{step_prefix}/{pid}_mask.jpg"
        p2["files"] = norm_files
        probes_out.append(p2)
    return {**meta, "probes": probes_out}


def resolve_orli_snapshot_file(
    run_id: str,
    rel_path: str,
    runs_dir: Path = ORLI_RUNS_DIR,
    custom_run_path: str | None = None,
) -> Path:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    snaps_root = (rdir / "snapshots").resolve()
    cand = (snaps_root / rel_path.lstrip("/")).resolve()
    if snaps_root not in cand.parents or not cand.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {rel_path}")
    if cand.suffix.lower() not in (".png", ".jpg", ".jpeg", ".json"):
        raise ValueError("Unsupported file type")
    return cand


def list_orient_runs(runs_dir: Path = ORIENT_RUNS_DIR) -> list[dict]:
    """List Orient Heb training runs under orient_heb/runs/."""
    root = runs_dir.resolve()
    if not root.is_dir():
        return []
    candidates: list[Path] = []
    if (root / "config.json").is_file() or (root / "status.json").is_file():
        candidates = [root]
    else:
        for child in root.iterdir():
            if child.is_dir() and ((child / "config.json").is_file() or (child / "status.json").is_file()):
                candidates.append(child)

    out: list[dict] = []
    for rdir in candidates:
        cfg = _read_json_safe(rdir / "config.json") or {}
        st = _read_json_safe(rdir / "status.json") or {}
        if not isinstance(cfg, dict):
            cfg = {}
        if not isinstance(st, dict):
            st = {}
        pid = st.get("pid")
        is_remote = (rdir / "gcp_execution.json").is_file() or str(st.get("device") or "").startswith("cuda")
        alive = True if is_remote else _pid_alive(pid)
        raw_state = str(st.get("state") or "unknown")
        effective_state = raw_state
        if raw_state in ("running", "initializing") and not alive:
            effective_state = "stopped_or_crashed"
        snap_steps = _scan_snapshot_steps(rdir)
        latest_val = st.get("latest_val") if isinstance(st.get("latest_val"), dict) else {}
        step = int(st.get("step", 0))
        total_steps = int(st.get("total_steps") or (cfg.get("args") or {}).get("steps") or 0)
        prog = round(100.0 * step / max(1, total_steps), 1) if total_steps > 0 else 0.0
        out.append(
            {
                "run_id": rdir.name,
                "path": str(rdir),
                "state": effective_state,
                "raw_state": raw_state,
                "pid": pid,
                "pid_alive": alive,
                "device": st.get("device") or cfg.get("device") or "unknown",
                "precision": st.get("precision") or "fp32",
                "glance_size": st.get("glance_size") or (cfg.get("model") or {}).get("glance_size") or 768,
                "detail_size": st.get("detail_size") or (cfg.get("args") or {}).get("detail_size") or 1024,
                "crop_size": st.get("crop_size") or (cfg.get("model") or {}).get("crop_size") or 192,
                "step": step,
                "total_steps": total_steps,
                "progress_pct": prog,
                "fused_acc": latest_val.get("fused_acc"),
                "glance_acc": latest_val.get("glance_acc"),
                "detail_acc": latest_val.get("detail_acc"),
                "alpha_iou": latest_val.get("alpha_iou"),
                "snapshot_steps": snap_steps,
                "updated_at": float(st.get("updated_at") or 0.0),
            }
        )
    out.sort(key=lambda r: (r["state"] == "running", r["updated_at"], r["run_id"]), reverse=True)
    return out


def get_orient_run_detail(
    run_id: str,
    runs_dir: Path = ORIENT_RUNS_DIR,
    custom_run_path: str | None = None,
) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    cfg = _read_json_safe(rdir / "config.json") or {}
    st = _read_json_safe(rdir / "status.json") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    if not isinstance(st, dict):
        st = {}
    pid = st.get("pid")
    is_remote = (rdir / "gcp_execution.json").is_file() or str(st.get("device") or "").startswith("cuda")
    alive = True if is_remote else _pid_alive(pid)
    raw_state = str(st.get("state") or "unknown")
    effective_state = raw_state
    if raw_state in ("running", "initializing") and not alive:
        effective_state = "stopped_or_crashed"
    step = int(st.get("step", 0))
    total_steps = int(st.get("total_steps") or (cfg.get("args") or {}).get("steps") or 0)
    prog = round(100.0 * step / max(1, total_steps), 1) if total_steps > 0 else 0.0
    st = {**st, "effective_state": effective_state, "pid_alive": alive, "progress_pct": prog}

    train_metrics: list[dict] = []
    val_metrics: list[dict] = []
    mpath = rdir / "metrics.jsonl"
    if mpath.is_file():
        for line in mpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            train_metrics.append({k: v for k, v in rec.items() if k != "val"})
            if isinstance(rec.get("val"), dict):
                val_metrics.append({"step": rec.get("step"), **rec["val"]})

    snap_steps = _scan_snapshot_steps(rdir)
    snap_idx = _read_json_safe(rdir / "snapshots" / "index.json") or {}
    return {
        "run_id": rdir.name,
        "path": str(rdir),
        "config": cfg,
        "status": st,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "snapshot_steps": snap_steps,
        "snapshot_entries": snap_idx.get("snapshots", []) if isinstance(snap_idx, dict) else [],
    }


def get_orient_run_snapshot(
    run_id: str,
    step: int,
    runs_dir: Path = ORIENT_RUNS_DIR,
    custom_run_path: str | None = None,
) -> dict:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    sdir = rdir / "snapshots" / f"step_{int(step):06d}"
    meta = _read_json_safe(sdir / "meta.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError(f"Orient Heb snapshot step {step} not found")
    return meta


def resolve_orient_snapshot_file(
    run_id: str,
    rel_path: str,
    runs_dir: Path = ORIENT_RUNS_DIR,
    custom_run_path: str | None = None,
) -> Path:
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    snaps_root = (rdir / "snapshots").resolve()
    rel_clean = rel_path.lstrip("/")
    if rel_clean.startswith("snapshots/"):
        rel_clean = rel_clean[len("snapshots/") :]
    cand = (snaps_root / rel_clean).resolve()
    if snaps_root not in cand.parents or not cand.is_file():
        raise FileNotFoundError(f"Orient Heb snapshot file not found: {rel_path}")
    if cand.suffix.lower() not in (".png", ".jpg", ".jpeg", ".json"):
        raise ValueError("Unsupported file type")
    return cand


def build_orli_synth_preview(q: dict) -> dict:
    """Generate a live full-page synthetic ORLI training sample with GT baselines for visual QC."""
    from document_synth.synth import generate_full_page
    from orli_ft.data import render_orli_overlay

    seed = int(q.get("seed", ["42"])[0])
    domain = q.get("domain", ["hebrew_hand"])[0]
    composition = q.get("composition", ["auto"])[0]
    page_3d = q.get("page_3d", ["auto"])[0]
    curl = q.get("curl", ["auto"])[0]
    ruling = q.get("ruling", ["auto"])[0]
    marginalia = q.get("marginalia", ["auto"])[0]
    layout = q.get("layout", ["off"])[0]
    bleed = q.get("bleed", ["auto"])[0]

    cfg = SynthConfig(
        seed=seed,
        size=512,
        domain=domain,
        composition=composition,
        page_3d=page_3d,
        curl=curl,
        ruling=ruling,
        bleed=bleed,
        marginalia=marginalia,
        layout=layout,
        return_baselines=True,
    ).validate()
    page = generate_full_page(cfg)
    raw_im = page["raster"]
    bls_px = page.get("baselines_px", [])
    overlay_im = render_orli_overlay(raw_im, bls_px, gt_px=None, max_side=900)
    return {
        "seed": seed,
        "config": {
            "seed": seed,
            "domain": domain,
            "composition": composition,
            "page_3d": page_3d,
            "curl": curl,
            "ruling": ruling,
            "bleed": bleed,
            "marginalia": marginalia,
            "layout": layout,
        },
        "raw": _data_url(_cap_preview_img(raw_im)),
        "overlay": _data_url(_cap_preview_img(overlay_im)),
        "num_baselines": len(bls_px),
        "reading_direction": page.get("reading_direction", "ltr"),
        "resolved": page["resolved"],
    }


def _decode_data_url_image(data_url: str) -> Image.Image | None:
    if not data_url or not isinstance(data_url, str) or "," not in data_url or not data_url.startswith("data:"):
        return None
    raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


_SECOND_BASELINE_PASSAGE = (
    "ביום שישי בבוקר יצאנו מוקדם מהבית והלכנו ברגל אל השוק. בדרך פגשנו את השכנה שלנו ליד תחנת האוטובוס "
    "והיא סיפרה שהדוכן של הירקות עבר זמנית לקצה הרחוב. כשהגענו לשם כבר עמדו כמה אנשים בתור, אבל המוכר "
    "עדיין סידר את הארגזים על השולחן. חיכינו ליד הכניסה וקראנו את השלט החדש שתלו מעל הדלת. "
    "לפני שחזרנו הביתה קנינו גם כיכר לחם ועברנו בגינה הציבורית. הילדים רצו לראות אם המים עדיין זורמים "
    "במזרקה, ואנחנו ישבנו כמה דקות על הספסל בצל. אחר כך אספנו את השקיות והמשכנו בשביל הצר שעובר לאורך הגדר. "
    "כשהגענו סוף סוף הביתה מצאנו על המדרגה מכתב שהשליח השאיר בשבילנו. הנחנו את הדברים על השולחן ופתחנו "
    "את המכתב יחד, כי רצינו לדעת אם הטיול שתכננו לשבוע הבא עדיין מתקיים."
)


def build_htr_artifact_preview(q: dict, *, corpus_paths: tuple[Path, ...] = ()) -> dict:
    """Show Hebrew handwriting previews with their exact targets."""
    from dataclasses import replace

    from document_synth.crossouts import CROSSOUT_MODES
    from document_synth.disfluencies import DEFAULT_OVERWRITE_FACE_RATE, DISFLUENCY_MODES
    from document_synth.htr_lines import (
        ExternalCorpus, HebrewTextSampler, eligible_hebrew_fonts, extract_line_cutout,
        mixed_token_spec, sample_htr_page_config,
    )
    from document_synth.overcrops import OVERCROP_MODES
    from document_synth.second_baseline import INSERTION_LENGTHS, INSERTION_MARKS
    from document_synth.synth import _default_htr_spec, generate_full_page

    seed = int(q.get("seed", ["44"])[0])
    if not 0 <= seed < 2**31:
        raise ValueError("Seed must be between 0 and 2147483647")
    mode = q.get("case", ["mixed"])[0]
    overcrop = mode == "overcrop"
    mixed_token = mode == "mixed_token"
    text_source = mode == "text_source"
    disfluency = mode == "disfluency"
    second_baseline = mode in ("insertion", "spillover")
    crossout = not (overcrop or mixed_token or text_source or disfluency or second_baseline)
    if disfluency:
        style = q.get("disfluency_mode", ["mixed"])[0]
        overwrite_face = q.get("overwrite_face", ["mixed"])[0]
        overwrite_rates = {"mixed": DEFAULT_OVERWRITE_FACE_RATE, "same": 0.0, "alternate": 1.0}
        if style not in DISFLUENCY_MODES or overwrite_face not in overwrite_rates:
            raise ValueError("Choose a handwriting disfluency and overwrite font.")
    elif overcrop:
        style = q.get("crop_mode", ["mixed"])[0]
    elif mode == "insertion":
        style = q.get("insertion_mark", ["mixed"])[0]
        insertion_length = q.get("insertion_length", ["mixed"])[0]
        if style not in INSERTION_MARKS:
            raise ValueError("Choose an insertion mark.")
        if insertion_length not in INSERTION_LENGTHS:
            raise ValueError("Choose an inserted span length.")
    elif mode == "spillover":
        style = "unmarked"
    elif crossout:
        style = q.get("style", ["auto"])[0]
    else:
        style = "mixed"
    if overcrop and style not in OVERCROP_MODES:
        raise ValueError("Choose an overcrop direction")
    if crossout and mode not in CROSSOUT_MODES[1:]:
        raise ValueError("Choose an HTR artifact")
    if text_source:
        if not corpus_paths:
            raise ValueError("Enter at least one local text source path.")
        sampler = HebrewTextSampler.from_corpus_files(corpus_paths)
        sources = {f"external_corpus:{i}": path.name for i, path in enumerate(corpus_paths, 1)}
    elif second_baseline:
        sampler = HebrewTextSampler(external_corpora=(ExternalCorpus((_SECOND_BASELINE_PASSAGE,), (0,)),))
    if mixed_token:
        fonts = [f for f in eligible_hebrew_fonts() if set("0123456789-׳") <= set(f["mixed_token_chars"])]
        if not fonts:
            raise ValueError("No handwriting fonts with the required numerals and geresh")
    elif text_source or second_baseline:
        fonts = eligible_hebrew_fonts()
        if not fonts:
            raise ValueError("No Hebrew handwriting fonts are available.")
    rng = np.random.default_rng(seed)
    render_seed = seed
    for _ in range(16 if second_baseline else 8):
        base, _, _, _ = sample_htr_page_config(np.random.default_rng(render_seed), seed=render_seed)
        cfg = replace(base, crossouts=mode if crossout else "off",
                      crossout_style=style if crossout else "auto", crossout_rate=0.38,
                      clutter="off", allow_surround=False).validate()
        htr_spec = None
        if overcrop:
            htr_spec = {**_default_htr_spec(render_seed), "overcrop_rate": 1.0}
        elif disfluency:
            htr_spec = {
                **_default_htr_spec(render_seed), "disfluency_mode": style, "disfluency_rate": 0.60,
                "overwrite_face_rate": overwrite_rates[overwrite_face],
            }
        elif second_baseline:
            font = fonts[int(np.random.default_rng(render_seed).integers(len(fonts)))]
            htr_spec = {
                "font_archive_path": font["path"], **sampler.render_text_spec(font),
                "line_spacing_range": (52, 72), "second_baseline_mode": mode,
                "second_baseline_rate": 0.65, "insertion_mark": style, "include_transcript": True,
            }
            if mode == "insertion":
                htr_spec["insertion_length"] = insertion_length
        elif mixed_token or text_source:
            font = fonts[int(np.random.default_rng(render_seed).integers(len(fonts)))]
            if text_source:
                htr_spec = {
                    "font_archive_path": font["path"], **sampler.render_text_spec(font),
                    "skip_skeleton": True, "include_transcript": True,
                }
            else:
                htr_spec = {
                    **_default_htr_spec(render_seed), "font_archive_path": font["path"], **mixed_token_spec(font, 1.0),
                }
        # Long forced insertions need room for several words on both baselines.
        page_w = 1088 if mode == "insertion" and insertion_length in ("3", "4", "half") else 768
        page = generate_full_page(cfg, page_w=page_w, page_h=960, htr_spec=htr_spec)
        crops = []
        if page["transcript"] is not None:
            crop_rng = np.random.default_rng(render_seed)
            width, height = page["raster"].size
            for number, line in enumerate(page["htr_lines"], 1):
                if (crossout and "artifact" not in line) or (mixed_token and "mixed_token" not in line):
                    continue
                if disfluency and "disfluency" not in line:
                    continue
                if second_baseline and "second_baseline" not in line:
                    continue
                crop_info = {}
                cutout = extract_line_cutout(
                    page["raster"], page["alpha_gt"], line, crop_rng,
                    overcrop_info=crop_info, overcrop_mode=style, overcrop_seed=render_seed + number - 1,
                )
                if cutout is not None and (not overcrop or crop_info):
                    crop, crop_style = cutout
                    crops.append({
                        "number": number,
                        "image": _data_url(crop),
                        "text": line["text"],
                        "artifact": line.get("artifact"),
                        **({"overcrop": crop_info} if crop_info else {}),
                        **({"mixed_token": line["mixed_token"]} if mixed_token else {}),
                         **({"disfluency": line["disfluency"]} if disfluency else {}),
                         **({"second_baseline": line["second_baseline"]} if second_baseline else {}),
                        **({"text_source": sources[line["text_source"]]} if text_source else {}),
                        "crop_style": crop_style,
                        "polygon": " ".join(f"{1000*x/width:.2f},{1000*y/height:.2f}" for x, y in line["polygon_px"]),
                    })
            if crops:
                return {
                    "config": {
                        "seed": seed, "render_seed": render_seed, "case": mode, "style": style,
                        **({"overwrite_face": overwrite_face} if disfluency else {}),
                        **({"insertion_length": insertion_length} if mode == "insertion" else {}),
                    },
                    "page_image": _data_url(page["raster"]),
                    "transcript": page["transcript"],
                    "lines": crops,
                    "resolved": {key: page["resolved"][key] for key in ("source", "pen", "ruling", "degrade")},
                }
        render_seed = int(rng.integers(0, 2**31 - 1))
    if text_source:
        raise ValueError("No usable line crops from these text sources. Try another seed or check the source text.")
    raise ValueError("No complete page with a usable artifact crop for these settings. Try another seed.")


def save_htr_feedback(payload: dict, feedback_dir: Path = HTR_FEEDBACK_DIR) -> dict:
    """Keep the exact reviewed pixels and targets alongside the reviewer’s notes."""
    scope = payload.get("scope")
    note = str(payload.get("note") or "").strip()[:4000]
    if scope not in ("page", "line"):
        raise ValueError("Choose a review scope.")
    if not note:
        raise ValueError("Add a note about what should improve.")
    page = _decode_data_url_image(payload.get("page_image", ""))
    line = _decode_data_url_image(payload.get("line_image", ""))
    if page is None or line is None:
        raise ValueError("The reviewed page and line images are required.")

    now = datetime.now(timezone.utc)
    sample_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex}"
    sample_dir = feedback_dir / sample_id
    record = {
        "id": sample_id,
        "created_at": now.isoformat(),
        "scope": scope,
        "note": note,
        "config": payload["config"],
        "resolved": payload["resolved"],
        "page_text": payload["page_text"],
        "line": payload["line"],
        "files": {kind: f"/api/htr_feedback/{sample_id}/{kind}.png" for kind in ("page", "line")},
    }
    sample_dir.mkdir(parents=True)
    (sample_dir / "page.png").write_bytes(_png_bytes(page))
    (sample_dir / "line.png").write_bytes(_png_bytes(line))
    meta_tmp = sample_dir / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_tmp.replace(sample_dir / "meta.json")
    return record


def list_htr_feedback(feedback_dir: Path = HTR_FEEDBACK_DIR) -> list[dict]:
    paths = sorted(feedback_dir.glob("*/meta.json"), reverse=True)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths[:50]]


def save_orli_feedback(
    payload: dict,
    feedback_dir: Path | None = None,
) -> dict:
    """Persist feedback + exact preview images for an ORLI synthetic training sample."""
    fb_dir = feedback_dir or ORLI_FEEDBACK_DIR
    note = str(payload.get("note") or "").strip()
    tags_raw = payload.get("tags") or []
    tags = [str(t).strip()[:48] for t in tags_raw if str(t).strip()][:12]
    if not note and not tags:
        raise ValueError("Please enter a feedback note or pick at least one issue tag.")

    cfg_in = payload.get("config") or {}
    seed = int(cfg_in.get("seed", payload.get("seed", 0)))
    config_clean = {
        "seed": seed,
        "domain": str(cfg_in.get("domain", "hebrew_hand")),
        "composition": str(cfg_in.get("composition", "auto")),
        "page_3d": str(cfg_in.get("page_3d", "auto")),
        "curl": str(cfg_in.get("curl", "auto")),
        "ruling": str(cfg_in.get("ruling", "auto")),
        "marginalia": str(cfg_in.get("marginalia", "off")),
    }

    now = datetime.now(timezone.utc)
    uid = uuid.uuid4().hex[:6]
    sample_id = f"{now.strftime('%Y%m%d_%H%M%S')}_s{seed}_{uid}"

    samples_dir = fb_dir / "samples"
    sdir = samples_dir / sample_id
    jsonl_path = fb_dir / "feedback.jsonl"

    raw_im = _decode_data_url_image(payload.get("raw") or "")
    ov_im = _decode_data_url_image(payload.get("overlay") or "")
    resolved = payload.get("resolved") if isinstance(payload.get("resolved"), dict) else {}
    num_baselines = payload.get("num_baselines")
    reading_direction = str(payload.get("reading_direction") or resolved.get("reading_direction") or "ltr")

    if raw_im is None or ov_im is None:
        from document_synth.synth import generate_full_page
        from orli_ft.data import render_orli_overlay

        page = generate_full_page(SynthConfig(size=512, return_baselines=True, **config_clean).validate())
        raw_im = page["raster"]
        bls_px = page.get("baselines_px", [])
        ov_im = render_orli_overlay(raw_im, bls_px, gt_px=None, max_side=900)
        resolved = page["resolved"]
        num_baselines = len(bls_px)
        reading_direction = page.get("reading_direction", "ltr")

    with _LOCK:
        sdir.mkdir(parents=True, exist_ok=True)
        raw_im.save(sdir / "raw.jpg", format="JPEG", quality=90)
        ov_im.save(sdir / "overlay.jpg", format="JPEG", quality=90)
        record = {
            "id": sample_id,
            "created_at": now.isoformat(),
            "config": config_clean,
            "num_baselines": int(num_baselines) if num_baselines is not None else None,
            "reading_direction": reading_direction,
            "resolved": resolved,
            "tags": tags,
            "note": note,
            "files": {
                "raw": f"/api/orli_feedback/{sample_id}/raw.jpg",
                "overlay": f"/api/orli_feedback/{sample_id}/overlay.jpg",
            },
        }
        (sdir / "meta.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def list_orli_feedback(feedback_dir: Path | None = None) -> list[dict]:
    fb_dir = feedback_dir or ORLI_FEEDBACK_DIR
    jsonl_path = fb_dir / "feedback.jsonl"
    if not jsonl_path.is_file():
        return []
    items: list[dict] = []
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("id"):
            items.append(rec)
    items.reverse()
    return items


def delete_orli_feedback(sample_id: str, feedback_dir: Path | None = None) -> bool:
    if not _SAFE_ID.match(sample_id):
        raise ValueError("Invalid feedback id")
    fb_dir = feedback_dir or ORLI_FEEDBACK_DIR
    jsonl_path = fb_dir / "feedback.jsonl"
    sdir = (fb_dir / "samples" / sample_id).resolve()
    samples_root = (fb_dir / "samples").resolve()
    removed = False
    with _LOCK:
        if jsonl_path.is_file():
            kept_lines: list[str] = []
            for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    kept_lines.append(line)
                    continue
                if rec.get("id") == sample_id:
                    removed = True
                else:
                    kept_lines.append(line)
            tmp = jsonl_path.with_suffix(".jsonl.tmp")
            tmp.write_text(("\n".join(kept_lines) + ("\n" if kept_lines else "")), encoding="utf-8")
            os.replace(tmp, jsonl_path)
        if samples_root in sdir.parents and sdir.is_dir():
            shutil.rmtree(sdir, ignore_errors=True)
            removed = True
    return removed


def resolve_orli_feedback_file(
    sample_id: str,
    filename: str,
    feedback_dir: Path | None = None,
) -> Path:
    if not _SAFE_ID.match(sample_id) or filename not in ("raw.jpg", "overlay.jpg", "meta.json"):
        raise ValueError("Invalid feedback file request")
    fb_dir = feedback_dir or ORLI_FEEDBACK_DIR
    samples_root = (fb_dir / "samples").resolve()
    cand = (samples_root / sample_id / filename).resolve()
    if samples_root not in cand.parents or not cand.is_file():
        raise FileNotFoundError(f"Feedback file not found: {sample_id}/{filename}")
    return cand


def list_val_catalog(run_probes: list[dict] | None = None) -> list[dict]:
    """Return all selectable validation samples (real, all 30 wild, all 30 VAL_SPECS, 3D val, and OOD packs)."""
    from ink_sep.train import VAL_3D_SPECS, VAL_SPECS

    snap_probe_ids = {str(p.get("id", "")) for p in (run_probes or [])}
    snap_probe_files = {_probe_copy_name(p) for p in (run_probes or [])}

    items: list[dict] = []
    if REAL_PAGE.is_file():
        items.append(
            {
                "id": "real_0p1",
                "group": "Real Smartphone Page",
                "label": "0_p1.jpg (Full 768×1024)",
                "copy_name": "0_p1.jpg",
                "has_gt": False,
                "in_snapshots": "real_0p1_full" in snap_probe_ids,
            }
        )

    wild_list = list_in_the_wild_samples(IN_THE_WILD_DIR)
    # Put samples NOT in periodic snapshots first so it's easy to explore unseen wild pages!
    wild_extra = []
    wild_snap = []
    for w in wild_list:
        fname = str(w["filename"])
        in_snaps = (str(w["id"]) in snap_probe_ids) or (fname in snap_probe_files)
        decade = w.get("decade_written") or ""
        ext = w.get("doc_ext") or ""
        leg = w.get("legibility_score")
        meta = ", ".join(b for b in (decade, ext, f"leg={leg}" if leg is not None else "") if b)
        entry = {
            "id": f"wild_file:{fname}",
            "group": "In-the-Wild (in snapshots)" if in_snaps else "In-the-Wild (not in periodic snapshots)",
            "label": f"{fname}" + (f" ({meta})" if meta else ""),
            "copy_name": fname,
            "has_gt": False,
            "in_snapshots": in_snaps,
        }
        (wild_snap if in_snaps else wild_extra).append(entry)
    items.extend(wild_extra)
    items.extend(wild_snap)

    for idx, sp in enumerate(VAL_SPECS, start=1):
        dom = sp.get("domain", "mixed")
        rul = sp.get("ruling", "auto")
        clut = sp.get("clutter", "auto")
        deg = sp.get("degrade", "auto")
        items.append(
            {
                "id": f"val_spec:{idx - 1}",
                "group": "Fixed Synthetic Val (VAL_SPECS 1–30)",
                "label": f"val_{idx:02d} · {dom} · {rul} · {clut} · {deg} (s{sp['seed']})",
                "copy_name": f"val_{idx:02d}_s{sp['seed']}_{dom}",
                "has_gt": True,
                "in_snapshots": False,
            }
        )

    for idx, sp in enumerate(VAL_3D_SPECS, start=1):
        items.append(
            {
                "id": f"val_3d:{idx - 1}",
                "group": "3D Page-in-a-Box Validation (VAL_3D_SPECS 1–6)",
                "label": f"val3d_{idx:02d} · {sp.get('label', sp.get('page_3d'))} (s{sp['seed']})",
                "copy_name": f"val3d_{idx:02d}_s{sp['seed']}_{sp.get('page_3d')}",
                "has_gt": True,
                "in_snapshots": False,
            }
        )

    for idx, sp in enumerate(VAL_STAGE1_SPECS, start=1):
        items.append(
            {
                "id": f"stage1_val:{idx - 1}",
                "group": "Stage 1 Full-Page Val (Decoys / Spreads / 3D / UI)",
                "label": f"s1_{idx:02d} · {sp['tag']} ({sp.get('composition')}, 3D={sp.get('page_3d')}, decoy={sp.get('force_decoy')})",
                "copy_name": str(sp["tag"]),
                "has_gt": True,
                "in_snapshots": False,
            }
        )

    for ood in _ood_val_specs():
        items.append(
            {
                "id": ood["id"],
                "group": ood["group"],
                "label": ood["label"],
                "copy_name": ood["copy_name"],
                "has_gt": True,
                "in_snapshots": False,
            }
        )
    return items


def _load_cached_model(ckpt_path: Path) -> tuple[InkSepUNet, int, torch.device]:
    stat = ckpt_path.stat()
    key = (str(ckpt_path.resolve()), stat.st_mtime_ns, stat.st_size)
    if _INFER_CACHE["key"] == key and _INFER_CACHE["model"] is not None:
        return _INFER_CACHE["model"], int(_INFER_CACHE["step"]), _INFER_CACHE["device"]  # type: ignore[return-value]
    device = _select_infer_device()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = InkSepUNet.from_state_dict(ckpt["model_state"]).to(device)
    model.eval()
    step = int(ckpt.get("step", 0))
    _INFER_CACHE["key"] = key
    _INFER_CACHE["model"] = model
    _INFER_CACHE["step"] = step
    _INFER_CACHE["device"] = device
    return model, step, device


def _load_cached_stage1_model(ckpt_path: Path) -> tuple[InkRegionDetector, int, torch.device]:
    stat = ckpt_path.stat()
    key = (str(ckpt_path.resolve()), stat.st_mtime_ns, stat.st_size)
    if _STAGE1_CACHE["key"] == key and _STAGE1_CACHE["model"] is not None:
        return _STAGE1_CACHE["model"], int(_STAGE1_CACHE["step"]), _STAGE1_CACHE["device"]  # type: ignore[return-value]
    device = _select_infer_device()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = InkRegionDetector.from_state_dict(ckpt["model_state"]).to(device)
    model.eval()
    step = int(ckpt.get("step", 0))
    _STAGE1_CACHE["key"] = key
    _STAGE1_CACHE["model"] = model
    _STAGE1_CACHE["step"] = step
    _STAGE1_CACHE["device"] = device
    return model, step, device


def _resolve_checkpoint_path(rdir: Path, ckpt_choice: str) -> tuple[str, Path]:
    if ckpt_choice not in ("latest", "best"):
        raise ValueError(f"Unsupported checkpoint: {ckpt_choice!r}")
    ckpt_path = rdir / "checkpoints" / f"{ckpt_choice}.pt"
    if not ckpt_path.is_file():
        alt = "best" if ckpt_choice == "latest" else "latest"
        alt_path = rdir / "checkpoints" / f"{alt}.pt"
        if alt_path.is_file():
            return alt, alt_path
        raise FileNotFoundError(f"No checkpoints found for run {rdir.name}")
    return ckpt_choice, ckpt_path


def _cap_preview_img(im: Image.Image, max_side: int = 1280) -> Image.Image:
    mw = max(im.size)
    if mw > max_side:
        sc = float(max_side) / float(mw)
        return im.resize((max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))), Image.Resampling.LANCZOS)
    return im


def _load_eval_sample_from_payload(payload: dict, tile_size: int = 384) -> dict:
    """Resolve an eval sample (upload, 0_p1, wild, VAL_SPECS, VAL_3D_SPECS, VAL_STAGE1_SPECS, or OOD)."""
    from ink_sep.train import VAL_SPECS

    max_side = max(256, min(1600, int(payload.get("max_side", 1024))))
    uploaded_data = payload.get("uploaded_image")
    sample_id = str(payload.get("sample_id") or "")

    gt_alpha: np.ndarray | None = None
    gt_skel: np.ndarray | None = None
    gt_dist: np.ndarray | None = None
    gt_stage1: dict[str, np.ndarray] | None = None
    subtitle = ""
    copy_name = ""
    label = ""

    if uploaded_data:
        raw_str = str(uploaded_data)
        if "," in raw_str and raw_str.startswith("data:"):
            raw_str = raw_str.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_str)
        if len(img_bytes) > 15_000_000:
            raise ValueError("Uploaded image exceeds 15 MB limit")
        pil_im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_w, orig_h = pil_im.size
        if max(orig_w, orig_h) > max_side:
            sc = max_side / float(max(orig_w, orig_h))
            pil_im = pil_im.resize((max(1, int(round(orig_w * sc))), max(1, int(round(orig_h * sc)))), Image.Resampling.LANCZOS)
        rgb_u8 = np.asarray(pil_im, dtype=np.uint8)
        uname = Path(str(payload.get("uploaded_name") or "uploaded_image.png")).name
        copy_name = uname
        label = f"Temp Upload: {uname}"
        subtitle = f"Ephemeral browser upload (not stored on disk) · orig {orig_w}×{orig_h} → infer {rgb_u8.shape[1]}×{rgb_u8.shape[0]}"
    elif sample_id == "real_0p1":
        if not REAL_PAGE.is_file():
            raise FileNotFoundError("0_p1.jpg not found")
        pil_im = Image.open(REAL_PAGE).convert("RGB")
        if max(pil_im.size) > max_side:
            sc = max_side / float(max(pil_im.size))
            pil_im = pil_im.resize((max(1, int(round(pil_im.width * sc))), max(1, int(round(pil_im.height * sc)))), Image.Resampling.LANCZOS)
        rgb_u8 = np.asarray(pil_im, dtype=np.uint8)
        copy_name = "0_p1.jpg"
        label = "0_p1.jpg (Real Full Page)"
        subtitle = f"Real smartphone photograph · {rgb_u8.shape[1]}×{rgb_u8.shape[0]}"
    elif sample_id.startswith("wild_file:"):
        fname = sample_id[len("wild_file:") :]
        wdir = IN_THE_WILD_DIR.resolve()
        fpath = (wdir / fname).resolve()
        try:
            fpath.relative_to(wdir)
        except ValueError as exc:
            raise ValueError("Invalid wild filename") from exc
        if not fpath.is_file():
            raise FileNotFoundError(f"Wild sample not found: {fname}")
        pil_im = Image.open(fpath).convert("RGB")
        orig_w, orig_h = pil_im.size
        if max(orig_w, orig_h) > max_side:
            sc = max_side / float(max(orig_w, orig_h))
            pil_im = pil_im.resize((max(1, int(round(orig_w * sc))), max(1, int(round(orig_h * sc)))), Image.Resampling.LANCZOS)
        rgb_u8 = np.asarray(pil_im, dtype=np.uint8)
        copy_name = fname
        label = f"Wild: {fname}"
        subtitle = f"In-the-wild page · orig {orig_w}×{orig_h} → infer {rgb_u8.shape[1]}×{rgb_u8.shape[0]}"
    elif sample_id.startswith("stage1_val:"):
        idx = int(sample_id.split(":", 1)[1])
        if idx < 0 or idx >= len(VAL_STAGE1_SPECS):
            raise ValueError(f"Invalid stage1_val index: {idx}")
        sp = VAL_STAGE1_SPECS[idx]
        s = generate_stage1_sample(
            seed=int(sp["seed"]),
            target_h=int(sp.get("h", 640)),
            target_w=int(sp.get("w", 480)),
            texture_split="holdout",
            exotic_split="holdout",
            composition=sp.get("composition"),
            domain=str(sp.get("domain", "mixed")),
            clutter=str(sp.get("clutter", "auto")),
            page_3d=str(sp.get("page_3d", "auto")),
            pen=str(sp.get("pen", "auto")),
            ruling=str(sp.get("ruling", "auto")),
            stroke_scale=str(sp.get("stroke_scale", "auto")),
            force_thumb=sp.get("force_thumb"),
            force_decoy=sp.get("force_decoy"),
            allow_rot90=False,
        )
        rgb_u8 = s["rgb_u8"]
        gt_stage1 = {
            "ink_region": s["ink_region"][0].numpy(),
            "ink_core": s["ink_core"][0].numpy(),
            "page_mask": s["page_mask"][0].numpy(),
            "decoy_mask": s["decoy_mask"][0].numpy(),
        }
        copy_name = str(sp["tag"])
        label = f"Stage 1 Val #{idx + 1:02d} · {sp['tag']}"
        subtitle = f"Full-page Stage 1 val · comp={sp.get('composition')}, 3D={sp.get('page_3d')}, decoy={sp.get('force_decoy')}, thumb={sp.get('force_thumb')}"
    elif sample_id.startswith("val_spec:"):
        idx = int(sample_id.split(":", 1)[1])
        if idx < 0 or idx >= len(VAL_SPECS):
            raise ValueError(f"Invalid val_spec index: {idx}")
        d = dict(VAL_SPECS[idx])
        d["size"] = tile_size
        d["texture_split"] = "off"
        d["exotic_split"] = "off"
        d["hard_shadows"] = False
        d["page_3d"] = "off"
        res = generate_patch(SynthConfig(**d).validate())
        rgb_u8 = np.asarray(res["raster"], dtype=np.uint8)
        gt_alpha = res["alpha_gt"]
        gt_skel = res["skel_gt"]
        gt_dist = res["distractor_gt"]
        copy_name = f"val_{idx + 1:02d}_s{d['seed']}_{d['domain']}"
        label = f"VAL_SPECS #{idx + 1:02d} ({d['domain']})"
        subtitle = f"Fixed synthetic val · seed={d['seed']}, ruling={d.get('ruling')}, clutter={d.get('clutter')}, degrade={d.get('degrade')}"
    elif sample_id.startswith("val_3d:"):
        from document_synth.synth import _texture_paths
        from ink_sep.train import VAL_3D_SPECS

        idx = int(sample_id.split(":", 1)[1])
        if idx < 0 or idx >= len(VAL_3D_SPECS):
            raise ValueError(f"Invalid val_3d index: {idx}")
        sp = VAL_3D_SPECS[idx]
        d = {k: v for k, v in sp.items() if k != "label"}
        d["size"] = tile_size
        d["texture_split"] = "holdout" if _texture_paths("holdout") else "off"
        d["exotic_split"] = "off"
        d["hard_shadows"] = True
        res = generate_patch(SynthConfig(**d).validate())
        rgb_u8 = np.asarray(res["raster"], dtype=np.uint8)
        gt_alpha = res["alpha_gt"]
        gt_skel = res["skel_gt"]
        gt_dist = res["distractor_gt"]
        copy_name = f"val3d_{idx + 1:02d}_s{d['seed']}_{d.get('page_3d')}"
        label = f"VAL_3D #{idx + 1:02d} · {sp.get('label', d.get('page_3d'))}"
        subtitle = f"3D validation · page_3d={d.get('page_3d')}, bg={d.get('bg_depth')}, ruling={d.get('ruling')}, clutter={d.get('clutter')}"
    else:
        ood_map = {x["id"]: x for x in _ood_val_specs()}
        if sample_id not in ood_map:
            raise ValueError(f"Unknown sample_id: {sample_id!r}")
        spec = ood_map[sample_id]
        res = generate_patch(SynthConfig(**spec["cfg"]).validate())
        rgb_u8 = np.asarray(res["raster"], dtype=np.uint8)
        gt_alpha = res["alpha_gt"]
        gt_skel = res["skel_gt"]
        gt_dist = res["distractor_gt"]
        copy_name = spec["copy_name"]
        label = spec["label"]
        subtitle = f"OOD synthetic probe · {res['resolved'].get('source', '')} · {res['resolved'].get('ruling', '')} · {res['resolved'].get('degrade', '')}"

    return {
        "rgb_u8": rgb_u8,
        "gt_alpha": gt_alpha,
        "gt_skel": gt_skel,
        "gt_dist": gt_dist,
        "gt_stage1": gt_stage1,
        "label": label,
        "copy_name": copy_name,
        "subtitle": subtitle,
    }


def _render_prob_heatmap_u8(prob: np.ndarray, rgb: tuple[int, int, int]) -> Image.Image:
    p = np.clip(prob, 0.0, 1.0)[..., None]
    bg = np.array([22.0, 26.0, 32.0], dtype=np.float32)
    fg = np.array(rgb, dtype=np.float32)
    out = bg * (1.0 - p) + fg * p
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8), mode="RGB")


def run_on_demand_inference(
    run_id: str,
    payload: dict,
    runs_dir: Path = RUNS_DIR,
    custom_run_path: str | None = None,
) -> dict:
    """Run checkpoint inference for either a Stage 1 or Stage 2 run on any catalog sample or upload."""
    rdir = _resolve_run_dir(run_id, runs_dir=runs_dir, custom_run_path=custom_run_path)
    busy_reason = _is_training_active(rdir, runs_dir)
    if busy_reason:
        raise TrainingActiveError(f"Inference disabled while training is active: {busy_reason}")

    cfg_run = _read_json_safe(rdir / "config.json") or {}
    st_run = _read_json_safe(rdir / "status.json") or {}
    stage = _detect_run_stage(cfg_run if isinstance(cfg_run, dict) else {}, st_run if isinstance(st_run, dict) else {})
    ckpt_choice, ckpt_path = _resolve_checkpoint_path(rdir, str(payload.get("checkpoint", "best" if stage == "stage1_ink_region" else "latest")))
    tile_size = int(cfg_run.get("size", 384)) if isinstance(cfg_run, dict) else 384
    border_pad = max(0, min(160, int(payload.get("border_pad", 0))))

    loaded = _load_eval_sample_from_payload(payload, tile_size=tile_size)
    rgb_u8 = loaded["rgb_u8"]
    gt_alpha = loaded["gt_alpha"]
    gt_skel = loaded["gt_skel"]
    gt_dist = loaded["gt_dist"]
    gt_stage1 = loaded["gt_stage1"]
    label = loaded["label"]
    copy_name = loaded["copy_name"]
    subtitle = loaded["subtitle"]

    # --- Branch A: Stage 1 InkRegionDetector Inference ---
    if stage == "stage1_ink_region":
        roi_thresh = float(payload.get("roi_thresh", 0.25))
        roi_pad = max(0, min(120, int(payload.get("roi_pad", 40))))
        t0 = time.perf_counter()
        with _INFER_LOCK:
            busy2 = _is_training_active(rdir, runs_dir)
            if busy2:
                raise TrainingActiveError(f"Inference disabled while training is active: {busy2}")
            m1, step, device = _load_cached_stage1_model(ckpt_path)
            pred = predict_page(m1, rgb_u8, device=device, max_side=640)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        p_ink = pred["ink_region_prob"]
        p_page = pred["page_prob"]
        rois = extract_ink_rois(p_ink, thresh=roi_thresh, pad_px=roi_pad)
        ov_im = render_stage1_overlay(rgb_u8, p_ink, p_page, rois=rois, thresh=roi_thresh)

        stats: dict[str, object] = {
            "stage": "stage1_ink_region",
            "n_rois": len(rois),
            "roi_area_pct": round(100.0 * sum(r["area_frac"] for r in rois), 2),
            "ink_region_pct": round(100.0 * float((p_ink >= roi_thresh).mean()), 2),
            "page_area_pct": round(100.0 * float((p_page >= 0.50).mean()), 2),
            "infer_ms": infer_ms,
            "checkpoint": ckpt_choice,
            "step": step,
            "device": str(device),
            "size": f"{rgb_u8.shape[1]}×{rgb_u8.shape[0]}",
        }
        files: dict[str, str] = {
            "input": _data_url(_cap_preview_img(Image.fromarray(rgb_u8, mode="RGB"))),
            "stage1_overlay": _data_url(_cap_preview_img(ov_im)),
            "ink_region_map": _data_url(_cap_preview_img(_render_prob_heatmap_u8(p_ink, (34, 225, 125)))),
            "page_mask_map": _data_url(_cap_preview_img(_render_prob_heatmap_u8(p_page, (56, 189, 248)))),
        }
        has_gt = gt_stage1 is not None
        if has_gt and gt_stage1 is not None:
            g_reg = gt_stage1["ink_region"] > 0.5
            g_core = gt_stage1["ink_core"] > 0.5
            g_pm = gt_stage1["page_mask"] > 0.5
            g_dec = gt_stage1["decoy_mask"] > 0.5
            pr = p_ink >= roi_thresh
            pr_tight = p_ink >= 0.40
            if g_core.any():
                stats["ink_pixel_recall"] = round(100.0 * float((pr & g_core).sum() / g_core.sum()), 2)
            tp = float((pr_tight & g_reg).sum())
            fp = float((pr_tight & ~g_reg).sum())
            fn = float((~pr_tight & g_reg).sum())
            stats["region_f1"] = round((2.0 * tp) / max(1.0, 2.0 * tp + fp + fn), 4)
            if (~g_pm).any():
                stats["offpage_fpr"] = round(100.0 * float((pr & ~g_pm).sum() / (~g_pm).sum()), 2)
            if g_dec.any():
                stats["decoy_media_fpr"] = round(100.0 * float((pr & g_dec).sum() / g_dec.sum()), 2)
            pm_pred = p_page >= 0.5
            stats["page_iou"] = round(float((pm_pred & g_pm).sum()) / max(1.0, float((pm_pred | g_pm).sum())), 4)
            gt_ov = render_stage1_overlay(rgb_u8, gt_stage1["ink_region"], gt_stage1["page_mask"], thresh=0.25)
            files["gt_overlay"] = _data_url(_cap_preview_img(gt_ov))

        return {
            "run_id": rdir.name,
            "mode": "stage1",
            "label": label,
            "copy_name": copy_name,
            "subtitle": subtitle,
            "has_gt": has_gt,
            "rois": rois,
            "stats": stats,
            "files": files,
        }

    # --- Branch B: Stage 2 InkSepUNet Standalone Inference ---
    t0 = time.perf_counter()
    with _INFER_LOCK:
        busy2 = _is_training_active(rdir, runs_dir)
        if busy2:
            raise TrainingActiveError(f"Inference disabled while training is active: {busy2}")
        model, step, device = _load_cached_model(ckpt_path)
        h, w = rgb_u8.shape[:2]
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        if border_pad > 0:
            bp = min(border_pad, h - 1, w - 1)
            rgb_p = F.pad(rgb_t, (bp, bp, bp, bp), mode="reflect")
            out = predict_tiled(model, rgb_p, tile_size=tile_size)
            alpha = out["alpha"][0, 0, bp : bp + h, bp : bp + w].cpu().numpy()
            skel = out["skel"][0, 0, bp : bp + h, bp : bp + w].cpu().numpy()
        elif max(h, w) > tile_size:
            out = predict_tiled(model, rgb_t, tile_size=tile_size)
            alpha = out["alpha"][0, 0].cpu().numpy()
            skel = out["skel"][0, 0].cpu().numpy()
        else:
            out = predict_padded(model, rgb_t)
            alpha = out["alpha"][0, 0].cpu().numpy()
            skel = out["skel"][0, 0].cpu().numpy()
    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    pred_bin = (alpha > 0.30) | (skel > 0.45)
    stats = {
        "stage": "stage2_ink_sep",
        "pred_ink_pct": round(float(pred_bin.mean() * 100.0), 2),
        "alpha_max": round(float(alpha.max()), 3),
        "infer_ms": infer_ms,
        "checkpoint": ckpt_choice,
        "step": step,
        "device": str(device),
        "border_pad": border_pad,
        "size": f"{rgb_u8.shape[1]}×{rgb_u8.shape[0]}",
    }

    files = {
        "input": _data_url(_cap_preview_img(Image.fromarray(rgb_u8, mode="RGB"))),
        "pred_alpha": _data_url(_cap_preview_img(_render_ink_gray_u8(alpha))),
        "pred_overlay": _data_url(_cap_preview_img(_render_pred_overlay_u8(rgb_u8, alpha, skel))),
    }

    has_gt = gt_alpha is not None and gt_skel is not None and gt_dist is not None
    if has_gt:
        bm = compute_batch_metrics(
            torch.from_numpy(alpha)[None, None],
            torch.from_numpy(skel)[None, None],
            torch.from_numpy(gt_alpha)[None, None],
            torch.from_numpy(gt_skel)[None, None],
            torch.from_numpy(gt_dist)[None, None],
        )
        stats["ink_f1"] = round(float(bm["ink_f1"]), 4)
        stats["skel_f1"] = round(float(bm["skel_f1"]), 4)
        stats["distractor_fpr"] = round(float(bm["distractor_fpr"]), 3)
        files["gt_alpha"] = _data_url(_cap_preview_img(_render_ink_gray_u8(gt_alpha)))
        files["error_map"] = _data_url(_cap_preview_img(_render_error_map_u8(rgb_u8, alpha, skel, gt_alpha)))

    return {
        "run_id": rdir.name,
        "mode": "stage2",
        "label": label,
        "copy_name": copy_name,
        "subtitle": subtitle,
        "has_gt": has_gt,
        "stats": stats,
        "files": files,
    }


def run_pipeline_inference(
    payload: dict,
    runs_dir: Path = RUNS_DIR,
) -> dict:
    """Run full Strategy 2 pipeline: Stage 1 InkRegion -> Paper-Fill ROIs -> Stage 2 Local InkSep -> Blank Canvas."""
    s1_id = str(payload.get("stage1_run_id") or "")
    s2_id = str(payload.get("stage2_run_id") or "")
    if not s1_id or not s2_id:
        raise ValueError("Both stage1_run_id and stage2_run_id are required")

    rdir1 = _resolve_run_dir(s1_id, runs_dir=runs_dir)
    rdir2 = _resolve_run_dir(s2_id, runs_dir=runs_dir)
    for rd in (rdir1, rdir2):
        busy = _is_training_active(rd, runs_dir)
        if busy:
            raise TrainingActiveError(f"Inference disabled while training is active: {busy}")

    ck1_name, ck1_path = _resolve_checkpoint_path(rdir1, str(payload.get("stage1_checkpoint", "best")))
    ck2_name, ck2_path = _resolve_checkpoint_path(rdir2, str(payload.get("stage2_checkpoint", "latest")))

    cfg2 = _read_json_safe(rdir2 / "config.json") or {}
    tile_size = int(cfg2.get("size", 384)) if isinstance(cfg2, dict) else 384
    roi_thresh = float(payload.get("roi_thresh", 0.25))
    roi_pad = max(0, min(120, int(payload.get("roi_pad", 40))))

    loaded = _load_eval_sample_from_payload(payload, tile_size=tile_size)
    rgb_u8 = loaded["rgb_u8"]
    gt_alpha = loaded["gt_alpha"]
    gt_skel = loaded["gt_skel"]
    gt_dist = loaded["gt_dist"]
    H, W = rgb_u8.shape[:2]

    with _INFER_LOCK:
        for rd in (rdir1, rdir2):
            busy = _is_training_active(rd, runs_dir)
            if busy:
                raise TrainingActiveError(f"Inference disabled while training is active: {busy}")

        t0 = time.perf_counter()
        m1, step1, dev1 = _load_cached_stage1_model(ck1_path)
        s1_out = predict_page(m1, rgb_u8, device=dev1, max_side=640)
        p_ink = s1_out["ink_region_prob"]
        p_page = s1_out["page_prob"]
        rois = extract_ink_rois(p_ink, thresh=roi_thresh, pad_px=roi_pad)
        stage1_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        m2, step2, dev2 = _load_cached_model(ck2_path)
        roi_outputs: list[dict] = []
        # Also build a full-page paper-fill preview showing what Stage 2 actually sees inside the ROIs
        filled_preview = np.full_like(rgb_u8, 24)
        for r in rois:
            y0, x0, y1, x1 = r["box"]
            crop_rgb = rgb_u8[y0:y1, x0:x1]
            valid = (p_page[y0:y1, x0:x1] >= 0.50).astype(np.float32)
            if valid.sum() < 16:
                valid = (p_ink[y0:y1, x0:x1] >= roi_thresh).astype(np.float32)
            filled = apply_paper_fill(crop_rgb, valid, dilate_px=0, smooth_sigma=4.0)
            filled_preview[y0:y1, x0:x1] = filled
            rgb_t = torch.from_numpy(np.ascontiguousarray(filled)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(dev2)
            if max(filled.shape[:2]) > tile_size:
                out2 = predict_tiled(m2, rgb_t, tile_size=tile_size)
            else:
                out2 = predict_padded(m2, rgb_t)
            roi_outputs.append(
                {
                    "box": r["box"],
                    "alpha": out2["alpha"][0, 0].cpu().numpy(),
                    "skel": out2["skel"][0, 0].cpu().numpy(),
                }
            )
        alpha, skel = composite_rois_to_canvas(
            H, W, roi_outputs, ink_region_prob=p_ink, soft_clip_low=0.12, soft_clip_high=0.28
        )
        stage2_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    pred_bin = (alpha > 0.30) | (skel > 0.45)
    stage1_ov = render_stage1_overlay(rgb_u8, p_ink, p_page, rois=rois, thresh=roi_thresh)
    stats: dict[str, object] = {
        "stage": "pipeline",
        "stage1_run": f"{rdir1.name} ({ck1_name}@{step1})",
        "stage2_run": f"{rdir2.name} ({ck2_name}@{step2})",
        "n_rois": len(rois),
        "roi_area_pct": round(100.0 * sum(r["area_frac"] for r in rois), 2),
        "pred_ink_pct": round(float(pred_bin.mean() * 100.0), 2),
        "stage1_ms": stage1_ms,
        "stage2_ms": stage2_ms,
        "infer_ms": round(stage1_ms + stage2_ms, 1),
        "device": str(dev2),
        "size": f"{W}×{H}",
    }
    files: dict[str, str] = {
        "input": _data_url(_cap_preview_img(Image.fromarray(rgb_u8, mode="RGB"))),
        "stage1_overlay": _data_url(_cap_preview_img(stage1_ov)),
        "paper_filled": _data_url(_cap_preview_img(Image.fromarray(filled_preview, mode="RGB"))),
        "pred_alpha": _data_url(_cap_preview_img(_render_ink_gray_u8(alpha))),
        "pred_overlay": _data_url(_cap_preview_img(_render_pred_overlay_u8(rgb_u8, alpha, skel))),
    }

    has_gt = gt_alpha is not None and gt_skel is not None and gt_dist is not None
    if has_gt:
        bm = compute_batch_metrics(
            torch.from_numpy(alpha)[None, None],
            torch.from_numpy(skel)[None, None],
            torch.from_numpy(gt_alpha)[None, None],
            torch.from_numpy(gt_skel)[None, None],
            torch.from_numpy(gt_dist)[None, None],
        )
        stats["ink_f1"] = round(float(bm["ink_f1"]), 4)
        stats["skel_f1"] = round(float(bm["skel_f1"]), 4)
        stats["distractor_fpr"] = round(float(bm["distractor_fpr"]), 3)
        files["gt_alpha"] = _data_url(_cap_preview_img(_render_ink_gray_u8(gt_alpha)))
        files["error_map"] = _data_url(_cap_preview_img(_render_error_map_u8(rgb_u8, alpha, skel, gt_alpha)))

    return {
        "run_id": f"{rdir1.name} → {rdir2.name}",
        "mode": "pipeline",
        "label": loaded["label"],
        "copy_name": loaded["copy_name"],
        "subtitle": loaded["subtitle"],
        "has_gt": has_gt,
        "rois": rois,
        "stats": stats,
        "files": files,
    }


_LINE_CUTOUT_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_LINE_CUTOUT_CACHE_ORDER: list[tuple[str, str, str]] = []
_LINE_CUTOUT_CACHE_MAX = 12


def list_line_cutout_sources() -> dict[str, Any]:
    """List available ORLI models + unlabeled sample images (in-the-wild & donated raw photos)."""
    from orli_ft.donated_align import DEFAULT_DONATED_DIR, DONATED_MODEL_SPECS, default_donated_model_key
    from orli_ft.model import pick_device

    models = [
        {"key": k, "label": v["label"], "available": Path(v["path"]).is_file()}
        for k, v in DONATED_MODEL_SPECS.items()
    ]
    wild_samples = [
        {
            "id": str(s["id"]),
            "label": str(s.get("label") or s.get("filename") or s["id"]),
            "filename": str(s.get("filename") or s["id"]),
            "group": "wild",
        }
        for s in list_real_sources()
        if Path(s["path"]).is_file()
    ]
    donated_samples: list[dict[str, Any]] = []
    if DEFAULT_DONATED_DIR.is_dir():
        for jpg in sorted(DEFAULT_DONATED_DIR.glob("*.jpg")):
            donated_samples.append(
                {
                    "id": jpg.stem,
                    "label": f"{jpg.stem[:8]} (raw photo)",
                    "filename": jpg.name,
                    "group": "donated",
                }
            )
    return {
        "device": str(pick_device("auto")),
        "default_model": default_donated_model_key(),
        "models": models,
        "wild_samples": wild_samples,
        "donated_samples": donated_samples,
    }


def run_line_cutouts_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the unified ``OrliPipeline.extract_cutouts`` (no page/areas/labels) on any image."""
    import math as _math
    from orli_ft.donated_align import DEFAULT_DONATED_DIR, default_donated_model_key, get_orli_pipeline
    from orli_ft.pipeline import (
        apply_rotation,
        build_unlabeled_cutouts_from_predictions,
        image_content_hash,
        load_image,
    )

    model_key = str(payload.get("model_key") or default_donated_model_key())
    poly_mode = str(payload.get("poly_mode") or "auto")
    crop_style = str(payload.get("crop_style") or "dimmed")
    if crop_style not in ("dimmed", "clean_white", "raw_bbox"):
        crop_style = "dimmed"
    rot_raw = payload.get("rot_deg", "auto")
    rot_deg = None if rot_raw in (None, "", "auto", "none") else int(rot_raw)
    max_lines = max(1, min(128, int(payload.get("max_lines") or 64)))
    force_rerun = bool(payload.get("force_rerun", False))

    source_kind = str(payload.get("source_kind") or "upload")
    source_id = str(payload.get("source_id") or "")
    source_label = str(payload.get("filename") or source_id or "uploaded-image")

    if payload.get("image_base64"):
        raw_im = load_image(str(payload["image_base64"]), apply_exif=True)
        source_kind = "upload"
    elif source_kind == "wild":
        src_map = {str(s["id"]): s for s in list_real_sources()}
        if source_id not in src_map:
            raise FileNotFoundError(f"Unknown in-the-wild image: {source_id!r}")
        raw_im = load_image(Path(src_map[source_id]["path"]), apply_exif=True)
        source_label = str(src_map[source_id].get("label") or src_map[source_id].get("filename") or source_id)
    elif source_kind == "donated":
        jpg = DEFAULT_DONATED_DIR / f"{source_id}.jpg"
        if not jpg.is_file():
            raise FileNotFoundError(f"Donated raw photo not found: {jpg}")
        raw_im = load_image(jpg, apply_exif=False)
        source_label = f"{source_id[:8]}.jpg (unlabeled)"
    else:
        raise ValueError("Provide either 'image_base64' or ('source_kind' + 'source_id')")

    pipe = get_orli_pipeline(model_key)
    img_hash = image_content_hash(raw_im)
    rot_key = "auto" if rot_deg is None else str(rot_deg % 360)
    cache_key = (img_hash, model_key, rot_key)

    cache_hit = False
    if (not force_rerun) and (cache_key in _LINE_CUTOUT_CACHE):
        cached = _LINE_CUTOUT_CACHE[cache_key]
        im_use = cached["im_use"]
        pred = cached["pred"]
        chosen_rot = cached["chosen_rot"]
        cache_hit = True
    else:
        chosen_rot = 0 if rot_deg is None else (rot_deg % 360)
        im_use = apply_rotation(raw_im, chosen_rot)
        pred = pipe.infer_raw(im_use, max_lines=max_lines, return_ink_mask=True)
        # Auto-fix sideways unlabeled photos when median baseline angle > 48°
        if rot_deg is None and pred["polylines_px"]:
            angs = [
                abs(_math.degrees(_math.atan2(pl[-1][1] - pl[0][1], pl[-1][0] - pl[0][0])))
                for pl in pred["polylines_px"]
                if len(pl) >= 2
            ]
            if angs and float(np.median(angs)) > 48.0:
                chosen_rot = 90
                im_use = apply_rotation(raw_im, chosen_rot)
                pred = pipe.infer_raw(im_use, max_lines=max_lines, return_ink_mask=True)

        _LINE_CUTOUT_CACHE[cache_key] = {"im_use": im_use, "pred": pred, "chosen_rot": chosen_rot}
        if cache_key in _LINE_CUTOUT_CACHE_ORDER:
            _LINE_CUTOUT_CACHE_ORDER.remove(cache_key)
        _LINE_CUTOUT_CACHE_ORDER.append(cache_key)
        while len(_LINE_CUTOUT_CACHE_ORDER) > _LINE_CUTOUT_CACHE_MAX:
            old_k = _LINE_CUTOUT_CACHE_ORDER.pop(0)
            _LINE_CUTOUT_CACHE.pop(old_k, None)

    result = build_unlabeled_cutouts_from_predictions(
        im_use,
        pred["polylines_px"],
        alpha_np=pred["ink_alpha"],
        eos_reached=pred["eos_reached"],
        poly_mode=poly_mode,
        rot_deg=chosen_rot,
        model_id=model_key,
        include_crops=True,
        crop_style=crop_style,
        crop_max_w=900,
        include_mask_previews=True,
        include_raw_preview=True,
        preview_max_side=1280,
        orli_ms=pred["infer_ms"],
    )
    result["source_kind"] = source_kind
    result["source_id"] = source_id or img_hash
    result["source_label"] = source_label
    result["cache_hit"] = cache_hit
    result["runtime"] = pipe.runtime_info()
    if payload.get("alignheb"):
        from alignheb.preprocess import make_strip
        result["strip"] = make_strip(im_use, result["lines"], pred["ink_alpha"],
                                     payload.get("strip_height", 32), payload.get("strip_gap", 12))
    return result


class Handler(BaseHTTPRequestHandler):
    runs_dir: Path = RUNS_DIR

    def respond(self, status: int, body, content_type: str):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        try:
            if url.path == "/":
                return self.respond(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb":
                return self.respond(200, (HERE.parent / "alignheb" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/synthetic":
                return self.respond(200, (HERE.parent / "alignheb" / "synthetic.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/jepa":
                gallery = HERE.parent / "alignheb" / ".jepa" / "gallery.html"
                if not gallery.is_file():
                    return self.respond(404, b"Run python -m alignheb.jepa_eval first.", "text/plain")
                return self.respond(200, gallery.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/jepa/v2":
                gallery = HERE.parent / "alignheb" / ".jepa" / "v2" / "gallery.html"
                if not gallery.is_file():
                    return self.respond(404, b"Run .venv/bin/python -m alignheb.jepa_v2_gallery first.", "text/plain")
                return self.respond(200, gallery.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/jepa/v3":
                gallery = HERE.parent / "alignheb" / ".jepa" / "v3" / "index.html"
                if not gallery.is_file():
                    return self.respond(404, b"Run .venv/bin/python -m alignheb.jepa_v3_review first.", "text/plain")
                return self.respond(200, gallery.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/jepa/v3/trained":
                gallery = HERE.parent / "alignheb" / ".jepa" / "v3" / "trained.html"
                if not gallery.is_file():
                    return self.respond(404, b"Run .venv/bin/python -m alignheb.jepa_v3_gallery first.", "text/plain")
                return self.respond(200, gallery.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/jepa/long":
                gallery = HERE.parent / "alignheb" / ".jepa" / "long" / "gallery.html"
                if not gallery.is_file():
                    return self.respond(404, b"Run .venv/bin/python -m alignheb.jepa_long_gallery first.", "text/plain")
                return self.respond(200, gallery.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/alignheb/experiments":
                return self.respond(200, (HERE.parent / "alignheb" / "experiments.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/alignheb/paired-example":
                import random
                from PIL import Image, ImageOps
                from alignheb import encoder, visual
                rng = random.Random(421)
                fonts = encoder.split_fonts()[0]
                text = "אבגא דהוז"
                chars = list(text.replace(" ", ""))
                views = []
                for font in fonts[:2]:
                    ink, centers = encoder.view(rng, font["id"], text)
                    views.append({"font": font["label"], "png": visual.png_url(ImageOps.invert(Image.fromarray(ink))),
                                  "centers": centers})
                return self.respond(200, {"characters": chars, "text": text, "views": views},
                                    "application/json; charset=utf-8")
            if url.path == "/api/alignheb/sinai":
                from alignheb import sinai
                sample = q.get("sample", [""])[0]
                if not sample:
                    fonts = [{"id": f["id"], "label": f["label"]} for f in sinai.control.eligible_fonts()]
                    return self.respond(200, {"samples": sinai.catalog(), "fonts": fonts}, "application/json; charset=utf-8")
                result = sinai.experiment(sample, q.get("source", ["orli"])[0], q.get("font", [""])[0],
                                          cap=q.get("cap", ["0"])[0] == "1")
                return self.respond(200, result, "application/json; charset=utf-8")
            if url.path == "/api/alignheb/sinai/file":
                from alignheb.sinai import sample_path
                suffix = q.get("suffix", [""])[0]
                mime = {".jpg": "image/jpeg", ".txt": "text/plain; charset=utf-8",
                        ".json": "application/json; charset=utf-8",
                        ".orli.json": "application/json; charset=utf-8"}
                if suffix not in mime:
                    raise ValueError("Unknown Sinai file type")
                path = sample_path(q.get("sample", [""])[0], suffix)
                return self.respond(200, path.read_bytes(), mime[suffix])
            if url.path == "/api/alignheb/experiment-summary":
                summary = HERE.parent / "alignheb" / "experiment-summary.json"
                if not summary.is_file():
                    return self.respond(404, {"error": "Aggregate results are not available"}, "application/json; charset=utf-8")
                return self.respond(200, json.loads(summary.read_text(encoding="utf-8")), "application/json; charset=utf-8")
            if url.path == "/api/alignheb/experiment":
                q = parse_qs(url.query, keep_blank_values=True)
                allowed = {"seed", "page_index", "line_width_factor", "rate", "pairing", "mode"}
                if set(q) - allowed or any(len(values) != 1 for values in q.values()):
                    raise ValueError("Unknown or repeated experiment parameter")
                seed = int(q.get("seed", ["42"])[0])
                page_index = int(q.get("page_index", ["0"])[0])
                factor = float(q.get("line_width_factor", ["2.5"])[0])
                rate = float(q.get("rate", ["0.2"])[0])
                if seed != 42 or not 0 <= page_index < 100 or factor not in (1, 2.5) or rate not in (0, 0.1, 0.2, 0.3):
                    raise ValueError("Expected seed 42, page_index 0–99, line_width_factor 1 or 2.5, and rate 0, 0.1, 0.2 or 0.3")
                from alignheb.visual import experiment_page
                pairing = q.get("pairing", ["random"])[0]
                mode = q.get("mode", ["substitute"])[0]
                if mode not in {"substitute", "edges", "insert", "delete", "mixed"}:
                    raise ValueError("Unknown transcript edit")
                return self.respond(200, experiment_page(seed, page_index, factor, rate, pairing, mode), "application/json; charset=utf-8")
            if url.path == "/api/alignheb/fonts":
                from alignheb.fonts import handwriting_fonts
                return self.respond(200, {"fonts": [{k: v for k, v in f.items() if k != "path"} for f in handwriting_fonts()]}, "application/json; charset=utf-8")
            if url.path == "/api/alignheb/font":
                from alignheb.fonts import font_bytes
                return self.respond(200, font_bytes(q.get("id", [""])[0]), "font/ttf")
            if url.path == "/api/alignheb/font-info":
                from alignheb.fonts import font_info
                return self.respond(200, font_info(q.get("id", [""])[0]), "application/json; charset=utf-8")
            if url.path == "/api/options":
                return self.respond(
                    200,
                    {
                        "sizes": [256, 384, 512],
                        "domains": list(DOMAINS),
                        "pens": list(PENS),
                        "stroke_scales": list(STROKE_SCALES),
                        "rulings": list(RULINGS),
                        "bleeds": list(BLEEDS),
                        "curls": list(CURLS),
                        "clutters": list(CLUTTERS),
                        "annotations": list(ANNOTATIONS),
                        "degrades": list(DEGRADES),
                        "compositions": list(COMPOSITIONS),
                        "page_3ds": list(PAGE_3D_MODES),
                        "bg_depths": list(BG_DEPTH_MODES),
                        "presets": PRESETS,
                        "stage1_presets": STAGE1_PRESETS,
                        "stage1_buckets": [f"{h}x{w}" for h, w in STAGE1_ASPECT_BUCKETS],
                        "feedback_path": str(FEEDBACK_DIR.relative_to(HERE.parent)),
                        "runs_dir": str(self.runs_dir),
                        "metric_meta": ALL_METRIC_META,
                        "real_sources": [
                            {k: v for k, v in s.items() if k != "path"}
                            for s in list_real_sources()
                        ],
                    },
                    "application/json; charset=utf-8",
                )
            if url.path == "/api/arch":
                model_key = q.get("model", ["stage2"])[0]
                if model_key == "stage1":
                    default_h, default_w = "640", "480"
                elif model_key == "pipeline":
                    default_h, default_w = "1024", "768"
                elif model_key == "orli":
                    default_h, default_w = "1920", "1440"
                elif model_key == "orient_heb":
                    default_h, default_w = "768", "768"
                else:
                    default_h, default_w = "384", "384"
                h = int(q.get("h", [default_h])[0])
                w = int(q.get("w", [default_w])[0])
                return self.respond(200, get_arch_spec(h, w, model_key=model_key), "application/json; charset=utf-8")
            if url.path == "/api/runs":
                custom_dir = q.get("runs_dir", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=self.runs_dir)
                return self.respond(
                    200,
                    {"runs_dir": str(rdir), "runs": list_runs(rdir), "metric_meta": ALL_METRIC_META},
                    "application/json; charset=utf-8",
                )
            if url.path == "/api/val_catalog":
                run_id_q = q.get("run_id", [None])[0]
                custom_dir = q.get("runs_dir", [None])[0]
                custom_run = q.get("run_path", [None])[0]
                run_probes = None
                if run_id_q:
                    try:
                        rdir = _resolve_runs_root(custom_dir, default_dir=self.runs_dir)
                        run_dir_p = _resolve_run_dir(run_id_q, runs_dir=rdir, custom_run_path=custom_run)
                        run_probes = _read_json_safe(run_dir_p / "snapshots" / "probes.json") or []
                    except Exception:
                        run_probes = None
                return self.respond(
                    200,
                    {"items": list_val_catalog(run_probes)},
                    "application/json; charset=utf-8",
                )
            if url.path == "/api/orli/sample":
                sample_id = q.get("sample_id", [""])[0]
                if not sample_id or len(sample_id) > 256:
                    raise ValueError("Choose a catalog sample")
                loaded = _load_eval_sample_from_payload({"sample_id": sample_id})
                image = Image.fromarray(loaded["rgb_u8"], mode="RGB")
                return self.respond(
                    200,
                    {"image": _data_url(_cap_preview_img(image)), "label": loaded["label"]},
                    "application/json; charset=utf-8",
                )
            if url.path == "/api/orient_runs":
                custom_dir = q.get("runs_dir", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=ORIENT_RUNS_DIR)
                return self.respond(
                    200,
                    {"runs_dir": str(rdir), "runs": list_orient_runs(rdir)},
                    "application/json; charset=utf-8",
                )
            if url.path.startswith("/api/orient_runs/"):
                rest = url.path[len("/api/orient_runs/") :].strip("/")
                parts = rest.split("/")
                custom_dir = q.get("runs_dir", [None])[0]
                custom_run = q.get("run_path", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=ORIENT_RUNS_DIR)
                run_id = unquote(parts[0])
                if len(parts) == 1:
                    detail = get_orient_run_detail(run_id, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, detail, "application/json; charset=utf-8")
                if len(parts) == 3 and parts[1] == "snapshot":
                    step = int(parts[2])
                    snap = get_orient_run_snapshot(run_id, step, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, snap, "application/json; charset=utf-8")
                if len(parts) >= 3 and parts[1] == "files":
                    rel = "/".join(parts[2:])
                    fpath = resolve_orient_snapshot_file(run_id, rel, runs_dir=rdir, custom_run_path=custom_run)
                    ext = fpath.suffix.lower()
                    ctype = (
                        "image/jpeg" if ext in (".jpg", ".jpeg")
                        else ("image/png" if ext == ".png" else "application/json; charset=utf-8")
                    )
                    return self.respond(200, fpath.read_bytes(), ctype)
                return self.respond(404, {"error": "Unknown Orient Heb run route"}, "application/json; charset=utf-8")
            if url.path == "/api/orli_runs":
                custom_dir = q.get("runs_dir", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=ORLI_RUNS_DIR)
                return self.respond(
                    200,
                    {"runs_dir": str(rdir), "runs": list_orli_runs(rdir)},
                    "application/json; charset=utf-8",
                )
            if url.path.startswith("/api/orli_runs/"):
                rest = url.path[len("/api/orli_runs/") :].strip("/")
                parts = rest.split("/")
                custom_dir = q.get("runs_dir", [None])[0]
                custom_run = q.get("run_path", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=ORLI_RUNS_DIR)
                run_id = unquote(parts[0])
                if len(parts) == 1:
                    detail = get_orli_run_detail(run_id, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, detail, "application/json; charset=utf-8")
                if len(parts) == 3 and parts[1] == "snapshot":
                    step = int(parts[2])
                    snap = get_orli_run_snapshot(run_id, step, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, snap, "application/json; charset=utf-8")
                if len(parts) >= 3 and parts[1] == "files":
                    rel = "/".join(parts[2:])
                    fpath = resolve_orli_snapshot_file(run_id, rel, runs_dir=rdir, custom_run_path=custom_run)
                    ext = fpath.suffix.lower()
                    ctype = (
                        "image/jpeg" if ext in (".jpg", ".jpeg")
                        else ("image/png" if ext == ".png" else "application/json; charset=utf-8")
                    )
                    return self.respond(200, fpath.read_bytes(), ctype)
                return self.respond(404, {"error": "Unknown ORLI run route"}, "application/json; charset=utf-8")
            if url.path == "/api/line_cutouts/sources":
                return self.respond(200, list_line_cutout_sources(), "application/json; charset=utf-8")
            if url.path == "/api/donated_align":
                from orli_ft.donated_align import DEFAULT_DONATED_DIR, default_donated_model_key, list_donated_samples

                model_key = q.get("model", [default_donated_model_key()])[0]
                custom_d = q.get("dir", [""])[0].strip()
                ddir = Path(custom_d).expanduser() if custom_d else DEFAULT_DONATED_DIR
                return self.respond(
                    200,
                    list_donated_samples(
                        donated_dir=ddir,
                        model_key=model_key,
                    ),
                    "application/json; charset=utf-8",
                )
            if url.path.startswith("/api/donated_align/"):
                from orli_ft.donated_align import DEFAULT_DONATED_DIR, build_donated_sample_payload, default_donated_model_key

                uid = unquote(url.path[len("/api/donated_align/") :].strip("/"))
                model_key = q.get("model", [default_donated_model_key()])[0]
                mode = q.get("mode", ["auto"])[0]
                poly_mode = q.get("poly_mode", ["auto"])[0]
                rot_raw = q.get("rot", ["auto"])[0]
                rot_deg = None if rot_raw in ("", "auto", "none") else int(rot_raw)
                custom_d = q.get("dir", [""])[0].strip()
                ddir = Path(custom_d).expanduser() if custom_d else DEFAULT_DONATED_DIR
                show_ghost = q.get("ghost", ["0"])[0] not in ("0", "false", "False")
                show_poly = q.get("polygons", ["1"])[0] not in ("0", "false", "False")
                payload = build_donated_sample_payload(
                    uid,
                    donated_dir=ddir,
                    model_key=model_key,
                    mode=mode,
                    poly_mode=poly_mode,
                    rot_deg=rot_deg,
                    show_ghost_text=show_ghost,
                    show_polygons=show_poly,
                )
                return self.respond(200, payload, "application/json; charset=utf-8")
            if url.path == "/api/orli_synth_preview":
                return self.respond(200, build_orli_synth_preview(q), "application/json; charset=utf-8")
            if url.path == "/api/orli_feedback":
                try:
                    rel_fb = str((ORLI_FEEDBACK_DIR / "feedback.jsonl").relative_to(HERE.parent))
                except ValueError:
                    rel_fb = str(ORLI_FEEDBACK_DIR / "feedback.jsonl")
                return self.respond(
                    200,
                    {
                        "path": rel_fb,
                        "items": list_orli_feedback(),
                    },
                    "application/json; charset=utf-8",
                )
            if url.path.startswith("/api/orli_feedback/"):
                parts = url.path[len("/api/orli_feedback/") :].strip("/").split("/")
                if len(parts) == 2:
                    fpath = resolve_orli_feedback_file(parts[0], parts[1])
                    ctype = "image/jpeg" if fpath.suffix.lower() == ".jpg" else "application/json; charset=utf-8"
                    return self.respond(200, fpath.read_bytes(), ctype)
                return self.respond(404, {"error": "Not found"}, "application/json; charset=utf-8")
            if url.path.startswith("/api/runs/"):
                rest = url.path[len("/api/runs/") :].strip("/")
                parts = rest.split("/")
                custom_dir = q.get("runs_dir", [None])[0]
                custom_run = q.get("run_path", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=self.runs_dir)
                run_id = unquote(parts[0])
                if len(parts) == 1:
                    detail = get_run_detail(run_id, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, detail, "application/json; charset=utf-8")
                if len(parts) == 3 and parts[1] == "snapshot":
                    step = int(parts[2])
                    snap = get_run_snapshot(run_id, step, runs_dir=rdir, custom_run_path=custom_run)
                    return self.respond(200, snap, "application/json; charset=utf-8")
                if len(parts) >= 3 and parts[1] == "files":
                    rel = "/".join(parts[2:])
                    fpath = resolve_snapshot_file(run_id, rel, runs_dir=rdir, custom_run_path=custom_run)
                    ctype = "image/png" if fpath.suffix.lower() == ".png" else "application/json; charset=utf-8"
                    return self.respond(200, fpath.read_bytes(), ctype)
                return self.respond(404, {"error": "Unknown run route"}, "application/json; charset=utf-8")
            if url.path == "/api/sample":
                cfg = config_from_mapping(q)
                return self.respond(200, build_sample_payload(cfg), "application/json; charset=utf-8")
            if url.path == "/api/stage1_sample":
                return self.respond(200, build_stage1_sample_payload(q), "application/json; charset=utf-8")
            if url.path == "/api/htr_artifact_preview":
                return self.respond(200, build_htr_artifact_preview(q), "application/json; charset=utf-8")
            if url.path == "/api/htr_feedback":
                return self.respond(200, {"items": list_htr_feedback()}, "application/json; charset=utf-8")
            if url.path.startswith("/api/htr_feedback/"):
                parts = url.path.removeprefix("/api/htr_feedback/").split("/")
                if len(parts) != 2 or not re.fullmatch(r"\d{8}_\d{6}_[a-f0-9]{32}", parts[0]):
                    raise ValueError("Invalid review ID")
                if parts[1] not in ("page.png", "line.png"):
                    raise ValueError("Invalid review image")
                return self.respond(200, HTR_FEEDBACK_DIR.joinpath(*parts).read_bytes(), "image/png")
            if url.path == "/api/real_crop":
                seed = int(q.get("seed", ["0"])[0])
                size = int(q.get("size", ["384"])[0])
                source = q.get("source", ["0_p1"])[0]
                if size not in (256, 384, 512):
                    raise ValueError("Unsupported size")
                out = sample_real_page_crop_with_meta(seed=seed, size=size, source=source)
                if out is None:
                    return self.respond(404, {"error": "No real sample images found"}, "application/json; charset=utf-8")
                crop, meta = out
                return self.respond(
                    200,
                    {"image": _data_url(crop), "seed": seed, "size": size, "meta": meta},
                    "application/json; charset=utf-8",
                )
            if url.path == "/api/feedback":
                return self.respond(200, {"items": list_feedback()}, "application/json; charset=utf-8")
            if url.path.startswith("/api/feedback/"):
                parts = url.path[len("/api/feedback/") :].strip("/").split("/")
                if len(parts) == 1:
                    rec = get_feedback_item(parts[0])
                    return self.respond(200, rec, "application/json; charset=utf-8")
                if len(parts) == 2:
                    sample_id, fname = parts
                    if not _SAFE_ID.match(sample_id) or fname not in _ALLOWED_FILES:
                        raise ValueError("Invalid file request")
                    fpath = SAMPLES_DIR / sample_id / fname
                    if not fpath.is_file():
                        return self.respond(404, {"error": "File not found"}, "application/json; charset=utf-8")
                    return self.respond(200, fpath.read_bytes(), "image/png")
            return self.respond(404, {"error": "Not found"}, "application/json; charset=utf-8")
        except FileNotFoundError as e:
            return self.respond(404, {"error": str(e)}, "application/json; charset=utf-8")
        except (ValueError, KeyError) as e:
            return self.respond(400, {"error": str(e)}, "application/json; charset=utf-8")
        except Exception as e:
            return self.respond(500, {"error": str(e)}, "application/json; charset=utf-8")

    def do_POST(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        try:
            if url.path == "/api/htr_text_source_preview":
                host = urlsplit("//" + self.headers.get("Host", "")).hostname
                if (
                    self.client_address[0] not in ("127.0.0.1", "::1")
                    or host not in ("127.0.0.1", "::1", "localhost")
                    or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin")
                ):
                    return self.respond(403, {"error": "Text source paths are available only in the local workbench."},
                                        "application/json; charset=utf-8")
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 64_000:
                    raise ValueError("Invalid text source request.")
                payload = json.loads(self.rfile.read(length))
                paths = payload.get("paths") if isinstance(payload, dict) else None
                if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
                    raise ValueError("Enter one local text source path per line.")
                corpus_paths = tuple(HERE.parent / Path(path.strip()).expanduser() for path in paths if path.strip())
                for path in corpus_paths:
                    if not path.is_file():
                        raise ValueError(f"Text source is not a file: {path}")
                preview = build_htr_artifact_preview(
                    {"seed": [payload.get("seed", 44)], "case": ["text_source"]}, corpus_paths=corpus_paths,
                )
                return self.respond(200, preview, "application/json; charset=utf-8")
            if url.path == "/api/htr_feedback":
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 10_000_000:
                    raise ValueError("Invalid review size")
                record = save_htr_feedback(json.loads(self.rfile.read(length)))
                return self.respond(201, record, "application/json; charset=utf-8")
            if url.path == "/api/feedback":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    raise ValueError("Invalid request body size")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                record = save_feedback(payload)
                return self.respond(201, record, "application/json; charset=utf-8")
            if url.path == "/api/orli_feedback":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 10_000_000:
                    raise ValueError("Invalid request body size")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                record = save_orli_feedback(payload)
                return self.respond(201, record, "application/json; charset=utf-8")
            if url.path == "/api/line_cutouts/run":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 28_000_000:
                    raise ValueError("Invalid request body size (max 28 MB)")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                result = run_line_cutouts_request(payload)
                return self.respond(200, result, "application/json; charset=utf-8")
            if url.path == "/api/pipeline/infer":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 22_000_000:
                    raise ValueError("Invalid request body size (max 22 MB)")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                custom_dir = q.get("runs_dir", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=self.runs_dir)
                result = run_pipeline_inference(payload, runs_dir=rdir)
                return self.respond(200, result, "application/json; charset=utf-8")
            if url.path.startswith("/api/runs/") and url.path.rstrip("/").endswith("/infer"):
                rest = url.path[len("/api/runs/") :].strip("/")
                parts = rest.split("/")
                if len(parts) != 2 or parts[1] != "infer":
                    return self.respond(404, {"error": "Unknown run infer route"}, "application/json; charset=utf-8")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 22_000_000:
                    raise ValueError("Invalid request body size (max 22 MB)")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                custom_dir = q.get("runs_dir", [None])[0]
                custom_run = q.get("run_path", [None])[0]
                rdir = _resolve_runs_root(custom_dir, default_dir=self.runs_dir)
                run_id = unquote(parts[0])
                result = run_on_demand_inference(run_id, payload, runs_dir=rdir, custom_run_path=custom_run)
                return self.respond(200, result, "application/json; charset=utf-8")
            return self.respond(404, {"error": "Not found"}, "application/json; charset=utf-8")
        except TrainingActiveError as e:
            return self.respond(409, {"error": str(e)}, "application/json; charset=utf-8")
        except FileNotFoundError as e:
            return self.respond(404, {"error": str(e)}, "application/json; charset=utf-8")
        except (ValueError, json.JSONDecodeError) as e:
            return self.respond(400, {"error": str(e)}, "application/json; charset=utf-8")
        except Exception as e:
            return self.respond(500, {"error": str(e)}, "application/json; charset=utf-8")

    def do_DELETE(self):
        url = urlsplit(self.path)
        try:
            if url.path.startswith("/api/feedback/"):
                sample_id = url.path[len("/api/feedback/") :].strip("/")
                ok = delete_feedback_item(sample_id)
                if not ok:
                    return self.respond(404, {"error": "Sample not found"}, "application/json; charset=utf-8")
                return self.respond(200, {"deleted": sample_id}, "application/json; charset=utf-8")
            if url.path.startswith("/api/orli_feedback/"):
                sample_id = url.path[len("/api/orli_feedback/") :].strip("/")
                ok = delete_orli_feedback(sample_id)
                if not ok:
                    return self.respond(404, {"error": "Feedback not found"}, "application/json; charset=utf-8")
                return self.respond(200, {"deleted": sample_id}, "application/json; charset=utf-8")
            return self.respond(404, {"error": "Not found"}, "application/json; charset=utf-8")
        except ValueError as e:
            return self.respond(400, {"error": str(e)}, "application/json; charset=utf-8")
        except Exception as e:
            return self.respond(500, {"error": str(e)}, "application/json; charset=utf-8")

    def log_message(self, format, *args):
        return


class _ViewerServer(ThreadingHTTPServer):
    request_queue_size = 64


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--runs-dir", default=str(RUNS_DIR), help="Directory containing training run folders (or a single run folder)")
    a = p.parse_args()
    Handler.runs_dir = Path(a.runs_dir).expanduser().resolve()
    srv = _ViewerServer((a.host, a.port), Handler)
    print(f"InkSep Lab (Synth · Training Monitor · Model Architecture): http://{a.host}:{a.port}")
    print(f"Monitoring runs folder: {Handler.runs_dir}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
