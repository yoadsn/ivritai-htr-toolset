"""Standalone training script for InkSep-UNet with per-run disk logging and visual snapshots.

Designed to run independently of the web viewer (e.g., in its own terminal or background
process) while writing atomic status, metrics, checkpoints, and visual learning snapshots
to `ink_sep/runs/<run_id>/`.

Example:
    uv run python -m ink_sep.train --run-name canary_01 --steps 1500 --batch-size 8
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import DataLoader, IterableDataset

from ink_sep.losses import compute_batch_metrics, compute_inksep_losses
from ink_sep.model import (
    InkSepUNet,
    describe_architecture,
    predict_padded,
    predict_tiled,
    warm_start_model_state,
)
from ink_sep.page_detector import (
    InkRegionDetector,
    apply_paper_fill,
    composite_rois_to_canvas,
    extract_ink_rois,
    predict_page,
)
from document_synth.synth import (
    IN_THE_WILD_DIR,
    REAL_PAGE,
    SynthConfig,
    _exotic_font_catalog,
    _texture_paths,
    generate_full_page,
    generate_patch,
    list_in_the_wild_samples,
    slice_page_tiles,
)

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"

# Fixed synthetic validation specs covering every domain and hard-negative mode
VAL_SPECS: list[dict[str, Any]] = [
    {"seed": 90001, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hanging", "bleed": "light", "curl": "mild", "clutter": "floral_desk", "annotations": "on", "degrade": "mild"},
    {"seed": 90002, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hard", "bleed": "strong", "curl": "strong", "clutter": "off", "annotations": "on", "degrade": "heavy"},
    {"seed": 90003, "domain": "hebrew_hand", "pen": "gel", "stroke_scale": "medium", "ruling": "ruled", "bleed": "light", "curl": "mild", "clutter": "finger_shadow", "annotations": "auto", "degrade": "mild"},
    {"seed": 90004, "domain": "hebrew_all", "pen": "graphite", "stroke_scale": "fine", "ruling": "ruled_hanging", "bleed": "strong", "curl": "mild", "clutter": "stains_creases", "annotations": "on", "degrade": "mild"},
    {"seed": 90005, "domain": "hebrew_all", "pen": "fountain", "stroke_scale": "thick", "ruling": "grid", "bleed": "off", "curl": "off", "clutter": "floral_desk", "annotations": "off", "degrade": "mild"},
    {"seed": 90006, "domain": "multiscript", "pen": "fountain", "stroke_scale": "medium", "ruling": "grid", "bleed": "light", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "mild"},
    {"seed": 90007, "domain": "multiscript", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hard", "bleed": "strong", "curl": "mild", "clutter": "floral_desk", "annotations": "on", "degrade": "heavy"},
    {"seed": 90008, "domain": "casia_online", "pen": "gel", "stroke_scale": "fine", "ruling": "ruled", "bleed": "light", "curl": "mild", "clutter": "finger_shadow", "annotations": "off", "degrade": "mild"},
    {"seed": 90009, "domain": "casia_online", "pen": "ballpoint", "stroke_scale": "medium", "ruling": "dots", "bleed": "strong", "curl": "strong", "clutter": "stains_creases", "annotations": "off", "degrade": "mild"},
    {"seed": 90010, "domain": "asemic", "pen": "ballpoint", "stroke_scale": "medium", "ruling": "ruled_hard", "bleed": "light", "curl": "mild", "clutter": "all_clutter", "annotations": "on", "degrade": "mild"},
    {"seed": 90011, "domain": "asemic", "pen": "graphite", "stroke_scale": "fine", "ruling": "blank", "bleed": "strong", "curl": "off", "clutter": "stains_creases", "annotations": "off", "degrade": "heavy"},
    {"seed": 90012, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "ruled_hard", "bleed": "strong", "curl": "strong", "clutter": "all_clutter", "annotations": "off", "degrade": "heavy"},
    {"seed": 90013, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "grid", "bleed": "strong", "curl": "mild", "clutter": "floral_desk", "annotations": "off", "degrade": "mild"},
    {"seed": 90014, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "ruled", "bleed": "light", "curl": "mild", "clutter": "finger_shadow", "annotations": "off", "degrade": "mild"},
    {"seed": 90015, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled", "bleed": "light", "curl": "strong", "clutter": "all_clutter", "annotations": "on", "degrade": "heavy"},
    {"seed": 90016, "domain": "mixed", "pen": "auto", "stroke_scale": "auto", "ruling": "auto", "bleed": "auto", "curl": "auto", "clutter": "auto", "annotations": "auto", "degrade": "auto"},
    {"seed": 90017, "domain": "hebrew_hand", "pen": "faint_pencil", "stroke_scale": "fine", "ruling": "dense_grid", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "on", "degrade": "mild"},
    {"seed": 90018, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "printed_table", "bleed": "light", "curl": "mild", "clutter": "printed_furniture", "annotations": "on", "degrade": "mild"},
    {"seed": 90019, "domain": "hebrew_hand", "pen": "faint_pencil", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "off", "clutter": "printed_furniture", "annotations": "off", "degrade": "mild"},
    {"seed": 90020, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "index_card", "bleed": "off", "curl": "mild", "clutter": "binder_stacked", "annotations": "on", "degrade": "mild"},
    {"seed": 90021, "domain": "digital_notes", "pen": "stylus", "stroke_scale": "medium", "ruling": "blank", "bleed": "off", "curl": "off", "clutter": "ui_chrome", "annotations": "on", "degrade": "clean_digital"},
    {"seed": 90022, "domain": "hebrew_hand", "pen": "graphite", "stroke_scale": "medium", "ruling": "shaded_bands", "bleed": "off", "curl": "mild", "clutter": "printed_furniture", "annotations": "off", "degrade": "mild"},
    {"seed": 90023, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "dense_grid", "bleed": "light", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "heavy"},
    {"seed": 90024, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "printed_table", "bleed": "off", "curl": "mild", "clutter": "printed_furniture", "annotations": "off", "degrade": "mild"},
    {"seed": 90025, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "micro", "ruling": "blank", "bleed": "light", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "mild"},
    {"seed": 90026, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "micro", "ruling": "printed_table", "bleed": "off", "curl": "off", "clutter": "binder_stacked", "annotations": "off", "degrade": "mild"},
    {"seed": 90027, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "composition": "page_on_surround"},
    {"seed": 90028, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "composition": "sparse_partial"},
    {"seed": 90029, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "micro", "ruling": "ruled", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "composition": "two_page_spread"},
    {"seed": 90030, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "blank", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "composition": "page_on_surround"},
]

# Fixed 3D page-in-a-box validation suite (evaluated separately as val_3d_ink_f1 & val_3d_dist_fpr
# so legacy VAL_SPECS remain 100% comparable across v3-v8 while tracking 3D geometry generalization).
VAL_3D_SPECS: list[dict[str, Any]] = [
    {"seed": 98101, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled", "bleed": "light", "curl": "off", "clutter": "woven_fabric", "annotations": "on", "degrade": "mild", "page_3d": "arch", "bg_depth": "table", "label": "3D Arch + Table (Hebrew ruled)"},
    {"seed": 98102, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hanging", "bleed": "light", "curl": "off", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "page_3d": "unfolded_fold", "bg_depth": "table_and_floor", "label": "3D Unfolded Crease + Table & Far Floor"},
    {"seed": 98103, "domain": "math_notes", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "dense_grid", "bleed": "off", "curl": "off", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "page_3d": "unfolded_fold", "bg_depth": "table_and_floor", "label": "3D Unfolded Math Grid + Table & Floor"},
    {"seed": 98104, "domain": "hebrew_hand", "pen": "gel", "stroke_scale": "fine", "ruling": "ruled", "bleed": "off", "curl": "off", "clutter": "stationery_cover", "annotations": "off", "degrade": "mild", "page_3d": "rolled_corner", "bg_depth": "table", "label": "3D Rolled Corner (>90°) + Stationery Cover"},
    {"seed": 98105, "domain": "hebrew_hand", "pen": "faint_pencil", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "off", "clutter": "woven_fabric", "annotations": "off", "degrade": "heavy", "page_3d": "crumpled_wave", "bg_depth": "far_floor", "label": "3D Crumpled Faint Pencil + Far Floor"},
    {"seed": 98106, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "ruled_hard", "bleed": "light", "curl": "off", "clutter": "stationery_cover", "annotations": "off", "degrade": "heavy", "page_3d": "combo", "bg_depth": "table_and_floor", "label": "3D Pure Negative (Fold + Cover + Table/Floor)"},
]

# Fixed 10-sample strictly ON-PAGE local validation suite (for Stage 2 v9 selection & tracking)
VAL_LOCAL_SPECS: list[dict[str, Any]] = [
    {"seed": 99101, "domain": "hebrew_hand", "pen": "ballpoint", "ruling": "ruled_hanging", "bleed": "light", "curl": "mild", "clutter": "off", "annotations": "on", "degrade": "mild", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99102, "domain": "hebrew_hand", "pen": "faint_pencil", "ruling": "ruled_hard", "bleed": "off", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "mild", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99103, "domain": "multiscript", "pen": "ballpoint", "stroke_scale": "micro", "ruling": "printed_table", "bleed": "off", "curl": "off", "clutter": "printed_furniture", "annotations": "off", "degrade": "crisp_scan", "hard_shadows": False, "page_3d": "off"},
    {"seed": 99104, "domain": "math_notes", "pen": "gel", "ruling": "dense_grid", "bleed": "light", "curl": "mild", "clutter": "off", "annotations": "on", "degrade": "mild", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99105, "domain": "hebrew_all", "pen": "fountain", "ruling": "ruled", "bleed": "strong", "curl": "strong", "clutter": "binder_stacked", "annotations": "on", "degrade": "heavy", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99106, "domain": "exotic_scripts", "pen": "ballpoint", "ruling": "shaded_bands", "bleed": "off", "curl": "off", "clutter": "printed_furniture", "annotations": "off", "degrade": "crisp_scan", "hard_shadows": False, "page_3d": "off"},
    {"seed": 99107, "domain": "casia_online", "pen": "graphite", "ruling": "grid", "bleed": "light", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "mild", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99108, "domain": "digital_notes", "pen": "stylus", "ruling": "grid", "bleed": "off", "curl": "off", "clutter": "off", "annotations": "on", "degrade": "clean_digital", "hard_shadows": False, "page_3d": "off"},
    {"seed": 99109, "domain": "pure_negative", "pen": "ballpoint", "ruling": "dense_grid", "bleed": "strong", "curl": "mild", "clutter": "printed_furniture", "annotations": "off", "degrade": "mild", "hard_shadows": True, "page_3d": "off"},
    {"seed": 99110, "domain": "pure_negative", "pen": "ballpoint", "ruling": "printed_table", "bleed": "light", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "heavy", "hard_shadows": True, "page_3d": "off"},
]

# Fixed visual learning probe definitions (tracked across every snapshot step)
SYNTH_PROBES: list[dict[str, Any]] = [
    {
        "id": "synth_0p1_twin",
        "label": "Synth: 0_p1.jpg Twin",
        "subtitle": "Hebrew cursive + hanging rules + floral cover + desk",
        "config": {"seed": 77101, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hanging", "bleed": "light", "curl": "mild", "clutter": "floral_desk", "annotations": "on", "degrade": "mild"},
    },
    {
        "id": "synth_hard_rules",
        "label": "Synth: Same-Color Hard Rules",
        "subtitle": "Same-ink-color rulings + strong bleed + strong curl + heavy camera",
        "config": {"seed": 77102, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hard", "bleed": "strong", "curl": "strong", "clutter": "off", "annotations": "on", "degrade": "heavy"},
    },
    {
        "id": "synth_v2_yellow_grid",
        "label": "Synth v2: Dense Grid + Fabric + Faint",
        "subtitle": "Tight 10-18px grid + woven cloth border + faint pencil (wild_05/19)",
        "config": {"seed": 77105, "domain": "hebrew_hand", "pen": "faint_pencil", "stroke_scale": "fine", "ruling": "dense_grid", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "on", "degrade": "mild"},
    },
    {
        "id": "synth_v2_table_furniture",
        "label": "Synth: Printed Table + Stamps + QR",
        "subtitle": "Option A: handwriting + printed headings/stamp words kept (α=1); table grid, stamp frame, QR & highlighter removed",
        "config": {"seed": 77106, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "printed_table", "bleed": "light", "curl": "mild", "clutter": "printed_furniture", "annotations": "on", "degrade": "mild"},
    },
    {
        "id": "synth_v2_digital_chrome",
        "label": "Synth: Digital Notes + UI Chrome",
        "subtitle": "Tablet stylus + math diagram + frosted iOS status/toolbar (wild_27)",
        "config": {"seed": 77107, "domain": "digital_notes", "pen": "stylus", "stroke_scale": "medium", "ruling": "blank", "bleed": "off", "curl": "off", "clutter": "ui_chrome", "annotations": "on", "degrade": "clean_digital"},
    },
    {
        "id": "synth_v3_micro_ledger",
        "label": "Synth v3: Micro Ledger + Big Title + Coil",
        "subtitle": "Option A: micro 9-15px handwriting + printed table title/headers (α=1); table lines + twin-wire coil removed (wild_15/23/26/30)",
        "config": {"seed": 77108, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "micro", "ruling": "printed_table", "bleed": "off", "curl": "mild", "clutter": "binder_stacked", "annotations": "off", "degrade": "mild"},
    },
    {
        "id": "synth_v4_carpet_edge",
        "label": "Synth v4: Carpet Boundary Tile (wild_19 top)",
        "subtitle": "Full-page sliced boundary tile: 50-85% tufted carpet/fabric + torn paper edge",
        "config": {"seed": 77109, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "mild", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "composition": "page_on_surround"},
    },
    {
        "id": "synth_v4_sparse_bottom",
        "label": "Synth v4: Sparse Bottom Tile (wild_19/07)",
        "subtitle": "Full-page sliced sparse tile: 75-92% blank aged paper + 1-2 thin lines near edge",
        "config": {"seed": 77110, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "blank", "bleed": "off", "curl": "mild", "clutter": "printed_furniture", "annotations": "off", "degrade": "mild", "composition": "sparse_partial"},
    },
    {
        "id": "synth_pure_neg",
        "label": "Synth: Pure Negative (α = 0)",
        "subtitle": "Zero text: blank table grid + stamp frame + QR + fabric + finger",
        "config": {"seed": 77103, "domain": "pure_negative", "pen": "auto", "stroke_scale": "auto", "ruling": "printed_table", "bleed": "strong", "curl": "strong", "clutter": "all_clutter", "annotations": "off", "degrade": "heavy"},
    },
    {
        "id": "synth_multiscript",
        "label": "Synth: Multi-Script + Grid",
        "subtitle": "Non-Hebrew scripts + fountain pen + grid + stains/creases",
        "config": {"seed": 77104, "domain": "multiscript", "pen": "fountain", "stroke_scale": "medium", "ruling": "grid", "bleed": "light", "curl": "mild", "clutter": "stains_creases", "annotations": "off", "degrade": "mild"},
    },
    {
        "id": "synth_3d_unfolded",
        "label": "Synth 3D: Unfolded Crease + Table/Floor",
        "subtitle": "3D dihedral fold lighting jump + kinked handwriting overhanging table edge onto defocused floor",
        "config": {"seed": 77201, "domain": "hebrew_hand", "pen": "ballpoint", "stroke_scale": "fine", "ruling": "ruled_hanging", "bleed": "light", "curl": "off", "clutter": "woven_fabric", "annotations": "off", "degrade": "mild", "page_3d": "unfolded_fold", "bg_depth": "table_and_floor"},
    },
    {
        "id": "synth_3d_rolled_cover",
        "label": "Synth 3D: Rolled Corner + Cover",
        "subtitle": "3D curled corner (>90° back-face + self-shadow) over patterned stationery cover",
        "config": {"seed": 77202, "domain": "hebrew_hand", "pen": "gel", "stroke_scale": "fine", "ruling": "ruled", "bleed": "off", "curl": "off", "clutter": "stationery_cover", "annotations": "off", "degrade": "mild", "page_3d": "rolled_corner", "bg_depth": "table"},
    },
]

# Priority diagnostic wild IDs spanning every failure regime observed across wild_01..wild_30
_DIAGNOSTIC_WILD_PRIORITY = (
    "wild_05",  # yellow pad dense green grid (rot_iou=0.30 in canary_01)
    "wild_19",  # coarse woven beige fabric tablecloth (~40% FP in canary_01)
    "wild_26",  # clinical printed table + large title + faint bottom notes
    "wild_15",  # zoomed-out tiny dense historic letter (scale-shortcut probe!)
    "wild_23",  # wide archival ledger table + tiny cell handwriting (scale-shortcut probe!)
    "wild_20",  # dim tan biology notes + thin pen + colored cell diagram
    "wild_22",  # low-contrast pink/magenta ballpoint
    "wild_07",  # ultra-faint pencil on high-key white + purple rubber stamp
    "wild_21",  # punched/torn loose-leaf binder holes
    "wild_12",  # QR code + printed brochure logos + stacked edge
    "wild_27",  # iPhone GoodNotes screenshot + frosted UI chrome + pastel parabola
    "wild_30",  # pitch-black rulings + twin-wire spiral coil + corner recycling icons
    "wild_08",  # blue graph paper + cyan highlighter + 3D math diagrams
    "wild_10",  # upside-down shaded bands + niqqud + printed side strip
)


def _select_stratified_wild_samples(samples: list[dict[str, Any]], max_probes: int) -> list[dict[str, Any]]:
    """Select up to max_probes maximally diverse in-the-wild samples across regimes/formats/eras."""
    if max_probes <= 0 or not samples:
        return []
    if len(samples) <= max_probes:
        return list(samples)

    by_id = {str(s["id"]): s for s in samples}
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    # 1. Pick known high-signal diagnostic regimes first (if present in this directory)
    for pid in _DIAGNOSTIC_WILD_PRIORITY:
        if pid in by_id and len(chosen) < max_probes:
            chosen.append(by_id[pid])
            chosen_ids.add(pid)

    # 2. Fill any remaining slots via round-robin stratification across (doc_ext, decade_written)
    if len(chosen) < max_probes:
        strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for s in samples:
            if str(s["id"]) in chosen_ids:
                continue
            key = (str(s.get("doc_ext") or ""), str(s.get("decade_written") or ""))
            strata.setdefault(key, []).append(s)
        keys = sorted(strata.keys())
        pos = {k: 0 for k in keys}
        while len(chosen) < max_probes:
            progressed = False
            for k in keys:
                if pos[k] < len(strata[k]) and len(chosen) < max_probes:
                    chosen.append(strata[k][pos[k]])
                    pos[k] += 1
                    progressed = True
            if not progressed:
                break
    return chosen


def _load_wild_eval_tensors(wild_dir: Path | None, max_eval: int = 30, max_side: int = 640) -> list[dict[str, Any]]:
    """Load up to max_eval in-the-wild images (max_side=640) for tiled full-page rotation-IoU eval."""
    if max_eval <= 0:
        return []
    items = _select_stratified_wild_samples(list_in_the_wild_samples(wild_dir), max_eval)
    out: list[dict[str, Any]] = []
    for item in items:
        wimg = Image.open(Path(item["path"])).convert("RGB")
        ww, wh = wimg.size
        sc = min(1.0, float(max_side) / max(ww, wh))
        if sc < 0.99:
            wimg = wimg.resize((max(16, int(round(ww * sc))), max(16, int(round(wh * sc)))), Image.Resampling.LANCZOS)
        arr = np.asarray(wimg, dtype=np.float32) / 255.0
        out.append({"id": str(item["id"]), "rgb_t": torch.from_numpy(arr).permute(2, 0, 1)[None, ...]})
    return out


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compute_radius_weight(alpha_gt: np.ndarray) -> np.ndarray:
    """Compute stroke-width weight map w = 1 + 3 / max(1, r) on ink foreground."""
    ink = alpha_gt > 0.25
    w = np.ones_like(alpha_gt, dtype=np.float32)
    if np.any(ink):
        dist = distance_transform_edt(ink).astype(np.float32)
        # Approximate local stroke radius by local distance + slight dilation floor
        r = np.maximum(1.0, dist)
        w = np.where(ink, 1.0 + 3.0 / r, 1.0).astype(np.float32)
    return w


def _sample_to_tensors(res: dict[str, Any]) -> dict[str, torch.Tensor]:
    rgb_np = np.asarray(res["raster"], dtype=np.float32) / 255.0  # (H, W, 3)
    rgb = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()
    alpha = torch.from_numpy(res["alpha_gt"].astype(np.float32))[None, ...]
    skel = torch.from_numpy(res["skel_gt"].astype(np.float32))[None, ...]
    dist = torch.from_numpy(res["distractor_gt"].astype(np.float32))[None, ...]
    r_weight = torch.from_numpy(_compute_radius_weight(res["alpha_gt"]))[None, ...]
    return {
        "rgb": rgb,
        "alpha": alpha,
        "skel": skel,
        "distractor": dist,
        "radius_weight": r_weight,
    }


def _simulate_paper_fill_edge(
    rng: np.random.Generator,
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Simulate Stage 1's smooth paper-fill handoff along one random tile border/corner.

    Teaches Stage 2 (v9) to stay razor-sharp right up to Stage 1's feathered paper-fill
    seams while outputting zero false ink inside the smooth paper-filled strip.
    """
    rgb_u8 = np.asarray(sample["raster"], dtype=np.uint8)
    alpha = np.asarray(sample["alpha_gt"], dtype=np.float32).copy()
    skel = np.asarray(sample["skel_gt"], dtype=np.float32).copy()
    dist = np.asarray(sample["distractor_gt"], dtype=np.float32).copy()
    H, W = alpha.shape
    keep = np.ones((H, W), dtype=np.float32)

    kind = int(rng.integers(0, 3))
    if kind == 0:
        # Narrow straight edge strip (10-46px wide) on one side
        side = int(rng.integers(0, 4))
        band = int(rng.integers(10, 48))
        if side == 0:
            keep[:band, :] = 0.0
        elif side == 1:
            keep[H - band :, :] = 0.0
        elif side == 2:
            keep[:, :band] = 0.0
        else:
            keep[:, W - band :] = 0.0
    elif kind == 1:
        # Curved corner cutout (simulating a paper-filled thumb cutout right next to ink!)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx = float(rng.uniform(0.0, W * 0.35)) if rng.random() < 0.5 else float(rng.uniform(W * 0.65, W))
        cy = float(rng.uniform(H * 0.85, H * 1.02)) if rng.random() < 0.5 else float(rng.uniform(-H * 0.02, H * 0.15))
        rx, ry = float(rng.uniform(36, 72)), float(rng.uniform(22, 48))
        keep[np.hypot((xx - cx) / rx, (yy - cy) / ry) < 1.0] = 0.0
    else:
        # Slight diagonal/tilted page edge strip
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        slope = float(rng.uniform(-0.18, 0.18))
        band = float(rng.uniform(14, 44))
        if rng.random() < 0.5:
            keep[yy > (H - band + slope * (xx - W * 0.5))] = 0.0
        else:
            keep[xx > (W - band + slope * (yy - H * 0.5))] = 0.0

    filled = apply_paper_fill(rgb_u8, keep, dilate_px=0, smooth_sigma=4.0)
    kbin = keep > 0.5
    alpha *= kbin
    skel *= kbin
    dist *= kbin
    out = dict(sample)
    out["raster"] = Image.fromarray(filled, mode="RGB")
    out["alpha_gt"] = alpha
    out["skel_gt"] = skel
    out["distractor_gt"] = dist
    return out


class OnlineSynthDataset(IterableDataset):
    """Infinite stream of worker-sharded synthetic tiles.

    Supports both legacy full-scene mode (``local_only=False``) and Stage 2 pure-local
    mode (``local_only=True``, strictly on-page without surrounds/thumbs/covers/UI).
    """

    def __init__(
        self,
        size: int = 384,
        base_seed: int = 10000,
        full_page_prob: float = 0.80,
        tiles_per_page: int = 6,
        shuffle_buffer: int = 24,
        rotation_prob: float = 0.0,
        texture_split: str = "train",
        exotic_split: str = "train",
        page_3d: str = "auto",
        local_only: bool = False,
    ):
        super().__init__()
        self.size = int(size)
        self.base_seed = int(base_seed)
        self.full_page_prob = float(full_page_prob)
        self.tiles_per_page = max(1, int(tiles_per_page))
        self.shuffle_buffer = max(self.tiles_per_page, int(shuffle_buffer))
        if not 0.0 <= rotation_prob <= 1.0:
            raise ValueError("rotation_prob must be between 0 and 1")
        self.rotation_prob = float(rotation_prob)
        if texture_split not in ("train", "off"):
            raise ValueError("training texture_split must be train or off")
        if texture_split == "train" and not local_only and not _texture_paths("train"):
            raise FileNotFoundError("Training textures are missing; copy document_synth/textures or use --texture-split off")
        self.texture_split = texture_split
        if exotic_split not in ("train", "off"):
            raise ValueError("training exotic_split must be train or off")
        if exotic_split == "train" and not _exotic_font_catalog("train"):
            raise FileNotFoundError("Exotic training fonts are missing; copy document_synth/fonts/exotic or use --exotic-split off")
        self.exotic_split = exotic_split
        if page_3d not in ("auto", "off"):
            raise ValueError("training page_3d must be auto or off")
        self.page_3d = page_3d
        self.local_only = bool(local_only)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1
        idx = worker_id
        shuf_rng = np.random.default_rng(self.base_seed + worker_id * 100003 + 7)
        buf: list[dict[str, torch.Tensor]] = []

        def _rotate(item: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            if self.rotation_prob and shuf_rng.random() < self.rotation_prob:
                k = int(shuf_rng.integers(1, 4))
                return {key: torch.rot90(value, k, (-2, -1)) for key, value in item.items()}
            return item

        def _local_clutter() -> str:
            return str(shuf_rng.choice(["off", "printed_furniture", "stains_creases", "binder_stacked"], p=[0.42, 0.28, 0.20, 0.10]))

        def _paper_fill_3d_if_needed(sample: dict[str, Any]) -> dict[str, Any]:
            pm = sample.get("page_mask")
            if pm is None or float(pm.min()) >= 0.99:
                return sample
            rgb_u8 = np.asarray(sample["raster"], dtype=np.uint8)
            filled = apply_paper_fill(rgb_u8, pm, dilate_px=0, smooth_sigma=4.0)
            keep = (pm > 0.5).astype(np.float32)
            out = dict(sample)
            out["raster"] = Image.fromarray(filled, mode="RGB")
            out["alpha_gt"] = sample["alpha_gt"] * keep
            out["skel_gt"] = sample["skel_gt"] * keep
            out["distractor_gt"] = sample["distractor_gt"] * keep
            return out

        def _refill_one() -> None:
            nonlocal idx
            seed = self.base_seed + idx
            idx += num_workers
            if self.local_only:
                if self.full_page_prob > 0.0 and shuf_rng.random() < self.full_page_prob:
                    comp = str(shuf_rng.choice(["full_dense", "sparse_partial", "two_page_spread"], p=[0.50, 0.30, 0.20]))
                    cfg = SynthConfig(
                        seed=seed,
                        size=self.size,
                        domain="mixed",
                        clutter=_local_clutter(),
                        composition=comp,
                        texture_split="off",
                        exotic_split=self.exotic_split,
                        hard_shadows=True,
                        page_3d="off",
                        allow_surround=False,
                    )
                    page = generate_full_page(cfg)
                    hn_role = "hard_negative" if shuf_rng.random() < 0.50 else "text_anchor"
                    tiles = slice_page_tiles(
                        page,
                        tile_size=self.size,
                        n_tiles=self.tiles_per_page,
                        seed=seed ^ 0x51A7,
                        allow_rot90=self.rotation_prob == 0.0,
                        roles=["random", "text_anchor", "sparse_edge", hn_role, "random_rot", "random"][: self.tiles_per_page],
                    )
                    for t in tiles:
                        if shuf_rng.random() < 0.14:
                            t = _simulate_paper_fill_edge(shuf_rng, t)
                        buf.append(_sample_to_tensors(t))
                else:
                    # Pure on-page patch (with optional 3D fold/wave shading + paper-filled corners!)
                    p3d_mode = (
                        str(shuf_rng.choice(["arch", "unfolded_fold", "crumpled_wave"]))
                        if (self.page_3d == "auto" and shuf_rng.random() < 0.24)
                        else "off"
                    )
                    cfg = SynthConfig(
                        seed=seed,
                        size=self.size,
                        domain="mixed",
                        clutter=_local_clutter(),
                        composition="patch",
                        texture_split="off",
                        exotic_split=self.exotic_split,
                        hard_shadows=True,
                        page_3d=p3d_mode,
                        allow_surround=False,
                    )
                    samp = _paper_fill_3d_if_needed(generate_patch(cfg))
                    if p3d_mode == "off" and shuf_rng.random() < 0.14:
                        samp = _simulate_paper_fill_edge(shuf_rng, samp)
                    buf.append(_sample_to_tensors(samp))
                return

            if self.full_page_prob > 0.0 and shuf_rng.random() < self.full_page_prob:
                cfg = SynthConfig(
                    seed=seed,
                    size=self.size,
                    domain="mixed",
                    composition="auto",
                    texture_split=self.texture_split,
                    exotic_split=self.exotic_split,
                    page_3d=self.page_3d,
                )
                page = generate_full_page(cfg)
                tiles = slice_page_tiles(
                    page,
                    tile_size=self.size,
                    n_tiles=self.tiles_per_page,
                    seed=seed ^ 0x51A7,
                    allow_rot90=self.rotation_prob == 0.0,
                )
                for t in tiles:
                    buf.append(_sample_to_tensors(t))
            else:
                cfg = SynthConfig(
                    seed=seed,
                    size=self.size,
                    domain="mixed",
                    composition="patch",
                    texture_split=self.texture_split,
                    exotic_split=self.exotic_split,
                    page_3d=self.page_3d,
                )
                buf.append(_sample_to_tensors(generate_patch(cfg)))

        # Fast-path when full_page_prob == 0 (pure legacy patch mode)
        if self.full_page_prob <= 0.0 and not self.local_only:
            while True:
                seed = self.base_seed + idx
                idx += num_workers
                cfg = SynthConfig(
                    seed=seed,
                    size=self.size,
                    domain="mixed",
                    composition="patch",
                    texture_split=self.texture_split,
                    exotic_split=self.exotic_split,
                    page_3d=self.page_3d,
                )
                yield _rotate(_sample_to_tensors(generate_patch(cfg)))

        while True:
            while len(buf) < self.shuffle_buffer:
                _refill_one()
            pick = int(shuf_rng.integers(0, len(buf)))
            item = buf[pick]
            buf[pick] = buf[-1]
            buf.pop()
            yield _rotate(item)


def _render_ink_gray(alpha: np.ndarray) -> Image.Image:
    gray = np.clip((1.0 - alpha) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(gray, mode="L")


def _render_pred_overlay(rgb_u8: np.ndarray, alpha: np.ndarray, skel: np.ndarray) -> Image.Image:
    base = rgb_u8.astype(np.float32)
    # Soft emerald green tint for predicted alpha, crimson highlight for centerline ridge
    a = np.clip(alpha, 0.0, 1.0)[..., None] * 0.72
    s = np.clip(skel, 0.0, 1.0)[..., None] * 0.85
    emerald = np.array([16.0, 185.0, 129.0], dtype=np.float32)
    crimson = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    out = base * (1.0 - a) + emerald * a
    out = out * (1.0 - s) + crimson * s
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _render_error_map(rgb_u8: np.ndarray, alpha_pred: np.ndarray, skel_pred: np.ndarray, alpha_gt: np.ndarray) -> Image.Image:
    """TP=emerald green, FP=bright red (hallucinated ink / leaked rules), FN=bright blue (missed ink)."""
    # Dimmed grayscale backdrop so colors pop immediately
    gray = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]) * 0.45 + 135.0
    out = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    pred_bin = (alpha_pred > 0.30) | (skel_pred > 0.45)
    gt_bin = alpha_gt > 0.25

    tp = pred_bin & gt_bin
    fp = pred_bin & ~gt_bin
    fn = ~pred_bin & gt_bin

    out[tp] = [16.0, 175.0, 115.0]   # Green: correct ink
    out[fp] = [235.0, 48.0, 58.0]    # Red: false positive (leaked ruling/floral/bleed)
    out[fn] = [37.0, 99.0, 235.0]    # Blue: missed ink (stroke gap)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _render_gate_grid(rgb_u8: np.ndarray, gates: dict[str, np.ndarray]) -> Image.Image:
    """Render 2x2 grid of Spatial Attention Gate activations AG-0..AG-3 overlaid on input."""
    h, w, _ = rgb_u8.shape
    cell_h, cell_w = h // 2, w // 2
    base_small = np.asarray(Image.fromarray(rgb_u8).resize((cell_w, cell_h), Image.Resampling.BILINEAR), dtype=np.float32)
    # Warm plasma-like heatmap tint for gate intensity in [0, 1]
    canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), (20, 20, 20))
    order = [("ag0", "AG-0 (1/1)"), ("ag1", "AG-1 (1/2)"), ("ag2", "AG-2 (1/4)"), ("ag3", "AG-3 (1/8)")]
    for idx, (key, title) in enumerate(order):
        g = gates[key]
        g_img = Image.fromarray(np.clip(g * 255.0, 0, 255).astype(np.uint8), mode="L").resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        gf = np.asarray(g_img, dtype=np.float32) / 255.0  # (H/2, W/2)
        # Map 0 -> deep indigo/dark, 1 -> bright amber-gold
        r = np.clip(gf * 255.0 * 1.15, 0, 255)
        gr = np.clip((gf ** 1.4) * 210.0, 0, 255)
        b = np.clip((1.0 - gf) * 140.0 + gf * 30.0, 0, 255)
        heat = np.stack([r, gr, b], axis=-1)
        blend = base_small * 0.42 + heat * 0.58
        tile = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(tile)
        draw.rectangle((4, 4, 86, 20), fill=(18, 24, 21))
        draw.text((8, 6), title, fill=(248, 250, 248))
        ox = (idx % 2) * cell_w
        oy = (idx // 2) * cell_h
        canvas.paste(tile, (ox, oy))
    return canvas


def _prepare_probes(
    run_dir: Path,
    size: int,
    wild_dir: Path | None = None,
    max_wild_probes: int = 10,
) -> list[dict[str, Any]]:
    """Generate and persist static probe inputs/GTs once under snapshots/probes/."""
    probes_dir = run_dir / "snapshots" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    probes: list[dict[str, Any]] = []

    for spec in SYNTH_PROBES:
        cfg_dict = dict(spec["config"])
        cfg_dict["size"] = size
        is_3d_probe = cfg_dict.get("page_3d", "off") != "off"
        if is_3d_probe:
            cfg_dict.setdefault("texture_split", "holdout" if _texture_paths("holdout") else "off")
            cfg_dict.setdefault("exotic_split", "off")
            cfg_dict.setdefault("hard_shadows", True)
        else:
            cfg_dict["texture_split"] = "off"
            cfg_dict["exotic_split"] = "off"
            cfg_dict["hard_shadows"] = False
            cfg_dict["page_3d"] = "off"
        cfg = SynthConfig(**cfg_dict).validate()
        res = generate_patch(cfg)
        pid = spec["id"]
        rgb_u8 = np.asarray(res["raster"], dtype=np.uint8)
        res["raster"].save(probes_dir / f"{pid}_input.png")
        _render_ink_gray(res["alpha_gt"]).save(probes_dir / f"{pid}_gt_alpha.png")
        _render_pred_overlay(rgb_u8, res["alpha_gt"], res["skel_gt"]).save(probes_dir / f"{pid}_gt_overlay.png")
        probes.append(
            {
                "id": pid,
                "label": spec["label"],
                "subtitle": spec["subtitle"],
                "kind": "synth",
                "rgb_u8": rgb_u8,
                "rgb_t": torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...],
                "alpha_gt": res["alpha_gt"].astype(np.float32),
                "skel_gt": res["skel_gt"].astype(np.float32),
                "distractor_gt": res["distractor_gt"].astype(np.float32),
            }
        )

    if REAL_PAGE.is_file():
        real_img = Image.open(REAL_PAGE).convert("RGB")
        rw, rh = real_img.size
        crop_s = min(size, rw, rh)
        real_crops = [
            ("real_0p1_text", "Real 0_p1.jpg: Cursive + Rulings", "Unseen smartphone photo crop: Hebrew cursive, cross-outs, curved rules", max(0, min(160, rw - crop_s)), max(0, min(310, rh - crop_s))),
            ("real_0p1_floral", "Real 0_p1.jpg: Floral Cover + Desk", "Unseen smartphone photo crop: floral border, woven desk, page edge + Hebrew", max(0, rw - crop_s), max(0, min(260, rh - crop_s))),
        ]
        for pid, label, subtitle, x0, y0 in real_crops:
            crop = real_img.crop((x0, y0, x0 + crop_s, y0 + crop_s))
            if crop.size != (size, size):
                crop = crop.resize((size, size), Image.Resampling.LANCZOS)
            rgb_u8 = np.asarray(crop, dtype=np.uint8)
            crop.save(probes_dir / f"{pid}_input.png")
            probes.append(
                {
                    "id": pid,
                    "label": label,
                    "subtitle": subtitle,
                    "kind": "real_crop",
                    "rgb_u8": rgb_u8,
                    "rgb_t": torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...],
                }
            )

        # Full real 0_p1.jpg (run at full 768x1024, save visual preview at 384x512)
        full_u8 = np.asarray(real_img, dtype=np.uint8)
        prev_w, prev_h = max(1, rw // 2), max(1, rh // 2)
        real_img.resize((prev_w, prev_h), Image.Resampling.LANCZOS).save(probes_dir / "real_0p1_full_input.png")
        probes.append(
            {
                "id": "real_0p1_full",
                "label": "Real 0_p1.jpg: Full Page (768×1024)",
                "subtitle": "Overlapping Hann-blended tiled inference on the entire real photographed page",
                "kind": "real_full",
                "preview_size": (prev_w, prev_h),
                "rgb_u8": full_u8,
                "rgb_t": torch.from_numpy(full_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...],
            }
        )

    if max_wild_probes > 0:
        for item in _select_stratified_wild_samples(list_in_the_wild_samples(wild_dir), max_wild_probes):
            pid = str(item["id"])
            wpath = Path(item["path"])
            wimg = Image.open(wpath).convert("RGB")
            ww, wh = wimg.size
            # Cap inference long side to 1024 so high-res additions stay fast
            if max(ww, wh) > 1024:
                sc = 1024.0 / max(ww, wh)
                wimg = wimg.resize((max(1, int(round(ww * sc))), max(1, int(round(wh * sc)))), Image.Resampling.LANCZOS)
                ww, wh = wimg.size
            # Save preview with long side capped at 512px
            psc = min(1.0, 512.0 / max(ww, wh))
            pw, ph = max(1, int(round(ww * psc))), max(1, int(round(wh * psc)))
            wimg.resize((pw, ph), Image.Resampling.LANCZOS).save(probes_dir / f"{pid}_input.png")
            full_u8 = np.asarray(wimg, dtype=np.uint8)
            decade = item.get("decade_written") or ""
            ext = item.get("doc_ext") or ""
            leg = item.get("legibility_score")
            meta_bits = [b for b in (decade, ext, f"leg={leg}" if leg is not None else "") if b]
            sub_meta = ", ".join(meta_bits) if meta_bits else item["filename"]
            probes.append(
                {
                    "id": pid,
                    "label": f"Wild {pid.split('_')[-1]}: {item['filename']}",
                    "subtitle": f"Unseen in-the-wild contributor page ({sub_meta}, {ww}×{wh})",
                    "kind": "wild_full",
                    "preview_size": (pw, ph),
                    "rgb_u8": full_u8,
                    "rgb_t": torch.from_numpy(full_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None, ...],
                }
            )

    probe_manifest = [
        {
            "id": p["id"],
            "label": p["label"],
            "subtitle": p["subtitle"],
            "kind": p["kind"],
            "has_gt": p["kind"] == "synth",
            "input_file": f"probes/{p['id']}_input.png",
            "gt_alpha_file": f"probes/{p['id']}_gt_alpha.png" if p["kind"] == "synth" else None,
            "gt_overlay_file": f"probes/{p['id']}_gt_overlay.png" if p["kind"] == "synth" else None,
        }
        for p in probes
    ]
    _atomic_write_json(run_dir / "snapshots" / "probes.json", probe_manifest)
    return probes


@torch.no_grad()
def _prepare_stage1_0p1_cache(
    stage1_ckpt: str | None,
    real_full_probe: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Any] | None:
    """Precompute Stage 1 ROIs and paper-filled crops on 0_p1.jpg once at training start."""
    if not stage1_ckpt or real_full_probe is None:
        return None
    ck_path = Path(stage1_ckpt)
    if not ck_path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {ck_path}")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m1 = InkRegionDetector.from_state_dict(ck["model_state"]).to(device).eval()
    rgb_u8 = real_full_probe["rgb_u8"]
    s1 = predict_page(m1, rgb_u8, device=device, max_side=640)
    p_ink = s1["ink_region_prob"]
    p_page = s1["page_prob"]
    rois = extract_ink_rois(p_ink, thresh=0.25, pad_px=40)
    filled_rois: list[dict[str, Any]] = []
    for r in rois:
        y0, x0, y1, x1 = r["box"]
        crop_rgb = rgb_u8[y0:y1, x0:x1]
        valid = (p_page[y0:y1, x0:x1] >= 0.50).astype(np.float32)
        if valid.sum() < 16:
            valid = (p_ink[y0:y1, x0:x1] >= 0.25).astype(np.float32)
        filled = apply_paper_fill(crop_rgb, valid, dilate_px=0, smooth_sigma=4.0)
        filled_t = torch.from_numpy(np.ascontiguousarray(filled)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        filled_rois.append({"box": r["box"], "rgb_t": filled_t})
    w31_cache: dict[str, Any] | None = None
    w31_path = IN_THE_WILD_DIR / "31_w_n1.jpg"
    if w31_path.is_file():
        w_im = Image.open(w31_path).convert("RGB")
        w_im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        w_rgb = np.asarray(w_im, dtype=np.uint8)
        ws1 = predict_page(m1, w_rgb, device=device, max_side=640)
        wp_ink, wp_page = ws1["ink_region_prob"], ws1["page_prob"]
        wrois = extract_ink_rois(wp_ink, thresh=0.25, pad_px=40)
        wfilled: list[dict[str, Any]] = []
        for r in wrois:
            y0, x0, y1, x1 = r["box"]
            c_rgb = w_rgb[y0:y1, x0:x1]
            v = (wp_page[y0:y1, x0:x1] >= 0.50).astype(np.float32)
            if v.sum() < 16:
                v = (wp_ink[y0:y1, x0:x1] >= 0.25).astype(np.float32)
            fl = apply_paper_fill(c_rgb, v, dilate_px=0, smooth_sigma=4.0)
            ft = torch.from_numpy(np.ascontiguousarray(fl).copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            wfilled.append({"box": r["box"], "rgb_t": ft})
        w31_cache = {
            "H": int(w_rgb.shape[0]),
            "W": int(w_rgb.shape[1]),
            "ink_region_prob": wp_ink,
            "filled_rois": wfilled,
        }

    del m1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[ink_sep.train] Precomputed Stage 1 cache on 0_p1.jpg ({len(filled_rois)} ROI(s))"
        + (f" + 31_w_n1.jpg ({len(w31_cache['filled_rois'])} ROI(s))" if w31_cache else ""),
        flush=True,
    )
    return {
        "H": int(rgb_u8.shape[0]),
        "W": int(rgb_u8.shape[1]),
        "ink_region_prob": p_ink,
        "filled_rois": filled_rois,
        "w31": w31_cache,
    }


@torch.no_grad()
def _evaluate_real_page(
    model: InkSepUNet,
    real_full_probe: dict[str, Any] | None,
    device: torch.device,
    tile_size: int = 384,
    stage1_0p1_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Evaluate unlabeled real-world anti-shortcut and rotation-equivariance metrics on 0_p1.jpg."""
    if real_full_probe is None:
        return {}
    rgb = real_full_probe["rgb_t"].to(device)  # (1, 3, 1024, 768)
    out = predict_tiled(model, rgb, tile_size=tile_size)
    alpha = out["alpha"][0, 0].cpu().numpy()  # (1024, 768)
    skel = out["skel"][0, 0].cpu().numpy()
    pred_bin = (alpha > 0.30) | (skel > 0.45)

    # Known non-text clutter/margin mask on 0_p1.jpg (768 x 1024):
    # 1) Right floral cover + woven desk strip (x >= 700, y in [20, 1000])
    # 2) Top-left empty curved ruled-line corner (x in [35, 195], y in [25, 115])
    # 3) Top blank margin (x in [50, 500], y in [0, 32])
    h, w = pred_bin.shape
    margin_mask = np.zeros((h, w), dtype=bool)
    if w >= 740 and h >= 1000:
        margin_mask[20:1000, 700:w] = True
        margin_mask[25:115, 35:195] = True
        margin_mask[0:32, 50:500] = True
    else:
        margin_mask[:, int(w * 0.91):] = True
    margin_fpr = float(pred_bin[margin_mask].mean() * 100.0) if np.any(margin_mask) else 0.0

    # Rotation equivariance IoU at 0.5x resolution (512x384) upright vs rotated 90 deg CCW
    rgb_half = torch.nn.functional.interpolate(rgb, scale_factor=0.5, mode="bilinear", align_corners=False)
    o_up = predict_tiled(model, rgb_half, tile_size=tile_size)
    m_up = ((o_up["alpha"] > 0.30) | (o_up["skel"] > 0.45))[0, 0]
    rgb_rot = torch.rot90(rgb_half, k=1, dims=(2, 3))
    o_rot = predict_tiled(model, rgb_rot, tile_size=tile_size)
    m_rot = ((o_rot["alpha"] > 0.30) | (o_rot["skel"] > 0.45))[0, 0]
    m_unrot = torch.rot90(m_rot, k=-1, dims=(0, 1))
    inter = (m_up & m_unrot).sum().item()
    union = (m_up | m_unrot).sum().item()
    rot_iou = float(inter / max(1.0, union))

    metrics: dict[str, float] = {
        "real_0p1_margin_fpr": round(margin_fpr, 4),
        "real_0p1_rot_iou": round(rot_iou, 4),
    }

    # Live Stage 1 + Paper-Fill + Stage 2 end-to-end 0_p1.jpg bottom-edge & thumb monitors!
    if stage1_0p1_cache is not None:
        roi_outs = []
        for r in stage1_0p1_cache["filled_rois"]:
            ro = predict_tiled(model, r["rgb_t"].to(device), tile_size=tile_size)
            roi_outs.append({"box": r["box"], "alpha": ro["alpha"][0, 0].cpu().numpy(), "skel": ro["skel"][0, 0].cpu().numpy()})
        a_s1, s_s1 = composite_rois_to_canvas(
            stage1_0p1_cache["H"],
            stage1_0p1_cache["W"],
            roi_outs,
            ink_region_prob=stage1_0p1_cache["ink_region_prob"],
            soft_clip_low=0.12,
            soft_clip_high=0.28,
        )
        H, W = a_s1.shape
        bot_a = 100.0 * float((a_s1[H - 89 : H - 24, int(W * 0.30) + 40 : int(W * 0.30) + 344] > 0.30).mean())
        bot_s = 100.0 * float((s_s1[H - 89 : H - 24, int(W * 0.30) + 40 : int(W * 0.30) + 344] > 0.30).mean())
        thmb_s = 100.0 * float((s_s1[H - 144 : H - 24, 40:344] > 0.30).mean())
        flr_fpr = 100.0 * float((a_s1[:, int(W * 0.92) :] > 0.30).mean())
        metrics["s1_0p1_bot_alpha"] = round(bot_a, 3)
        metrics["s1_0p1_bot_skel"] = round(bot_s, 3)
        metrics["s1_0p1_thumb_skel"] = round(thmb_s, 3)
        metrics["s1_0p1_floral_fpr"] = round(flr_fpr, 4)

        w31 = stage1_0p1_cache.get("w31")
        if w31 is not None:
            w_outs = []
            for r in w31["filled_rois"]:
                ro = predict_tiled(model, r["rgb_t"].to(device), tile_size=tile_size)
                w_outs.append({"box": r["box"], "alpha": ro["alpha"][0, 0].cpu().numpy(), "skel": ro["skel"][0, 0].cpu().numpy()})
            wa, ws = composite_rois_to_canvas(
                w31["H"],
                w31["W"],
                w_outs,
                ink_region_prob=w31["ink_region_prob"],
                soft_clip_low=0.12,
                soft_clip_high=0.28,
            )
            on_m = w31["ink_region_prob"] >= 0.40
            if np.any(on_m):
                metrics["s1_w31_ink"] = round(100.0 * float((wa[on_m] > 0.30).mean()), 3)
                metrics["s1_w31_skel"] = round(100.0 * float((ws[on_m] > 0.45).mean()), 3)

    return metrics


@torch.no_grad()
def _evaluate_wild_pages(
    model: InkSepUNet,
    wild_probes: list[dict[str, Any]],
    device: torch.device,
    tile_size: int = 384,
) -> dict[str, float]:
    """Compute mean 90° rotation-equivariance IoU across local in_the_wild contributor pages."""
    if not wild_probes:
        return {}
    ious: list[float] = []
    for p in wild_probes:
        rgb_eval = p["rgb_t"].to(device)
        # Run tiled inference at the loaded full-page resolution (e.g. max_side=640) so tiny script isn't aliased away
        o_up = predict_tiled(model, rgb_eval, tile_size=tile_size)
        m_up = ((o_up["alpha"] > 0.30) | (o_up["skel"] > 0.45))[0, 0]
        rgb_rot = torch.rot90(rgb_eval, k=1, dims=(2, 3))
        o_rot = predict_tiled(model, rgb_rot, tile_size=tile_size)
        m_rot = ((o_rot["alpha"] > 0.30) | (o_rot["skel"] > 0.45))[0, 0]
        m_unrot = torch.rot90(m_rot, k=-1, dims=(0, 1))
        inter = float((m_up & m_unrot).sum().item())
        union = float((m_up | m_unrot).sum().item())
        ious.append(inter / max(1.0, union))
    return {"wild_rot_iou": round(float(np.mean(ious)), 4)}


@torch.no_grad()
def _save_snapshot(
    model: InkSepUNet,
    probes: list[dict[str, Any]],
    run_dir: Path,
    step: int,
    device: torch.device,
    snapshot_steps: list[int],
    tile_size: int = 384,
) -> None:
    model.eval()
    snap_dir = run_dir / "snapshots" / f"step_{step:06d}"
    snap_dir.mkdir(parents=True, exist_ok=True)

    probe_stats: dict[str, Any] = {}
    has_gates = False

    for p in probes:
        pid = p["id"]
        want_gates = pid == "real_0p1_floral"
        rgb_t = p["rgb_t"].to(device)
        if p["kind"] in ("real_full", "wild_full"):
            out = predict_tiled(model, rgb_t, tile_size=tile_size, return_gates=want_gates)
        else:
            out = predict_padded(model, rgb_t, return_gates=want_gates)
        alpha = out["alpha"][0, 0].cpu().numpy()
        skel = out["skel"][0, 0].cpu().numpy()
        rgb_u8 = p["rgb_u8"]

        ink_img = _render_ink_gray(alpha)
        ov_img = _render_pred_overlay(rgb_u8, alpha, skel)

        if p["kind"] in ("real_full", "wild_full"):
            tw, th = p.get("preview_size", (rgb_u8.shape[1] // 2, rgb_u8.shape[0] // 2))
            ink_img = ink_img.resize((tw, th), Image.Resampling.LANCZOS)
            ov_img = ov_img.resize((tw, th), Image.Resampling.LANCZOS)
        ink_img.save(snap_dir / f"{pid}_pred_alpha.png")
        ov_img.save(snap_dir / f"{pid}_pred_overlay.png")

        pred_bin = (alpha > 0.30) | (skel > 0.45)
        stat: dict[str, Any] = {
            "pred_ink_pct": round(float(pred_bin.mean() * 100.0), 2),
            "alpha_max": round(float(alpha.max()), 3),
        }

        if p["kind"] == "synth":
            err_img = _render_error_map(rgb_u8, alpha, skel, p["alpha_gt"])
            err_img.save(snap_dir / f"{pid}_error_map.png")
            bm = compute_batch_metrics(
                torch.from_numpy(alpha)[None, None],
                torch.from_numpy(skel)[None, None],
                torch.from_numpy(p["alpha_gt"])[None, None],
                torch.from_numpy(p["skel_gt"])[None, None],
                torch.from_numpy(p["distractor_gt"])[None, None],
            )
            stat.update({k: v for k, v in bm.items() if v is not None})

        if want_gates and "gates" in out:
            gates_np = {k: v[0, 0].cpu().numpy() for k, v in out["gates"].items()}
            _render_gate_grid(rgb_u8, gates_np).save(snap_dir / "gates_real_0p1_floral.png")
            has_gates = True

        probe_stats[pid] = stat

    _atomic_write_json(
        snap_dir / "meta.json",
        {
            "step": step,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "has_gates": has_gates,
            "probes": probe_stats,
        },
    )
    if step not in snapshot_steps:
        snapshot_steps.append(step)
        snapshot_steps.sort()
    _atomic_write_json(run_dir / "snapshots" / "index.json", {"steps": snapshot_steps})


@torch.no_grad()
def _run_validation(
    model: InkSepUNet,
    val_batches: list[dict[str, torch.Tensor]],
    real_full_probe: dict[str, Any] | None,
    wild_probes: list[dict[str, Any]],
    device: torch.device,
    cldice_weight: float,
    tile_size: int = 384,
    val_3d_batches: list[dict[str, torch.Tensor]] | None = None,
    val_local_batches: list[dict[str, torch.Tensor]] | None = None,
    stage1_0p1_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    # Global pixel-level counters so F1/IoU/FPR are strictly invariant to validation batch_size
    g_tp = g_fp = g_fn = 0.0
    g_stp = g_sfp = g_sfn = 0.0
    g_dist_fp = g_dist_n = 0.0
    g_pneg_fp = g_pneg_n = 0.0

    for batch in val_batches:
        rgb = batch["rgb"].to(device)
        a_gt = batch["alpha"].to(device)
        s_gt = batch["skel"].to(device)
        d_gt = batch["distractor"].to(device)
        rw = batch["radius_weight"].to(device)

        out = model(rgb)
        losses = compute_inksep_losses(
            out["alpha_logits"],
            out["skel_logits"],
            a_gt,
            s_gt,
            d_gt,
            radius_weight=rw,
            cldice_weight=cldice_weight,
        )
        ap = torch.sigmoid(out["alpha_logits"]).float()
        sp = torch.sigmoid(out["skel_logits"]).float()
        a_t = a_gt.float()
        s_t = s_gt.float()
        d_t = d_gt.float()

        pred_bin = (ap > 0.30) | (sp > 0.45)
        gt_bin = a_t > 0.25
        g_tp += float((pred_bin & gt_bin).sum().item())
        g_fp += float((pred_bin & ~gt_bin).sum().item())
        g_fn += float((~pred_bin & gt_bin).sum().item())

        sp_bin = sp > 0.35
        st_bin = s_t > 0.35
        g_stp += float((sp_bin & st_bin).sum().item())
        g_sfp += float((sp_bin & ~st_bin).sum().item())
        g_sfn += float((~sp_bin & st_bin).sum().item())

        dist_neg = (d_t > 0.25) & ~gt_bin
        g_dist_n += float(dist_neg.sum().item())
        g_dist_fp += float((pred_bin & dist_neg).sum().item())

        pure_mask = a_t.amax(dim=(1, 2, 3)) < 1e-4
        if torch.any(pure_mask):
            g_pneg_fp += float(pred_bin[pure_mask].float().sum().item())
            g_pneg_n += float(pred_bin[pure_mask].numel())

        bs = rgb.shape[0]
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v.item()) * bs
            counts[k] = counts.get(k, 0) + bs

    res = {k: round(sums[k] / max(1, counts[k]), 5) for k in sums}
    res["ink_f1"] = round((2.0 * g_tp) / max(1.0, 2.0 * g_tp + g_fp + g_fn), 5)
    res["ink_iou"] = round(g_tp / max(1.0, g_tp + g_fp + g_fn), 5)
    res["skel_f1"] = round((2.0 * g_stp) / max(1.0, 2.0 * g_stp + g_sfp + g_sfn), 5)
    res["distractor_fpr"] = round((100.0 * g_dist_fp / g_dist_n) if g_dist_n > 0 else 0.0, 5)
    if g_pneg_n > 0:
        res["pure_neg_fpr"] = round(100.0 * g_pneg_fp / g_pneg_n, 5)
    if val_3d_batches:
        tp3 = fp3 = fn3 = 0.0
        dfp3 = dn3 = 0.0
        for batch in val_3d_batches:
            rgb = batch["rgb"].to(device)
            a_gt = batch["alpha"].to(device)
            d_gt = batch["distractor"].to(device)
            out = model(rgb)
            ap = torch.sigmoid(out["alpha_logits"]).detach()
            sp = torch.sigmoid(out["skel_logits"]).detach()
            a_t = a_gt.detach()
            d_t = d_gt.detach()
            pred_bin = (ap > 0.30) | (sp > 0.45)
            gt_bin = a_t > 0.30
            tp3 += float((pred_bin & gt_bin).sum().item())
            fp3 += float((pred_bin & ~gt_bin).sum().item())
            fn3 += float((~pred_bin & gt_bin).sum().item())
            dist_neg = (d_t > 0.25) & ~gt_bin
            dn3 += float(dist_neg.sum().item())
            dfp3 += float((pred_bin & dist_neg).sum().item())
        res["val_3d_ink_f1"] = round((2.0 * tp3) / max(1.0, 2.0 * tp3 + fp3 + fn3), 5)
        res["val_3d_dist_fpr"] = round((100.0 * dfp3 / dn3) if dn3 > 0 else 0.0, 5)
    if val_local_batches:
        tpl = fpl = fnl = 0.0
        dfpl = dnl = 0.0
        for batch in val_local_batches:
            rgb = batch["rgb"].to(device)
            a_gt = batch["alpha"].to(device)
            d_gt = batch["distractor"].to(device)
            out = model(rgb)
            ap = torch.sigmoid(out["alpha_logits"]).detach()
            sp = torch.sigmoid(out["skel_logits"]).detach()
            pred_bin = (ap > 0.30) | (sp > 0.45)
            gt_bin = a_gt.detach() > 0.25
            tpl += float((pred_bin & gt_bin).sum().item())
            fpl += float((pred_bin & ~gt_bin).sum().item())
            fnl += float((~pred_bin & gt_bin).sum().item())
            dist_neg = (d_gt.detach() > 0.25) & ~gt_bin
            dnl += float(dist_neg.sum().item())
            dfpl += float((pred_bin & dist_neg).sum().item())
        res["val_local_ink_f1"] = round((2.0 * tpl) / max(1.0, 2.0 * tpl + fpl + fnl), 5)
        res["val_local_dist_fpr"] = round((100.0 * dfpl / dnl) if dnl > 0 else 0.0, 5)
    real_metrics = _evaluate_real_page(
        model,
        real_full_probe,
        device,
        tile_size=tile_size,
        stage1_0p1_cache=stage1_0p1_cache,
    )
    res.update(real_metrics)
    wild_metrics = _evaluate_wild_pages(model, wild_probes, device, tile_size=tile_size)
    res.update(wild_metrics)
    return res


def _build_val_local_batches(size: int, batch_size: int) -> list[dict[str, torch.Tensor]]:
    items = []
    for sp in VAL_LOCAL_SPECS:
        d = dict(sp)
        d["size"] = size
        d["texture_split"] = "off"
        d["exotic_split"] = "holdout" if (d.get("domain") == "exotic_scripts" and _exotic_font_catalog("holdout")) else "off"
        items.append(_sample_to_tensors(generate_patch(SynthConfig(**d).validate())))
    batches = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        batches.append({k: torch.stack([c[k] for c in chunk], dim=0) for k in chunk[0]})
    return batches


def _build_val_batches(size: int, n_samples: int, batch_size: int) -> list[dict[str, torch.Tensor]]:
    specs = VAL_SPECS[: max(1, min(n_samples, len(VAL_SPECS)))]
    items = []
    for sp in specs:
        d = dict(sp)
        d["size"] = size
        # Preserve the original synthetic validation set for cross-run comparisons.
        d["texture_split"] = "off"
        d["exotic_split"] = "off"
        d["hard_shadows"] = False
        d["page_3d"] = "off"
        cfg = SynthConfig(**d).validate()
        items.append(_sample_to_tensors(generate_patch(cfg)))
    batches = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        batches.append({k: torch.stack([c[k] for c in chunk], dim=0) for k in chunk[0]})
    return batches


def _build_val_3d_batches(size: int, batch_size: int) -> list[dict[str, torch.Tensor]]:
    tex_split = "holdout" if _texture_paths("holdout") else "off"
    items = []
    for sp in VAL_3D_SPECS:
        d = {k: v for k, v in sp.items() if k != "label"}
        d["size"] = size
        d["texture_split"] = tex_split
        d["exotic_split"] = "off"
        d["hard_shadows"] = True
        cfg = SynthConfig(**d).validate()
        items.append(_sample_to_tensors(generate_patch(cfg)))
    batches = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        batches.append({k: torch.stack([c[k] for c in chunk], dim=0) for k in chunk[0]})
    return batches


def _compute_snapshot_schedule(total_steps: int, snapshot_every: int) -> set[int]:
    early = [0, 15, 35, 60, 100, 150, 225, 300, 400, 500]
    sched = {s for s in early if s <= total_steps}
    step = snapshot_every
    while step <= total_steps:
        sched.add(step)
        step += snapshot_every
    sched.add(total_steps)
    return sched


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _resolve_resume_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    # GCS FUSE writes a new object on close. Prefer completed immutable
    # checkpoints over mutable latest.pt, which can be interrupted on rename.
    candidates = sorted((path / "checkpoints").glob("step_*.pt"), reverse=True)
    return candidates[0] if candidates else path / "checkpoints" / "latest.pt"


def train(args: argparse.Namespace) -> Path:
    device = _pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    init_weights = getattr(args, "init_weights", None)
    if init_weights and getattr(args, "resume", None):
        raise ValueError("--init-weights and --resume are mutually exclusive")

    resume_ckpt: dict[str, Any] | None = None
    start_step = 0
    if getattr(args, "resume", None):
        ckpt_path = _resolve_resume_checkpoint(Path(args.resume))
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        resume_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        run_dir = ckpt_path.parent.parent
        run_id = run_dir.name
        start_step = int(resume_ckpt.get("step", 0))
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in args.run_name).strip("_") or "run"
        run_id = args.run_id or f"{stamp}_{safe_name}"
        run_dir = Path(args.runs_dir) / run_id
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)

    if resume_ckpt is not None:
        model = InkSepUNet.from_state_dict(resume_ckpt["model_state"]).to(device)
    else:
        pad_mode = getattr(args, "conv_padding_mode", "zeros")
        model = InkSepUNet(padding_mode=pad_mode).to(device)
        if init_weights:
            initial = torch.load(init_weights, map_location="cpu", weights_only=False)
            ws_msg = warm_start_model_state(model, initial["model_state"])
            print(f"[ink_sep.train] --init-weights ({init_weights}): {ws_msg}", flush=True)
    arch_spec = describe_architecture(model, args.size, args.size)
    local_only = bool(getattr(args, "local_only", False))
    stage1_ckpt = getattr(args, "stage1_ckpt", None)

    config_data = {
        "run_id": run_id,
        "run_name": args.run_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "device": str(device),
        "size": args.size,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "steps": args.steps,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "cldice_start": args.cldice_start,
        "cldice_ramp": args.cldice_ramp,
        "cldice_max_weight": args.cldice_max_weight,
        "log_every": args.log_every,
        "val_every": args.val_every,
        "snapshot_every": args.snapshot_every,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "init_weights": init_weights,
        "full_page_prob": args.full_page_prob,
        "rotation_prob": getattr(args, "rotation_prob", 0.0),
        "texture_split": getattr(args, "texture_split", "train"),
        "exotic_split": getattr(args, "exotic_split", "train"),
        "page_3d": getattr(args, "page_3d", "auto"),
        "local_only": local_only,
        "conv_padding_mode": model.padding_mode,
        "stage1_ckpt": stage1_ckpt,
        "input_channels": model.in_channels,
        "use_lum_refl": model.use_lum_refl,
        "model_params": arch_spec["total_params"],
        "model_fp16_mb": arch_spec["fp16_mb"],
    }
    _atomic_write_json(run_dir / "config.json", config_data)

    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.jsonl"

    def write_status(state: str, step: int, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "run_id": run_id,
            "run_name": args.run_name,
            "state": state,
            "pid": os.getpid(),
            "device": str(device),
            "step": step,
            "total_steps": args.steps,
            "progress_pct": round(100.0 * step / max(1, args.steps), 2),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(status_path, payload)

    write_status("initializing", 0, {"message": "Preparing fixed validation batches & visual probes..."})
    print(f"[ink_sep.train] Run {run_id} on {device} ({arch_spec['total_params']:,} params)", flush=True)

    wild_dir_path = Path(args.in_the_wild_dir) if args.in_the_wild_dir else IN_THE_WILD_DIR
    probes = _prepare_probes(
        run_dir,
        args.size,
        wild_dir=wild_dir_path,
        max_wild_probes=args.max_wild_probes,
    )
    real_full_probe = next((p for p in probes if p["id"] == "real_0p1_full"), None)
    stage1_0p1_cache = _prepare_stage1_0p1_cache(stage1_ckpt, real_full_probe, device)
    wild_eval_items = _load_wild_eval_tensors(wild_dir_path, max_eval=args.max_wild_eval, max_side=args.wild_eval_max_side)
    val_batches = _build_val_batches(args.size, args.val_samples, min(4, args.batch_size))
    val_3d_batches = _build_val_3d_batches(args.size, min(4, args.batch_size))
    val_local_batches = _build_val_local_batches(args.size, min(4, args.batch_size)) if local_only else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_for_step(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / max(1, args.warmup_steps)
        prog = float(step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def cldice_weight_for_step(step: int) -> float:
        if step < args.cldice_start:
            return 0.0
        if args.cldice_ramp <= 0:
            return args.cldice_max_weight
        frac = min(1.0, (step - args.cldice_start) / float(args.cldice_ramp))
        return args.cldice_max_weight * frac

    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[ink_sep.train] Received signal {signum}, stopping cleanly after current step...", flush=True)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_signal)
    stop_file = run_dir / "STOP"

    snapshot_sched = _compute_snapshot_schedule(args.steps, args.snapshot_every)
    snapshot_steps: list[int] = []
    best_val_f1 = -1.0
    latest_val: dict[str, Any] = {}
    latest_train: dict[str, Any] = {}

    def append_metric(row: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        if "optimizer_state" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        latest_val = dict(resume_ckpt.get("val_metrics") or {})
        best_ckpt_path = run_dir / "checkpoints" / "best.pt"
        if best_ckpt_path.is_file():
            bckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            best_val_f1 = float((bckpt.get("val_metrics") or {}).get("ink_f1", -1.0))
        elif "ink_f1" in latest_val:
            best_val_f1 = float(latest_val["ink_f1"])
        idx_path = run_dir / "snapshots" / "index.json"
        if idx_path.is_file():
            try:
                prev_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                snapshot_steps = [int(s) for s in prev_idx.get("steps", []) if int(s) <= start_step]
            except Exception:
                snapshot_steps = []
        # Trim any metrics logged after start_step so resumed curves stay strictly monotonic
        if metrics_path.is_file():
            kept = []
            for ln in metrics_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if int(obj.get("step", 0)) <= start_step:
                        kept.append(ln)
                except Exception:
                    continue
            metrics_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        print(
            f"[ink_sep.train] Resuming {run_id} from step {start_step}/{args.steps} "
            f"(best_val_f1={best_val_f1:.4f}, {len(snapshot_steps)} prior snapshots)",
            flush=True,
        )
    else:
        # Step 0 baseline snapshot & validation so the user sees the untrained starting point!
        val0 = _run_validation(
            model,
            val_batches,
            real_full_probe,
            wild_eval_items,
            device,
            cldice_weight=0.0,
            tile_size=args.size,
            val_3d_batches=val_3d_batches,
            val_local_batches=val_local_batches,
            stage1_0p1_cache=stage1_0p1_cache,
        )
        latest_val = val0
        append_metric({"kind": "val", "step": 0, "ts": time.time(), "cldice_weight": 0.0, **val0})
        if 0 in snapshot_sched:
            _save_snapshot(model, probes, run_dir, 0, device, snapshot_steps, tile_size=args.size)
        wild_str = f" wild_rot={val0['wild_rot_iou']:.3f}" if "wild_rot_iou" in val0 else ""
        v3d_str = f" 3d_f1={val0['val_3d_ink_f1']:.4f} 3d_fpr={val0['val_3d_dist_fpr']:.2f}%" if "val_3d_ink_f1" in val0 else ""
        loc_str = f" loc_f1={val0['val_local_ink_f1']:.4f} loc_fpr={val0['val_local_dist_fpr']:.2f}%" if "val_local_ink_f1" in val0 else ""
        s1_str = f" s1_bot_a={val0['s1_0p1_bot_alpha']:.2f}% s1_bot_s={val0['s1_0p1_bot_skel']:.2f}% s1_thmb_s={val0['s1_0p1_thumb_skel']:.2f}%" if "s1_0p1_bot_alpha" in val0 else ""
        print(
            f"[step 0/{args.steps}] val_loss={val0['loss_total']:.4f} ink_f1={val0['ink_f1']:.4f} "
            f"dist_fpr={val0['distractor_fpr']:.2f}% 0p1_fpr={val0.get('real_0p1_margin_fpr', 0):.2f}%{wild_str}{v3d_str}{loc_str}{s1_str}",
            flush=True,
        )

    dataset = OnlineSynthDataset(
        size=args.size,
        base_seed=args.seed * 1000 + start_step * 997,
        full_page_prob=getattr(args, "full_page_prob", 0.80),
        rotation_prob=getattr(args, "rotation_prob", 0.0),
        texture_split=getattr(args, "texture_split", "train"),
        exotic_split=getattr(args, "exotic_split", "train"),
        page_3d=getattr(args, "page_3d", "auto"),
        tiles_per_page=getattr(args, "tiles_per_page", 6),
        shuffle_buffer=64 if local_only else 24,
        local_only=local_only,
    )
    dl_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if args.num_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **dl_kwargs)
    data_iter = iter(loader)

    t_start = time.perf_counter()
    step_times: list[float] = []
    samples_seen = start_step * args.batch_size * args.grad_accum
    write_status(
        "running",
        start_step,
        {
            "samples_seen": samples_seen,
            "best_val_f1": round(best_val_f1, 4) if best_val_f1 >= 0 else None,
            "latest_val": latest_val,
            "latest_snapshot_step": snapshot_steps[-1] if snapshot_steps else 0,
        },
    )

    completed_step = start_step
    try:
        for step in range(start_step + 1, args.steps + 1):
            if stop_file.exists():
                stop_requested = True
                try:
                    stop_file.unlink()
                except OSError:
                    pass
                print(f"[ink_sep.train] Found stop file {stop_file}, stopping cleanly...", flush=True)
            if stop_requested:
                break
            t_step = time.perf_counter()
            model.train()

            lr_now = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            cl_w = cldice_weight_for_step(step)

            optimizer.zero_grad(set_to_none=True)
            accum_losses: dict[str, float] = {}

            for _ in range(args.grad_accum):
                batch = next(data_iter)
                rgb = batch["rgb"].to(device)
                a_gt = batch["alpha"].to(device)
                s_gt = batch["skel"].to(device)
                d_gt = batch["distractor"].to(device)
                rw = batch["radius_weight"].to(device)

                out = model(rgb)
                losses = compute_inksep_losses(
                    out["alpha_logits"],
                    out["skel_logits"],
                    a_gt,
                    s_gt,
                    d_gt,
                    radius_weight=rw,
                    cldice_weight=cl_w,
                )
                (losses["loss_total"] / args.grad_accum).backward()
                samples_seen += rgb.shape[0]
                for k, v in losses.items():
                    accum_losses[k] = accum_losses.get(k, 0.0) + float(v.item()) / args.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0).item())
            optimizer.step()

            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            completed_step = step
            dt = time.perf_counter() - t_step
            step_times.append(dt)
            if len(step_times) > 30:
                step_times.pop(0)
            avg_step_s = sum(step_times) / len(step_times)
            eta_s = avg_step_s * (args.steps - step)

            latest_train = {k: round(v, 5) for k, v in accum_losses.items()}

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                row = {
                    "kind": "train",
                    "step": step,
                    "ts": time.time(),
                    "lr": round(lr_now, 7),
                    "cldice_weight": round(cl_w, 4),
                    "grad_norm": round(grad_norm, 3),
                    "step_ms": round(avg_step_s * 1000.0, 1),
                    **latest_train,
                }
                append_metric(row)
                print(
                    f"[step {step:4d}/{args.steps}] loss={latest_train['loss_total']:.4f} "
                    f"(ink={latest_train['loss_ink']:.3f} dice={latest_train['loss_dice']:.3f} "
                    f"skel={latest_train['loss_skel']:.3f} cl={latest_train['loss_cldice']:.3f} "
                    f"neg={latest_train['loss_hard_neg']:.3f}) lr={lr_now:.2e} {avg_step_s:.2f}s/step",
                    flush=True,
                )

            if step % args.val_every == 0 or step == args.steps:
                val_res = _run_validation(
                    model,
                    val_batches,
                    real_full_probe,
                    wild_eval_items,
                    device,
                    cldice_weight=cl_w,
                    tile_size=args.size,
                    val_3d_batches=val_3d_batches,
                    val_local_batches=val_local_batches,
                    stage1_0p1_cache=stage1_0p1_cache,
                )
                latest_val = val_res
                append_metric({"kind": "val", "step": step, "ts": time.time(), "cldice_weight": round(cl_w, 4), **val_res})
                wild_str = f" wild_rot={val_res['wild_rot_iou']:.3f}" if "wild_rot_iou" in val_res else ""
                v3d_str = f" 3d_f1={val_res['val_3d_ink_f1']:.4f} 3d_fpr={val_res['val_3d_dist_fpr']:.2f}%" if "val_3d_ink_f1" in val_res else ""
                loc_str = f" loc_f1={val_res['val_local_ink_f1']:.4f} loc_fpr={val_res['val_local_dist_fpr']:.2f}%" if "val_local_ink_f1" in val_res else ""
                s1_str = f" s1_bot_a={val_res['s1_0p1_bot_alpha']:.2f}% s1_bot_s={val_res['s1_0p1_bot_skel']:.2f}% s1_thmb_s={val_res['s1_0p1_thumb_skel']:.2f}%" if "s1_0p1_bot_alpha" in val_res else ""
                print(
                    f"  [VAL step {step:4d}] loss={val_res['loss_total']:.4f} ink_f1={val_res['ink_f1']:.4f} "
                    f"skel_f1={val_res['skel_f1']:.4f} dist_fpr={val_res['distractor_fpr']:.3f}% "
                    f"pure_neg_fpr={val_res.get('pure_neg_fpr', 0):.3f}% "
                    f"0p1_fpr={val_res.get('real_0p1_margin_fpr', 0):.3f}% rot_iou={val_res.get('real_0p1_rot_iou', 0):.3f}{wild_str}{v3d_str}{loc_str}{s1_str}",
                    flush=True,
                )

                ckpt = {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config_data,
                    "val_metrics": val_res,
                }
                if os.environ.get("INKSEP_DURABLE_STEPS") == "1":
                    # Unique object: upload completes on close; never overwrite a
                    # checkpoint that a subsequent execution might need.
                    torch.save(ckpt, run_dir / "checkpoints" / f"step_{step:06d}.pt")
                tmp_latest = run_dir / "checkpoints" / "latest.pt.tmp"
                torch.save(ckpt, tmp_latest)
                os.replace(tmp_latest, run_dir / "checkpoints" / "latest.pt")
                sel_metric = val_res.get("val_local_ink_f1", val_res.get("ink_f1", -1.0)) if local_only else val_res.get("ink_f1", -1.0)
                if sel_metric > best_val_f1:
                    best_val_f1 = sel_metric
                    tmp_best = run_dir / "checkpoints" / "best.pt.tmp"
                    torch.save(ckpt, tmp_best)
                    os.replace(tmp_best, run_dir / "checkpoints" / "best.pt")

            if step in snapshot_sched:
                _save_snapshot(model, probes, run_dir, step, device, snapshot_steps, tile_size=args.size)

            if step == 1 or step % args.log_every == 0 or step in snapshot_sched or step % args.val_every == 0:
                write_status(
                    "running",
                    step,
                    {
                        "lr": round(lr_now, 7),
                        "cldice_weight": round(cl_w, 4),
                        "samples_seen": samples_seen,
                        "step_ms": round(avg_step_s * 1000.0, 1),
                        "elapsed_sec": round(time.perf_counter() - t_start, 1),
                        "eta_sec": round(eta_s, 1),
                        "best_val_f1": round(best_val_f1, 4) if best_val_f1 >= 0 else None,
                        "latest_train": latest_train,
                        "latest_val": latest_val,
                        "latest_snapshot_step": snapshot_steps[-1] if snapshot_steps else 0,
                    },
                )

        final_state = "stopped" if stop_requested else "completed"
        final_step = completed_step
        ckpt = {
            "step": final_step,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config_data,
            "val_metrics": latest_val,
        }
        tmp_latest = run_dir / "checkpoints" / "latest.pt.tmp"
        torch.save(ckpt, tmp_latest)
        os.replace(tmp_latest, run_dir / "checkpoints" / "latest.pt")
        write_status(
            final_state,
            final_step,
            {
                "samples_seen": samples_seen,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "eta_sec": 0.0,
                "best_val_f1": round(best_val_f1, 4) if best_val_f1 >= 0 else None,
                "latest_train": latest_train,
                "latest_val": latest_val,
                "latest_snapshot_step": snapshot_steps[-1] if snapshot_steps else 0,
            },
        )
        print(f"[ink_sep.train] Finished ({final_state}) at step {final_step}. Run dir: {run_dir}", flush=True)
    except Exception as exc:
        write_status("failed", locals().get("step", 0), {"error": repr(exc)})
        raise
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train InkSep-UNet with per-run disk logging and visual snapshots.")
    p.add_argument("--run-name", default="canary_01", help="Human-readable run name suffix")
    p.add_argument("--run-id", default=None, help="Explicit run folder name (overrides timestamp_name)")
    p.add_argument("--resume", default=None, help="Resume an existing run directory or checkpoint path (.pt)")
    p.add_argument("--init-weights", default=None, help="Initialize a new run from checkpoint model weights only")
    p.add_argument("--runs-dir", default=str(RUNS_DIR), help="Root directory for run folders")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--size", type=int, default=384, choices=[256, 384, 512])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--cldice-start", type=int, default=300, help="Step to start ramping soft-clDice loss")
    p.add_argument("--cldice-ramp", type=int, default=250, help="Steps over which soft-clDice ramps to max weight")
    p.add_argument("--cldice-max-weight", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--snapshot-every", type=int, default=100)
    p.add_argument("--val-samples", type=int, default=30)
    p.add_argument("--full-page-prob", type=float, default=0.80, help="Fraction of generated streams using full-page-and-slice composition (v4)")
    p.add_argument("--rotation-prob", type=float, default=0.0, help="Probability of a random nonzero right-angle rotation for each training tile; 0 retains v4 behavior")
    p.add_argument("--texture-split", choices=["train", "off"], default="train", help="Use manifest-listed training photographs, or procedural surfaces only")
    p.add_argument("--exotic-split", choices=["train", "off"], default="train", help="Include curated dead-language & conlang fonts in mixed training streams")
    p.add_argument("--page-3d", choices=["auto", "off"], default="auto", help="Enable lean 3D page-in-a-box synthesis in physical training samples (auto ~28%%) or disable (off)")
    p.add_argument("--local-only", action="store_true", help="Stage 2 (v9) pure-local mode: strictly on-page tiles with zero surrounds/thumbs/covers/UI + paper-fill seam augmentation")
    p.add_argument("--conv-padding-mode", choices=["zeros", "reflect"], default="zeros", help="Spatial Conv2d padding mode (reflect recommended for v9 local-only)")
    p.add_argument("--stage1-ckpt", default=None, help="Optional Stage 1 InkRegionDetector checkpoint (.pt) for live end-to-end 0_p1.jpg bottom/thumb monitoring")
    p.add_argument("--tiles-per-page", type=int, default=6, help="Stratified tiles sliced per full synthetic page")
    p.add_argument("--in-the-wild-dir", default=str(IN_THE_WILD_DIR), help="Folder of local in-the-wild validation images")
    p.add_argument("--max-wild-probes", type=int, default=14, help="Stratified in-the-wild visual snapshot probes (0 to disable)")
    p.add_argument("--max-wild-eval", type=int, default=30, help="Max in-the-wild pages evaluated for wild_rot_iou (0 to disable)")
    p.add_argument("--wild-eval-max-side", type=int, default=640, help="Max side resolution for tiled wild_rot_iou evaluation")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
