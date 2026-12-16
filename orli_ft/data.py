"""Synthetic Hebrew-focused & multi-script ORLI dataset + fixed validation suite.

Wraps ``document_synth.synth.generate_full_page(..., return_baselines=True)`` directly on
raw degraded full-page RGB images (parallel to InkSep Stage 1+2) and encodes
exact ground-truth curved baselines in reading order for ORLI finetuning.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset

from document_synth.synth import IN_THE_WILD_DIR, REAL_PAGE, SynthConfig, generate_full_page
from orli_ft.core.modules.baseline import (
    DEFAULT_NUM_BASELINE_POINTS,
    baseline_polyline_dim,
    curve_vector_dim,
    fixed_arc_length_resample,
    polyline_to_curve_vector,
)
from orli_ft.model import preprocess_image

BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
LINE_TOKEN_ID = 3


def encode_baselines_to_targets(
    baselines_norm: list[list[list[float]]],
    num_points: int = DEFAULT_NUM_BASELINE_POINTS,
    max_lines: int = 240,
) -> dict[str, torch.Tensor]:
    """Encode reading-order-sorted normalized baselines into ORLI teacher-forcing tensors."""
    baseline_dim = curve_vector_dim(num_points)
    polyline_dim = baseline_polyline_dim(num_points)

    curves_list: list[torch.Tensor] = [torch.zeros(baseline_dim, dtype=torch.float32)]
    polys_list: list[torch.Tensor] = [torch.zeros(polyline_dim, dtype=torch.float32)]

    kept = baselines_norm[:max_lines]
    for bl in kept:
        pts = torch.tensor(bl, dtype=torch.float32).reshape(-1, 2).clamp(0.0, 1.0)
        if pts.shape[0] < 2:
            continue
        if float(torch.linalg.norm(pts[-1] - pts[0]).item()) < 1e-4:
            continue
        resampled = fixed_arc_length_resample(pts, num_points=num_points)
        vec = polyline_to_curve_vector(resampled)
        if not (torch.isfinite(vec).all() and torch.isfinite(resampled).all()):
            continue
        curves_list.append(vec)
        polys_list.append(resampled.reshape(polyline_dim))

    # Append EOS sentinel (-1 in curve/polyline targets)
    curves_list.append(torch.full((baseline_dim,), -1.0, dtype=torch.float32))
    polys_list.append(torch.full((polyline_dim,), -1.0, dtype=torch.float32))

    curves = torch.stack(curves_list, dim=0)
    polylines = torch.stack(polys_list, dim=0)

    seq_len = curves.shape[0]
    cls_ids = torch.full((seq_len,), LINE_TOKEN_ID, dtype=torch.long)
    cls_ids[0] = BOS_TOKEN_ID
    cls_ids[-1] = EOS_TOKEN_ID
    tokens = F.one_hot(cls_ids, num_classes=4).float()

    return {
        "tokens": tokens,        # [N+2, 4]
        "curves": curves,        # [N+2, 21]
        "polylines": polylines,  # [N+2, 32]
    }


def preprocess_alpha_mask(
    alpha_gt: np.ndarray,
    mask_size: tuple[int, int],
) -> torch.Tensor:
    """Resize foreground ink alpha GT `(H, W)` in [0, 1] to `(1, H_m, W_m)` aligned with `preprocess_image`."""
    mh, mw = int(mask_size[0]), int(mask_size[1])
    arr = np.asarray(alpha_gt, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
    if tuple(t.shape[-2:]) != (mh, mw):
        t = F.interpolate(t, size=(mh, mw), mode="bilinear", align_corners=False)
    return t.squeeze(0).clamp(0.0, 1.0).contiguous()


def collate_orli_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad ORLI sequences to the longest sequence in the batch with -1 (portable, no libc)."""
    max_len = max(int(item["tokens"].shape[0]) for item in batch)
    images = torch.stack([item["image"] for item in batch], dim=0)
    tokens = torch.stack(
        [F.pad(item["tokens"], (0, 0, 0, max_len - int(item["tokens"].shape[0])), value=-1.0) for item in batch],
        dim=0,
    )
    curves = torch.stack(
        [F.pad(item["curves"], (0, 0, 0, max_len - int(item["curves"].shape[0])), value=-1.0) for item in batch],
        dim=0,
    )
    polylines = torch.stack(
        [F.pad(item["polylines"], (0, 0, 0, max_len - int(item["polylines"].shape[0])), value=-1.0) for item in batch],
        dim=0,
    )
    out: dict[str, torch.Tensor] = {
        "image": images,
        "tokens": tokens,
        "curves": curves,
        "polylines": polylines,
    }
    if all("ink_alpha" in item and item["ink_alpha"] is not None for item in batch):
        out["ink_alpha"] = torch.stack([item["ink_alpha"] for item in batch], dim=0)
    return out


def sample_orli_synth_config(
    rng: np.random.Generator,
    *,
    hebrew_ratio: float = 0.70,
    pure_neg_ratio: float = 0.02,
    marginalia_ratio: float = 0.12,
    heavy_bleed_ratio: float = 0.30,
    texture_split: str = "train",
    exotic_split: str = "train",
) -> SynthConfig:
    """Sample a full-page SynthConfig biased toward Hebrew while retaining multi-script coverage."""
    seed = int(rng.integers(0, 2**31 - 1))
    u = float(rng.random())
    if u < pure_neg_ratio:
        domain = "pure_negative"
    elif u < pure_neg_ratio + hebrew_ratio:
        # Hebrew-focused domains: mostly cursive/handwritten Hebrew + printed/mixed + digital Hebrew notes
        domain = str(
            rng.choice(
                ["hebrew_hand", "hebrew_all", "digital_notes"],
                p=[0.74, 0.16, 0.10],
            )
        )
    else:
        domain = str(
            rng.choice(
                ["multiscript", "math_notes", "casia_online", "exotic_scripts", "asemic"],
                p=[0.46, 0.20, 0.16, 0.12, 0.06],
            )
        )

    if domain == "digital_notes":
        composition = "digital_screen" if rng.random() < 0.65 else "full_dense"
    else:
        composition = str(
            rng.choice(
                ["full_dense", "page_on_surround", "sparse_partial", "two_page_spread"],
                p=[0.36, 0.30, 0.18, 0.16],
            )
        )

    # Avoid ultra-tiny micro text on two-page spreads where lines become sub-10px after resize
    stroke_scale = "auto"
    if composition == "two_page_spread" and rng.random() < 0.70:
        stroke_scale = str(rng.choice(["fine", "medium"], p=[0.62, 0.38]))

    # Keep 2D curl & 3D page diversity rich without overly extreme 90deg flips too often
    page_3d = "auto"
    curl = "auto"
    if domain == "pure_negative":
        composition = str(rng.choice(["page_on_surround", "full_dense"], p=[0.7, 0.3]))
        marginalia = "off"
        bleed = "heavy" if (heavy_bleed_ratio > 0.0 and float(rng.random()) < max(0.45, heavy_bleed_ratio)) else "auto"
    else:
        marginalia = "on" if (marginalia_ratio > 0.0 and float(rng.random()) < marginalia_ratio) else "off"
        is_dig = (domain == "digital_notes") or (composition == "digital_screen")
        bleed = "heavy" if ((not is_dig) and heavy_bleed_ratio > 0.0 and float(rng.random()) < heavy_bleed_ratio) else "auto"

    return SynthConfig(
        seed=seed,
        size=512,
        domain=domain,
        composition=composition,
        stroke_scale=stroke_scale,
        bleed=bleed,
        curl=curl,
        page_3d=page_3d,
        texture_split=texture_split,
        exotic_split=exotic_split,
        return_baselines=True,
        marginalia=marginalia,
    )


class OrliSynthDataset(IterableDataset):
    """Infinite streaming full-page synthetic dataset with exact reading-order baselines."""

    def __init__(
        self,
        *,
        image_size: tuple[int, int] = (1920, 1440),
        hebrew_ratio: float = 0.70,
        pure_neg_ratio: float = 0.02,
        marginalia_ratio: float = 0.12,
        heavy_bleed_ratio: float = 0.30,
        return_ink_mask: bool = False,
        base_seed: int = 202601,
        num_points: int = DEFAULT_NUM_BASELINE_POINTS,
        max_lines: int = 160,
    ) -> None:
        super().__init__()
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.mask_size = (self.image_size[0] // 2, self.image_size[1] // 2)
        self.hebrew_ratio = float(hebrew_ratio)
        self.pure_neg_ratio = float(pure_neg_ratio)
        self.marginalia_ratio = float(marginalia_ratio)
        self.heavy_bleed_ratio = float(heavy_bleed_ratio)
        self.return_ink_mask = bool(return_ink_mask)
        self.base_seed = int(base_seed)
        self.num_points = int(num_points)
        self.max_lines = int(max_lines)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(self.base_seed + wid * 1000003)
        while True:
            cfg = sample_orli_synth_config(
                rng,
                hebrew_ratio=self.hebrew_ratio,
                pure_neg_ratio=self.pure_neg_ratio,
                marginalia_ratio=self.marginalia_ratio,
                heavy_bleed_ratio=self.heavy_bleed_ratio,
            )
            page = generate_full_page(cfg)
            bls_norm = page.get("baselines_norm", [])
            # Skip accidental empty non-negative pages (e.g. extreme occlusion)
            if cfg.domain != "pure_negative" and len(bls_norm) == 0:
                continue
            img_t = preprocess_image(page["raster"], self.image_size, dtype=torch.float32)
            targets = encode_baselines_to_targets(
                bls_norm, num_points=self.num_points, max_lines=self.max_lines
            )
            item: dict[str, Any] = {
                "image": img_t,
                "tokens": targets["tokens"],
                "curves": targets["curves"],
                "polylines": targets["polylines"],
            }
            if self.return_ink_mask:
                alpha_gt = page.get("alpha_gt")
                if alpha_gt is not None:
                    item["ink_alpha"] = preprocess_alpha_mask(alpha_gt, self.mask_size)
                else:
                    item["ink_alpha"] = torch.zeros((1, self.mask_size[0], self.mask_size[1]), dtype=torch.float32)
            yield item


# Fixed 12-page multi-script validation suite:
# 6 Hebrew pages (primary focus) + 5 Other-script pages + 1 Pure Negative page.
VAL_ORLI_SPECS: list[dict[str, Any]] = [
    # --- Hebrew (primary focus) ---
    {
        "id": "heb_ruled_curl",
        "label": "Hebrew · Ruled 2D Curl",
        "group": "hebrew",
        "cfg": dict(seed=8101, size=512, domain="hebrew_hand", composition="full_dense", ruling="ruled", curl="strong", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "heb_3d_arch",
        "label": "Hebrew · 3D Arch Surround",
        "group": "hebrew",
        "cfg": dict(seed=8102, size=512, domain="hebrew_hand", composition="page_on_surround", ruling="ruled_hanging", page_3d="arch", clutter="woven_fabric", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "heb_3d_roll",
        "label": "Hebrew · 3D Rolled Corner",
        "group": "hebrew",
        "cfg": dict(seed=8103, size=512, domain="hebrew_hand", composition="page_on_surround", ruling="grid", page_3d="rolled_corner", clutter="floral_desk", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "heb_spread_rtl",
        "label": "Hebrew · 2-Page RTL Spread",
        "group": "hebrew",
        "cfg": dict(seed=8104, size=512, domain="hebrew_hand", composition="two_page_spread", ruling="ruled", stroke_scale="fine", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "heb_faint_sparse",
        "label": "Hebrew · Faint Pencil Sparse",
        "group": "hebrew",
        "cfg": dict(seed=8105, size=512, domain="hebrew_hand", composition="sparse_partial", pen="faint_pencil", ruling="ruled", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "heb_printed_scan",
        "label": "Hebrew · Mixed Scan",
        "group": "hebrew",
        "cfg": dict(seed=8106, size=512, domain="hebrew_all", composition="full_dense", ruling="blank", degrade="crisp_scan", curl="off", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    # --- Other scripts (cross-script regression & transfer monitoring) ---
    {
        "id": "other_latin_curl",
        "label": "Latin · Handwritten Curl",
        "group": "other",
        "cfg": dict(seed=9203, size=512, domain="multiscript", composition="full_dense", ruling="ruled", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "other_cyrillic",
        "label": "Cyrillic · Tilted Page",
        "group": "other",
        "cfg": dict(seed=9216, size=512, domain="multiscript", composition="full_dense", ruling="grid", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "other_casia",
        "label": "Chinese · CASIA Online",
        "group": "other",
        "cfg": dict(seed=8203, size=512, domain="casia_online", composition="page_on_surround", ruling="blank", page_3d="flat_tilted", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "other_exotic",
        "label": "Exotic · Holdout Script",
        "group": "other",
        "cfg": dict(seed=8204, size=512, domain="exotic_scripts", composition="full_dense", ruling="shaded_bands", curl="mild", page_3d="off", exotic_split="holdout", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "other_math",
        "label": "Math · 2D Equations",
        "group": "other",
        "cfg": dict(seed=9200, size=512, domain="math_notes", composition="full_dense", ruling="grid", curl="off", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    # --- Pure negative ---
    {
        "id": "neg_blank_ruled",
        "label": "Pure Negative · Blank Page",
        "group": "pure_neg",
        "cfg": dict(seed=8301, size=512, domain="pure_negative", composition="page_on_surround", ruling="ruled", page_3d="flat_tilted", clutter="woven_fabric", texture_split="holdout", return_baselines=True),
    },
]

# Fixed 3-page holdout synthetic marginalia validation suite (tracked separately from the 12 core pages
# so core val_loss / F1 stay 100% apples-to-apples comparable across runs).
VAL_ORLI_MARGINALIA_SPECS: list[dict[str, Any]] = [
    {
        "id": "marg_heb_spread",
        "label": "Marginalia · Hebrew RTL Spread",
        "group": "marginalia",
        "cfg": dict(seed=7102, size=512, domain="hebrew_hand", composition="two_page_spread", ruling="ruled", stroke_scale="fine", curl="mild", page_3d="off", texture_split="holdout", marginalia="on", return_baselines=True),
    },
    {
        "id": "marg_heb_notes",
        "label": "Marginalia · Hebrew Notes & Margin",
        "group": "marginalia",
        "cfg": dict(seed=7106, size=512, domain="hebrew_hand", composition="two_page_spread", ruling="blank", stroke_scale="fine", curl="off", page_3d="off", texture_split="holdout", marginalia="on", return_baselines=True),
    },
    {
        "id": "marg_latin_ruled",
        "label": "Marginalia · Latin Ruled & Folio",
        "group": "marginalia",
        "cfg": dict(seed=7107, size=512, domain="multiscript", composition="full_dense", ruling="ruled", curl="mild", page_3d="off", texture_split="holdout", marginalia="on", return_baselines=True),
    },
]

# Fixed 3-page holdout synthetic bleed-through validation suite (tracked separately from the 12 core
# and 3 marginalia pages so core metrics stay 100% apples-to-apples comparable across runs).
VAL_ORLI_BLEED_SPECS: list[dict[str, Any]] = [
    {
        "id": "bleed_short_rtl_list",
        "label": "Bleed · Short RTL List + Same-Row Verso",
        "group": "bleed",
        "cfg": dict(seed=7305, size=512, domain="hebrew_hand", composition="full_dense", ruling="ruled_hard", bleed="heavy", curl="off", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "bleed_sparse_note",
        "label": "Bleed · Sparse Note + Verso & Footer",
        "group": "bleed",
        "cfg": dict(seed=7306, size=512, domain="hebrew_hand", composition="sparse_partial", ruling="ruled", bleed="heavy", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
    {
        "id": "bleed_pure_neg",
        "label": "Bleed · Pure Negative Verso Only",
        "group": "bleed",
        "cfg": dict(seed=7303, size=512, domain="pure_negative", composition="page_on_surround", ruling="ruled", bleed="heavy", curl="mild", page_3d="off", texture_split="holdout", return_baselines=True),
    },
]

REAL_ORLI_PROBES: list[dict[str, Any]] = [
    {"id": "real_0p1", "label": "Real · 0_p1.jpg (Hebrew)", "group": "real", "path": REAL_PAGE},
    {"id": "real_wild01", "label": "Real · Wild 01 (Hebrew)", "group": "real", "path": IN_THE_WILD_DIR / "01_332e3642_2_p1.jpg"},
    {"id": "real_wild06", "label": "Real · Wild 06 (Hist. Hebrew)", "group": "real", "path": IN_THE_WILD_DIR / "06_13f89fff_0_p7.jpg"},
    {"id": "real_wild04", "label": "Real · Wild 04 (Other Script)", "group": "real", "path": IN_THE_WILD_DIR / "04_8aab8bd3_3_p1.jpg"},
]


def _build_val_samples_from_specs(
    specs: list[dict[str, Any]],
    image_size: tuple[int, int] = (1920, 1440),
    num_points: int = DEFAULT_NUM_BASELINE_POINTS,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    mask_size = (int(image_size[0]) // 2, int(image_size[1]) // 2)
    for spec in specs:
        cfg = SynthConfig(**spec["cfg"])
        page = generate_full_page(cfg)
        im = page["raster"]
        bls_px = page.get("baselines_px", [])
        bls_norm = page.get("baselines_norm", [])
        targets = encode_baselines_to_targets(bls_norm, num_points=num_points)
        img_t = preprocess_image(im, image_size, dtype=torch.float32)
        alpha_gt = page.get("alpha_gt")
        ink_alpha_t = (
            preprocess_alpha_mask(alpha_gt, mask_size)
            if alpha_gt is not None
            else torch.zeros((1, mask_size[0], mask_size[1]), dtype=torch.float32)
        )
        gt_polylines_flat = (
            targets["polylines"][1:-1].clone()
            if targets["polylines"].shape[0] > 2
            else torch.zeros((0, baseline_polyline_dim(num_points)), dtype=torch.float32)
        )
        samples.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "group": spec["group"],
                "image_pil": im,
                "image": img_t,
                "ink_alpha": ink_alpha_t,  # [1, H/2, W/2] float32 in [0, 1]
                "tokens": targets["tokens"],
                "curves": targets["curves"],
                "polylines": targets["polylines"],
                "gt_polylines_flat": gt_polylines_flat,  # [G, 32]
                "baselines_px": bls_px,
                "baselines_norm": bls_norm,
                "width": im.width,
                "height": im.height,
                "reading_direction": page.get("reading_direction", "ltr"),
                "source": page["resolved"].get("source", ""),
            }
        )
    return samples


def build_orli_val_samples(
    image_size: tuple[int, int] = (1920, 1440),
    num_points: int = DEFAULT_NUM_BASELINE_POINTS,
) -> list[dict[str, Any]]:
    """Pre-generate the fixed 12-page multi-script validation suite in memory."""
    return _build_val_samples_from_specs(VAL_ORLI_SPECS, image_size=image_size, num_points=num_points)


def build_orli_marginalia_val_samples(
    image_size: tuple[int, int] = (1920, 1440),
    num_points: int = DEFAULT_NUM_BASELINE_POINTS,
) -> list[dict[str, Any]]:
    """Pre-generate the fixed 3-page synthetic marginalia holdout suite in memory."""
    return _build_val_samples_from_specs(VAL_ORLI_MARGINALIA_SPECS, image_size=image_size, num_points=num_points)


def build_orli_bleed_val_samples(
    image_size: tuple[int, int] = (1920, 1440),
    num_points: int = DEFAULT_NUM_BASELINE_POINTS,
) -> list[dict[str, Any]]:
    """Pre-generate the fixed 3-page synthetic thin-paper bleed-through holdout suite in memory."""
    return _build_val_samples_from_specs(VAL_ORLI_BLEED_SPECS, image_size=image_size, num_points=num_points)


def build_real_orli_probes() -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for p in REAL_ORLI_PROBES:
        fp = Path(p["path"])
        if not fp.is_file():
            continue
        im = Image.open(fp).convert("RGB")
        probes.append(
            {
                "id": p["id"],
                "label": p["label"],
                "group": "real",
                "image_pil": im,
                "width": im.width,
                "height": im.height,
                "path": str(fp),
            }
        )
    return probes


def _rainbow_rgb(t: float) -> tuple[int, int, int]:
    """Smooth perceptual reading-order palette: cyan -> emerald -> amber -> coral -> magenta."""
    stops = [
        (14, 165, 233),   # sky/cyan
        (16, 185, 129),   # emerald
        (245, 158, 11),   # amber
        (249, 115, 22),   # orange
        (225, 29, 72),    # rose/crimson
        (147, 51, 234),   # purple
    ]
    t = max(0.0, min(1.0, float(t)))
    pos = t * (len(stops) - 1)
    i = min(len(stops) - 2, int(math.floor(pos)))
    f = pos - i
    c0, c1 = stops[i], stops[i + 1]
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * f)),
        int(round(c0[1] + (c1[1] - c0[1]) * f)),
        int(round(c0[2] + (c1[2] - c0[2]) * f)),
    )


def render_orli_overlay(
    image: Image.Image,
    pred_px: list[list[list[float]]] | np.ndarray,
    *,
    gt_px: list[list[list[float]]] | None = None,
    max_side: int = 960,
) -> Image.Image:
    """Render GT (thin emerald) and Predicted (reading-order rainbow + order badges) overlays."""
    im = image.convert("RGB")
    ow, oh = im.size
    scale = min(1.0, float(max_side) / float(max(ow, oh)))
    rw = max(64, int(round(ow * scale)))
    rh = max(64, int(round(oh * scale)))
    if scale < 1.0:
        im = im.resize((rw, rh), Image.Resampling.LANCZOS)
    else:
        im = im.copy()

    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)

    # 1. Ground-truth baselines in crisp translucent emerald (drawn underneath preds)
    if gt_px:
        for pts in gt_px:
            if len(pts) < 2:
                continue
            xy = [(p[0] * scale, p[1] * scale) for p in pts]
            dr.line(xy, fill=(16, 185, 129, 185), width=max(2, int(round(2.5 * scale))))

    # 2. Reading-order path connecting consecutive predicted line midpoints
    pred_list = pred_px.tolist() if isinstance(pred_px, np.ndarray) else list(pred_px)
    n_pred = len(pred_list)
    mids: list[tuple[float, float]] = []
    for pts in pred_list:
        if len(pts) >= 2:
            mid = pts[len(pts) // 2]
            mids.append((mid[0] * scale, mid[1] * scale))
    if len(mids) >= 2:
        dr.line(mids, fill=(30, 41, 59, 110), width=max(1, int(round(1.5 * scale))))

    # 3. Predicted baselines colored by reading order with compact index badges
    lw = max(2, int(round(2.6 * scale)))
    for i, pts in enumerate(pred_list):
        if len(pts) < 2:
            continue
        t = i / float(max(1, n_pred - 1))
        r, g, b = _rainbow_rgb(t)
        xy = [(p[0] * scale, p[1] * scale) for p in pts]
        # Subtle dark halo so lines pop on bright white paper
        dr.line(xy, fill=(15, 23, 42, 130), width=lw + 2)
        dr.line(xy, fill=(r, g, b, 240), width=lw)
        # Start dot + index label
        sx, sy = xy[0]
        rad = max(3, int(round(3.5 * scale)))
        dr.ellipse((sx - rad, sy - rad, sx + rad, sy + rad), fill=(r, g, b, 255), outline=(255, 255, 255, 235))
        if n_pred <= 45 or i == 0 or i == n_pred - 1 or (i + 1) % 3 == 0:
            lbl = str(i + 1)
            bx = max(2, min(rw - 24, sx + 4))
            by = max(2, min(rh - 14, sy - 11))
            dr.rectangle((bx - 2, by - 1, bx + 6 * len(lbl) + 2, by + 11), fill=(15, 23, 42, 195))
            dr.text((bx, by), lbl, fill=(255, 255, 255, 255))

    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
