"""Stage 1 Full-Page Synthetic Data Generator (Strategy 2).

Wraps ``document_synth.synth.generate_full_page`` to produce whole-image training and
validation samples for ``InkRegionDetector``, specifically targeting:
- Single sheets on real-world surrounds (2D & 3D, with thumbs/fingers, floral/fabric, covers)
- Two-page open notebook spreads (both 2D and 3D) where BOTH pages are primary
- Secondary / non-primary decoy media (adjacent/underneath sheets, receipts, book
  pages with printed or handwritten text) placed strictly outside ``page_mask``
  so Stage 1 learns to mask out non-primary media carrying text
- Sparse/faint/micro ink on large sheets (testing high-recall localization)
- Full-bleed scans (100% primary page, zero hallucinated margins)
- Digital screenshots with frosted UI chrome bars
- Pure negatives (blank ruled pages, empty desks, stationery covers)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter
import torch
from torch.utils.data import IterableDataset

from document_synth.synth import (
    SynthConfig,
    _apply_finger_occluder,
    _load_printed_font,
    _sample_hebrew_line,
    _sample_latin_line,
    _smooth_noise,
    generate_full_page,
)

# Native aspect-ratio buckets (all divisible by 32, zero black-bar padding)
STAGE1_ASPECT_BUCKETS: list[tuple[int, int]] = [
    (640, 480),  # 4:3 portrait (smartphone page, matches 0_p1.jpg 3:4)
    (480, 640),  # 4:3 landscape (open two-page spreads, landscape shots)
    (576, 576),  # 1:1 square
]

# Fixed 24-scene Stage 1 validation suite covering all semantic & recall regimes
VAL_STAGE1_SPECS: list[dict[str, Any]] = [
    # --- 1. Single page on surround (2D + 3D + thumb + floral/fabric/cover) ---
    {"tag": "s1_surround_floral_thumb", "seed": 7101, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "floral_desk", "page_3d": "off", "force_thumb": True, "force_decoy": False},
    {"tag": "s1_surround_fabric_3d", "seed": 7102, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "multiscript", "clutter": "woven_fabric", "page_3d": "arch", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_surround_cover_3d", "seed": 7103, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "stationery_cover", "page_3d": "rolled_corner", "force_thumb": True, "force_decoy": False},
    {"tag": "s1_surround_tilted_3d", "seed": 7104, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "math_notes", "clutter": "woven_fabric", "page_3d": "flat_tilted", "force_thumb": False, "force_decoy": False},
    # --- 2. Secondary non-primary text media (decoy sheets underneath / beside primary page) ---
    {"tag": "s1_decoy_under_2d", "seed": 7201, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "woven_fabric", "page_3d": "off", "force_thumb": False, "force_decoy": True},
    {"tag": "s1_decoy_under_3d", "seed": 7202, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "multiscript", "clutter": "floral_desk", "page_3d": "flat_tilted", "force_thumb": False, "force_decoy": True},
    {"tag": "s1_decoy_arch_3d", "seed": 7203, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "hebrew_all", "clutter": "woven_fabric", "page_3d": "arch", "force_thumb": True, "force_decoy": True},
    {"tag": "s1_decoy_sparse", "seed": 7204, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "casia_online", "clutter": "floral_desk", "page_3d": "off", "force_thumb": False, "force_decoy": True},
    {"tag": "s1_decoy_spread", "seed": 7205, "h": 480, "w": 640, "composition": "two_page_spread", "domain": "hebrew_hand", "clutter": "woven_fabric", "page_3d": "unfolded_fold", "force_thumb": False, "force_decoy": True},
    {"tag": "s1_decoy_cover", "seed": 7206, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "hebrew_hand", "clutter": "stationery_cover", "page_3d": "crumpled_wave", "force_thumb": False, "force_decoy": True},
    # --- 3. Two-page open notebook spreads (2D + 3D, both pages primary) ---
    {"tag": "s1_spread_2d_heb", "seed": 7301, "h": 480, "w": 640, "composition": "two_page_spread", "domain": "hebrew_hand", "clutter": "woven_fabric", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_spread_3d_fold", "seed": 7302, "h": 480, "w": 640, "composition": "two_page_spread", "domain": "multiscript", "clutter": "woven_fabric", "page_3d": "unfolded_fold", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_spread_3d_arch", "seed": 7303, "h": 480, "w": 640, "composition": "two_page_spread", "domain": "math_notes", "clutter": "floral_desk", "page_3d": "arch", "force_thumb": True, "force_decoy": False},
    {"tag": "s1_spread_casia", "seed": 7304, "h": 480, "w": 640, "composition": "two_page_spread", "domain": "casia_online", "clutter": "binder_stacked", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    # --- 4. Sparse / faint pencil / micro text (critical high-recall stress tests!) ---
    {"tag": "s1_faint_pencil", "seed": 7401, "h": 640, "w": 480, "composition": "sparse_partial", "domain": "hebrew_hand", "pen": "faint_pencil", "ruling": "ruled", "clutter": "off", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_micro_ledger", "seed": 7402, "h": 640, "w": 480, "composition": "full_dense", "domain": "multiscript", "stroke_scale": "micro", "ruling": "printed_table", "clutter": "off", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_sparse_grid", "seed": 7403, "h": 640, "w": 480, "composition": "sparse_partial", "domain": "math_notes", "ruling": "dense_grid", "clutter": "woven_fabric", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_sparse_sticky", "seed": 7404, "h": 576, "w": 576, "composition": "sparse_partial", "domain": "hebrew_hand", "ruling": "blank", "clutter": "stains_creases", "page_3d": "flat_tilted", "force_thumb": False, "force_decoy": True},
    # --- 5. Full-bleed scans (100% primary page, must NOT hallucinate margins) ---
    {"tag": "s1_fullbleed_heb", "seed": 7501, "h": 640, "w": 480, "composition": "full_dense", "domain": "hebrew_hand", "ruling": "ruled_hard", "clutter": "off", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_fullbleed_math", "seed": 7502, "h": 576, "w": 576, "composition": "full_dense", "domain": "math_notes", "ruling": "grid", "clutter": "printed_furniture", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_fullbleed_exotic", "seed": 7503, "h": 640, "w": 480, "composition": "full_dense", "domain": "exotic_scripts", "ruling": "shaded_bands", "clutter": "off", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    # --- 6. Digital screenshots with UI chrome ---
    {"tag": "s1_digital_ui_1", "seed": 7601, "h": 640, "w": 480, "composition": "digital_screen", "domain": "digital_notes", "clutter": "ui_chrome", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    {"tag": "s1_digital_ui_2", "seed": 7602, "h": 640, "w": 480, "composition": "digital_screen", "domain": "digital_notes", "clutter": "ui_chrome", "page_3d": "off", "force_thumb": False, "force_decoy": False},
    # --- 7. Pure negatives (blank ruled sheet / desk / cover) ---
    {"tag": "s1_pure_neg_blank", "seed": 7701, "h": 640, "w": 480, "composition": "page_on_surround", "domain": "pure_negative", "ruling": "dense_grid", "clutter": "stationery_cover", "page_3d": "flat_tilted", "force_thumb": False, "force_decoy": True},
]


def compute_ink_region_target(
    alpha_gt: np.ndarray,
    page_mask: np.ndarray,
    ink_thresh: float = 0.18,
    radius_frac: float = 0.024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Stage 1 ground-truth dilated ink-region mask and core ink mask.

    ``ink_region_gt = dilate(alpha_gt > ink_thresh, r_px) * (page_mask > 0.5)``
    """
    H, W = alpha_gt.shape[:2]
    pm = page_mask > 0.5
    ink_core = (alpha_gt > float(ink_thresh)) & pm
    if not ink_core.any():
        z = np.zeros((H, W), dtype=np.float32)
        return z, z
    r_px = max(10.0, float(radius_frac) * float(max(H, W)))
    dist = distance_transform_edt(~ink_core)
    ink_region = ((dist <= r_px) & pm).astype(np.float32)
    return ink_region, ink_core.astype(np.float32)


def _render_decoy_sheet_patch(
    rng: np.random.Generator,
    sh: int,
    sw: int,
) -> np.ndarray:
    """Render a realistic secondary paper/book/receipt sheet carrying decoy text."""
    # Pick distinct paper tone (newsprint, warm cream, lined notebook, sticky pastel, book page)
    tones = [
        (232, 224, 206),  # warm book page
        (244, 244, 240),  # crisp receipt / office sheet
        (218, 224, 228),  # cool gray-blue pad
        (245, 236, 178),  # yellow sticky note
        (238, 212, 218),  # pastel pink card
        (214, 204, 186),  # vintage paper
    ]
    base = np.array(tones[int(rng.integers(0, len(tones)))], dtype=np.float32)
    shade = 0.86 + 0.14 * _smooth_noise(rng, sh, sw, scale=max(16.0, min(sh, sw) * 0.25))
    arr = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Optional faint rulings or table grid
    ruling_kind = str(rng.choice(["ruled", "grid", "printed_book", "receipt"], p=[0.35, 0.20, 0.30, 0.15]))
    line_step = int(rng.integers(14, 26))
    if ruling_kind in ("ruled", "grid"):
        rc = (165, 182, 204) if rng.random() < 0.6 else (188, 182, 172)
        for y in range(line_step, sh, line_step):
            draw.line([(0, y), (sw, y)], fill=rc, width=1)
        if ruling_kind == "grid":
            for x in range(line_step, sw, line_step):
                draw.line([(x, 0), (x, sh)], fill=rc, width=1)

    # Render decoy text (printed or cursive-looking) in Latin/Hebrew/digits
    font_px = max(10, int(round(line_step * float(rng.uniform(0.62, 0.85)))))
    lang = str(rng.choice(["latin", "hebrew"]))
    font = _load_printed_font(rng, font_px, lang=lang)
    ink_cols = [
        (38, 40, 46),
        (28, 44, 96),
        (55, 58, 62),
        (82, 34, 34),
    ]
    ink_c = ink_cols[int(rng.integers(0, len(ink_cols)))]
    latin_words = [
        "Chapter", "Section", "Notes", "Summary", "Invoice", "Total", "Date",
        "Page", "Draft", "Review", "Table", "Figure", "Reference", "Appendix",
        "2025", "14.50", "Item", "Order", "Memo", "Agenda", "List", "Receipt",
    ]
    y = int(rng.integers(6, max(8, line_step)))
    while y < sh - 8:
        if lang == "hebrew":
            txt = _sample_hebrew_line(rng, target_chars=max(10, sw // max(7, font_px // 2)))
        else:
            txt = _sample_latin_line(rng, latin_words, target_chars=max(10, sw // max(6, font_px // 2)))
        x0 = int(rng.integers(6, max(10, min(28, sw // 5))))
        if font is not None:
            draw.text((x0, y), txt, font=font, fill=ink_c)
        else:
            draw.text((x0, y), txt, fill=ink_c)
        y += line_step

    # Thin outer sheet border edge
    draw.rectangle([0, 0, sw - 1, sh - 1], outline=(135, 130, 122), width=1)
    return np.asarray(img, dtype=np.uint8)


def inject_secondary_decoy_media(
    rng: np.random.Generator,
    rgb_u8: np.ndarray,
    page_mask: np.ndarray,
    max_decoys: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite 1-2 secondary text-bearing media items strictly in ``page_mask < 0.5``.

    Places rotated/clipped sheets/cards/receipts underneath the primary page's drop
    shadow so Stage 1 learns to suppress text on non-primary desk clutter while
    retaining primary single pages and open two-page spreads.
    """
    H, W = rgb_u8.shape[:2]
    off_mask = page_mask < 0.5
    off_frac = float(off_mask.mean())
    decoy_mask = np.zeros((H, W), dtype=np.float32)
    if off_frac < 0.06:
        return rgb_u8, decoy_mask

    # Find which sides have substantial off-page area
    sides: list[tuple[str, float]] = [
        ("top", float(off_mask[: max(1, H // 4), :].mean())),
        ("bottom", float(off_mask[H - max(1, H // 4) :, :].mean())),
        ("left", float(off_mask[:, : max(1, W // 4)].mean())),
        ("right", float(off_mask[:, W - max(1, W // 4) :].mean())),
    ]
    valid_sides = [s for s, frac in sides if frac > 0.18]
    if not valid_sides:
        return rgb_u8, decoy_mask

    out = rgb_u8.astype(np.float32)
    n_decoys = int(rng.integers(1, min(max_decoys, len(valid_sides)) + 1))
    rng.shuffle(valid_sides)
    chosen_sides = valid_sides[:n_decoys]

    # Distance from primary page edge for realistic cast drop-shadow onto underlying decoy sheet
    dist_from_page = distance_transform_edt(off_mask).astype(np.float32)
    page_cast_shadow = np.clip(1.0 - 0.42 * np.exp(-dist_from_page / float(rng.uniform(8.0, 18.0))), 0.50, 1.0)

    for side in chosen_sides:
        sh = int(rng.uniform(0.28, 0.58) * H)
        sw = int(rng.uniform(0.28, 0.58) * W)
        sheet = _render_decoy_sheet_patch(rng, sh, sw)

        # Mild out-of-focus / lower ambient brightness (sits beneath/beside primary sheet)
        if rng.random() < 0.65:
            sig = float(rng.uniform(0.5, 1.4))
            sheet = np.stack([gaussian_filter(sheet[:, :, c].astype(np.float32), sigma=sig) for c in range(3)], axis=-1)
            sheet = np.clip(sheet, 0, 255).astype(np.uint8)

        dim_factor = float(rng.uniform(0.76, 0.96))
        sheet_rgba = Image.fromarray(sheet, mode="RGB").convert("RGBA")
        ang = float(rng.uniform(-28.0, 28.0))
        if abs(ang) < 4.0:
            ang = 7.0 if rng.random() < 0.5 else -7.0
        rot = sheet_rgba.rotate(ang, resample=Image.Resampling.BILINEAR, expand=True)
        rw, rh = rot.size

        # Anchor decoy near the selected border so it peeks from under the primary page or sits on the edge
        if side == "left":
            x0 = int(rng.uniform(-rw * 0.55, max(1, W * 0.12 - rw * 0.35)))
            y0 = int(rng.uniform(-rh * 0.25, H - rh * 0.55))
        elif side == "right":
            x0 = int(rng.uniform(W * 0.85 - rw * 0.55, W - rw * 0.25))
            y0 = int(rng.uniform(-rh * 0.25, H - rh * 0.55))
        elif side == "top":
            x0 = int(rng.uniform(-rw * 0.20, W - rw * 0.55))
            y0 = int(rng.uniform(-rh * 0.60, max(1, H * 0.14 - rh * 0.35)))
        else:  # bottom
            x0 = int(rng.uniform(-rw * 0.20, W - rw * 0.55))
            y0 = int(rng.uniform(H * 0.84 - rh * 0.55, H - rh * 0.25))

        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        canvas.paste(rot, (x0, y0), rot)
        c_arr = np.asarray(canvas, dtype=np.float32)
        d_alpha = (c_arr[:, :, 3] / 255.0) * off_mask.astype(np.float32)
        if float(d_alpha.sum()) < 200.0:
            continue

        d_rgb = c_arr[:, :, :3] * dim_factor * page_cast_shadow[:, :, None]
        out = out * (1.0 - d_alpha[:, :, None]) + d_rgb * d_alpha[:, :, None]
        decoy_mask = np.maximum(decoy_mask, (d_alpha > 0.45).astype(np.float32))

    return np.clip(np.round(out), 0, 255).astype(np.uint8), decoy_mask


def _maybe_inject_thumb(
    rng: np.random.Generator,
    rgb_u8: np.ndarray,
    alpha_gt: np.ndarray,
    page_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlay a realistic thumb/finger gripping an actual edge/corner of the primary page."""
    H, W = rgb_u8.shape[:2]
    ys, xs = np.where(page_mask > 0.5)
    if ys.size < 400:
        R_lin = np.power(np.clip(rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0), 2.2)
        dist_dummy = np.zeros_like(alpha_gt, dtype=np.float32)
        R_out, a_out, _, fmask = _apply_finger_occluder(
            rng, R_lin, alpha_gt, dist_dummy, pad=0, return_mask=True
        )
        rgb_out = np.clip(np.round(np.power(np.clip(R_out, 0.0, 1.0), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
        return rgb_out, a_out, page_mask * (1.0 - fmask)

    py0, py1 = int(ys.min()), int(ys.max())
    px0, px1 = int(xs.min()), int(xs.max())
    pw, ph = max(32, px1 - px0), max(32, py1 - py0)
    side = str(rng.choice(["bot_left", "bot_right", "left_mid", "right_mid"], p=[0.35, 0.35, 0.15, 0.15]))
    if side == "bot_left":
        cx = px0 + float(rng.uniform(0.02, 0.28)) * pw
        cy = py1 + float(rng.uniform(-0.04, 0.05)) * ph
        ang = float(rng.uniform(-0.55, 0.25))
    elif side == "bot_right":
        cx = px0 + float(rng.uniform(0.72, 0.98)) * pw
        cy = py1 + float(rng.uniform(-0.04, 0.05)) * ph
        ang = float(rng.uniform(-0.25, 0.55))
    elif side == "left_mid":
        cx = px0 + float(rng.uniform(-0.04, 0.05)) * pw
        cy = py0 + float(rng.uniform(0.25, 0.85)) * ph
        ang = float(rng.uniform(-0.35, 0.35))
    else:
        cx = px1 + float(rng.uniform(-0.05, 0.04)) * pw
        cy = py0 + float(rng.uniform(0.25, 0.85)) * ph
        ang = float(rng.uniform(-0.35, 0.35))

    rx = float(rng.uniform(0.08, 0.16)) * min(H, W)
    ry = float(rng.uniform(0.05, 0.10)) * min(H, W)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
    dy = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
    ell = np.hypot(dx / max(rx, 8.0), dy / max(ry, 8.0))
    finger_mask = np.clip((1.0 - ell) * 14.0, 0.0, 1.0)
    shadow = 1.0 - 0.42 * np.exp(-np.maximum(ell - 0.95, 0.0) / 0.25) * (ell >= 0.95)

    R_lin = np.power(np.clip(rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0), 2.2) * shadow[:, :, None]
    skin_pal = [
        np.array([0.76, 0.61, 0.50], dtype=np.float32),
        np.array([0.62, 0.46, 0.36], dtype=np.float32),
        np.array([0.84, 0.70, 0.60], dtype=np.float32),
    ]
    skin = skin_pal[int(rng.integers(0, len(skin_pal)))]
    shade = np.clip(1.0 - 0.32 * ell**2 + 0.03 * _smooth_noise(rng, H, W, scale=12.0), 0.45, 1.05)
    skin_lin = np.power(np.clip(skin[None, None, :] * shade[:, :, None], 0.05, 0.96), 2.2)

    R_out = R_lin * (1.0 - finger_mask[:, :, None]) + skin_lin * finger_mask[:, :, None]
    fbin = (finger_mask > 0.35).astype(np.float32)
    rgb_out = np.clip(np.round(np.power(np.clip(R_out, 0.0, 1.0), 1.0 / 2.2) * 255.0), 0, 255).astype(np.uint8)
    return rgb_out, alpha_gt * (1.0 - fbin), page_mask * (1.0 - fbin)


def _resize_stage1_sample(
    rgb_u8: np.ndarray,
    ink_region: np.ndarray,
    ink_core: np.ndarray,
    page_mask: np.ndarray,
    decoy_mask: np.ndarray,
    target_h: int,
    target_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H, W = rgb_u8.shape[:2]
    if (H, W) == (target_h, target_w):
        return rgb_u8, ink_region, ink_core, page_mask, decoy_mask

    rgb_r = np.asarray(
        Image.fromarray(rgb_u8).resize((target_w, target_h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    def _res_mask(m: np.ndarray, thresh: float = 0.25) -> np.ndarray:
        im = Image.fromarray(np.clip(np.round(m * 255.0), 0, 255).astype(np.uint8))
        arr = np.asarray(im.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return (arr >= thresh).astype(np.float32)

    pm_r = _res_mask(page_mask, 0.50)
    reg_r = _res_mask(ink_region, 0.35) * pm_r
    core_r = _res_mask(ink_core, 0.15) * pm_r
    dec_r = _res_mask(decoy_mask, 0.45) * (1.0 - pm_r)
    return rgb_r, reg_r, core_r, pm_r, dec_r


def generate_stage1_sample(
    seed: int,
    target_h: int = 640,
    target_w: int = 480,
    texture_split: str = "train",
    exotic_split: str = "train",
    composition: str | None = None,
    domain: str = "mixed",
    clutter: str = "auto",
    page_3d: str = "auto",
    pen: str = "auto",
    ruling: str = "auto",
    stroke_scale: str = "auto",
    force_thumb: bool | None = None,
    force_decoy: bool | None = None,
    allow_rot90: bool = True,
) -> dict[str, Any]:
    """Generate one full-page Stage 1 training/validation sample."""
    rng = np.random.default_rng(int(seed))

    if composition is None:
        if target_w > target_h:
            # Landscape bucket: favor two-page spreads and landscape surround shots
            comp = str(
                rng.choice(
                    ["two_page_spread", "page_on_surround", "sparse_partial", "full_dense"],
                    p=[0.42, 0.28, 0.16, 0.14],
                )
            )
        else:
            comp = str(
                rng.choice(
                    ["page_on_surround", "sparse_partial", "full_dense", "two_page_spread", "digital_screen"],
                    p=[0.36, 0.20, 0.20, 0.12, 0.12],
                )
            )
    else:
        comp = composition

    # Native generation resolution slightly larger than network size for crisp anti-aliased strokes
    gen_scale = 1.25 if max(target_h, target_w) <= 640 else 1.0
    gen_h = int(round(target_h * gen_scale / 32.0)) * 32
    gen_w = int(round(target_w * gen_scale / 32.0)) * 32
    gen_h = max(448, min(960, gen_h))
    gen_w = max(448, min(960, gen_w))

    # Boost 3D rate slightly on two-page spreads & surround scenes so Stage 1 sees realistic 3D desks
    p3d_cfg = page_3d
    if p3d_cfg == "auto" and comp == "two_page_spread" and rng.random() < 0.35:
        p3d_cfg = str(rng.choice(["unfolded_fold", "arch", "flat_tilted"]))

    cfg = SynthConfig(
        size=384,
        domain=domain,
        pen=pen,
        ruling=ruling,
        stroke_scale=stroke_scale,
        bleed="auto",
        curl="auto",
        clutter=clutter,
        annotations="auto",
        degrade="auto",
        composition=comp,
        texture_split=texture_split,
        exotic_split=exotic_split,
        hard_shadows=True,
        page_3d=p3d_cfg,
        bg_depth="auto",
        seed=int(seed),
    )

    page = generate_full_page(cfg, page_w=gen_w, page_h=gen_h)
    rgb_u8 = np.asarray(page["raster"], dtype=np.uint8)
    alpha_gt = np.asarray(page["alpha_gt"], dtype=np.float32)
    page_mask = np.asarray(page["page_mask"], dtype=np.float32)
    decoy_mask = np.zeros_like(page_mask, dtype=np.float32)

    # Inject secondary decoy-text media strictly in off-page background
    off_frac = float((page_mask < 0.5).mean())
    do_decoy = force_decoy if force_decoy is not None else (
        off_frac > 0.08 and comp != "digital_screen" and (rng.random() < 0.45)
    )
    if do_decoy and off_frac > 0.06:
        rgb_u8, decoy_mask = inject_secondary_decoy_media(rng, rgb_u8, page_mask, max_decoys=2)

    # Optional co-occurring thumb/finger holding a physical page edge
    do_thumb = force_thumb if force_thumb is not None else (
        comp != "digital_screen" and (rng.random() < 0.22)
    )
    if do_thumb:
        rgb_u8, alpha_gt, page_mask = _maybe_inject_thumb(rng, rgb_u8, alpha_gt, page_mask)

    # Compute dilated primary ink-region target before resizing
    ink_region_gt, ink_core_gt = compute_ink_region_target(alpha_gt, page_mask)

    # Optional 180° flip (or 90°/270° when square) for orientation invariance
    if allow_rot90:
        if target_h == target_w:
            k_rot = int(rng.integers(0, 4))
        else:
            k_rot = 2 if rng.random() < 0.18 else 0
        if k_rot > 0:
            rgb_u8 = np.ascontiguousarray(np.rot90(rgb_u8, k_rot))
            ink_region_gt = np.ascontiguousarray(np.rot90(ink_region_gt, k_rot))
            ink_core_gt = np.ascontiguousarray(np.rot90(ink_core_gt, k_rot))
            page_mask = np.ascontiguousarray(np.rot90(page_mask, k_rot))
            decoy_mask = np.ascontiguousarray(np.rot90(decoy_mask, k_rot))

    # Resize to exact batch canvas (target_h, target_w)
    rgb_r, reg_r, core_r, pm_r, dec_r = _resize_stage1_sample(
        rgb_u8, ink_region_gt, ink_core_gt, page_mask, decoy_mask, target_h, target_w
    )

    return {
        "rgb_u8": rgb_r,
        "rgb": torch.from_numpy(rgb_r.astype(np.float32) / 255.0).permute(2, 0, 1),
        "ink_region": torch.from_numpy(reg_r[None, :, :].astype(np.float32)),
        "ink_core": torch.from_numpy(core_r[None, :, :].astype(np.float32)),
        "page_mask": torch.from_numpy(pm_r[None, :, :].astype(np.float32)),
        "decoy_mask": torch.from_numpy(dec_r[None, :, :].astype(np.float32)),
        "meta": {
            "composition": comp,
            "domain": page["resolved"]["domain"],
            "page_3d": page["resolved"]["page_3d"],
            "has_decoy": bool(dec_r.sum() > 64),
            "ink_region_pct": round(float(reg_r.mean()) * 100.0, 2),
            "page_pct": round(float(pm_r.mean()) * 100.0, 2),
        },
    }


def build_stage1_val_samples(
    specs: list[dict[str, Any]] | None = None,
    texture_split: str = "holdout",
    exotic_split: str = "holdout",
) -> list[dict[str, Any]]:
    """Build deterministic fixed validation suite for Stage 1."""
    use_specs = specs if specs is not None else VAL_STAGE1_SPECS
    out = []
    for sp in use_specs:
        sample = generate_stage1_sample(
            seed=int(sp["seed"]),
            target_h=int(sp.get("h", 640)),
            target_w=int(sp.get("w", 480)),
            texture_split=texture_split,
            exotic_split=exotic_split,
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
        sample["tag"] = str(sp.get("tag", f"val_{sp['seed']}"))
        out.append(sample)
    return out


class Stage1BatchDataset(IterableDataset):
    """Online multi-worker IterableDataset yielding aspect-matched batches (zero black-bar padding)."""

    def __init__(
        self,
        batch_size: int = 4,
        base_seed: int = 1000,
        texture_split: str = "train",
        exotic_split: str = "train",
        aspect_buckets: list[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.batch_size = int(batch_size)
        self.base_seed = int(base_seed)
        self.texture_split = str(texture_split)
        self.exotic_split = str(exotic_split)
        self.aspect_buckets = list(aspect_buckets or STAGE1_ASPECT_BUCKETS)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        n_workers = info.num_workers if info is not None else 1
        step_idx = 0
        while True:
            b_seed = self.base_seed + step_idx * n_workers + wid
            rng_b = np.random.default_rng(b_seed * 9973 + 17)
            th, tw = self.aspect_buckets[int(rng_b.integers(0, len(self.aspect_buckets)))]

            items = []
            for j in range(self.batch_size):
                s_seed = b_seed * 131 + j * 19 + 7
                items.append(
                    generate_stage1_sample(
                        seed=s_seed,
                        target_h=th,
                        target_w=tw,
                        texture_split=self.texture_split,
                        exotic_split=self.exotic_split,
                        allow_rot90=True,
                    )
                )

            yield {
                "rgb": torch.stack([it["rgb"] for it in items], dim=0),
                "ink_region": torch.stack([it["ink_region"] for it in items], dim=0),
                "ink_core": torch.stack([it["ink_core"] for it in items], dim=0),
                "page_mask": torch.stack([it["page_mask"] for it in items], dim=0),
                "decoy_mask": torch.stack([it["decoy_mask"] for it in items], dim=0),
            }
            step_idx += 1
