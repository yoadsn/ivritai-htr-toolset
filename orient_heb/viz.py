"""Spatially-mappable visual debug snapshots for Orient Heb training monitoring.

Renders only physically meaningful, spatially aligned module outputs:
  1. ``alpha_overlay.jpg`` — predicted α_ink mask overlaid on input RGB + 2nd–98th pct ink bbox
  2. ``alpha_err.jpg``     — TP (green) / FP leaked ruling-bleed (red) / FN missed ink (blue) vs α_gt
  3. ``margins.jpg``       — morphologically opened α_ink inside ink bbox + 5th/95th pct row & col profiles
  4. ``crops_overlay.jpg`` — all K=12 crop boxes (6 INT / 4 EDGE / 2 FB) drawn on page, weighted by MIL w_k
  5. ``crops_strip.jpg``   — 2×6 contact sheet of the K=12 native ΔI_RGB crops + MIL attention weight bars
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from orient_heb.model import (
    CW_DEGREES,
    DEFAULT_CHAR_THRESHOLD,
    HEBREW_CHAR_VOCAB,
    DirectionalMarginEncoder,
    OrientHebModel,
    _crop_and_resize_grid_sample,
    apply_cw_rotation_tensor,
    clean_ink_mask,
    extract_crop_char_targets,
)


def _rgb01_to_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def _resize_mask_np(mask_2d: np.ndarray, h: int, w: int) -> np.ndarray:
    if mask_2d.shape == (h, w):
        return mask_2d
    pil = Image.fromarray(np.clip(np.round(mask_2d * 255.0), 0, 255).astype(np.uint8), mode="L")
    pil = pil.resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _render_alpha_overlay(
    rgb_u8: np.ndarray,
    alpha_pred: np.ndarray,
    box_norm: list[float],
    *,
    out_side: int = 448,
) -> Image.Image:
    im = Image.fromarray(rgb_u8, mode="RGB").resize((out_side, out_side), Image.Resampling.BILINEAR)
    base = np.asarray(im, dtype=np.float32)
    a = _resize_mask_np(alpha_pred, out_side, out_side)
    tint = np.array([14.0, 165.0, 233.0], dtype=np.float32)[None, None, :]  # sky-500 cyan
    mix = np.clip(a * 0.78, 0.0, 0.78)[:, :, None]
    out = base * (1.0 - 0.14 * (1.0 - a[:, :, None])) * (1.0 - mix) + tint * mix
    pil = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    # Draw 2nd–98th percentile ink bounding box in amber
    dr = ImageDraw.Draw(pil)
    x0, y0, x1, y1 = [int(round(v * (out_side - 1))) for v in box_norm]
    dr.rectangle([x0, y0, x1, y1], outline=(245, 158, 11), width=3)
    dr.rectangle([x0, max(0, y0 - 15), min(out_side - 1, x0 + 82), y0], fill=(245, 158, 11))
    dr.text((x0 + 4, max(1, y0 - 13)), "ink bbox", fill=(15, 23, 42))
    return pil


def _render_alpha_error(
    rgb_u8: np.ndarray,
    alpha_pred: np.ndarray,
    alpha_gt: np.ndarray | None,
    *,
    out_side: int = 448,
) -> Image.Image:
    if alpha_gt is None:
        # Real monitor-only image (no pixel α_gt): show clean inverted α_ink on white paper
        a = _resize_mask_np(alpha_pred, out_side, out_side)
        inv = np.clip(np.round((1.0 - a) * 255.0), 0, 255).astype(np.uint8)
        pil = Image.fromarray(inv, mode="L").convert("RGB")
        dr = ImageDraw.Draw(pil)
        dr.rectangle([6, 6, 240, 24], fill=(15, 23, 42))
        dr.text((11, 9), "Real monitor probe · pure α_ink", fill=(248, 250, 252))
        return pil
    im = Image.fromarray(rgb_u8, mode="RGB").resize((out_side, out_side), Image.Resampling.BILINEAR)
    # Dimmed neutral paper background so TP/FP/FN pop clearly
    base = np.asarray(im, dtype=np.float32) * 0.48 + 115.0 * 0.52
    p = _resize_mask_np(alpha_pred, out_side, out_side) >= 0.45
    g = _resize_mask_np(alpha_gt, out_side, out_side) >= 0.25

    tp = p & g
    fp = p & (~g)
    fn = (~p) & g

    out = base.copy()
    out[tp] = out[tp] * 0.20 + np.array([16.0, 185.0, 129.0]) * 0.80   # emerald TP
    out[fp] = out[fp] * 0.15 + np.array([239, 68, 68]) * 0.85          # red FP (ruling/bleed)
    out[fn] = out[fn] * 0.15 + np.array([59.0, 130.0, 246.0]) * 0.85   # blue FN (missed ink)
    pil = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    dr = ImageDraw.Draw(pil)
    dr.rectangle([6, 6, 224, 24], fill=(15, 23, 42))
    dr.text((11, 9), "TP:green  FP:red  FN:blue", fill=(248, 250, 252))
    return pil


def _render_margins_view(
    alpha_prob_t: torch.Tensor,
    box_norm_t: torch.Tensor,
    *,
    grid_size: int = 128,
) -> Image.Image:
    """Visualize the exact opened α_ink ink-bbox grid + 5th/95th pct row & col profiles."""
    with torch.no_grad():
        a_clean = clean_ink_mask(alpha_prob_t.detach(), thresh=0.30)
        canon = _crop_and_resize_grid_sample(a_clean, box_norm_t, grid_size, grid_size)[0, 0]  # [G, G]
        row_prof = DirectionalMarginEncoder._axis_profile(canon.unsqueeze(0))[0].cpu().numpy()  # [4, G]
        col_prof = DirectionalMarginEncoder._axis_profile(canon.transpose(0, 1).unsqueeze(0))[0].cpu().numpy()  # [4, G]
        grid_np = canon.cpu().numpy()

    # Canvas: 312x312 ink-bbox image + 76px right strip (row density) + 76px top strip (col density)
    img_sz = 312
    bar_sz = 72
    pad = 12
    W = pad + img_sz + 8 + bar_sz + pad
    H = pad + bar_sz + 8 + img_sz + pad
    canvas = Image.new("RGB", (W, H), (248, 250, 252))
    dr = ImageDraw.Draw(canvas)

    ox = pad
    oy = pad + bar_sz + 8

    # Render cleaned α_ink inside ink bbox as crisp dark-ink-on-paper
    inv = np.clip(np.round((1.0 - grid_np) * 245.0 + 10.0), 0, 255).astype(np.uint8)
    ink_pil = Image.fromarray(inv, mode="L").resize((img_sz, img_sz), Image.Resampling.BILINEAR).convert("RGB")
    canvas.paste(ink_pil, (ox, oy))
    dr.rectangle([ox, oy, ox + img_sz - 1, oy + img_sz - 1], outline=(148, 163, 184), width=1)

    # Overlay row 5th-pct (emerald = left edge) & 95th-pct (orange = right edge) directly on ink bbox
    row_mean, _, row_q05, row_q95 = row_prof
    col_mean, _, col_q05, col_q95 = col_prof
    scale_g = float(img_sz - 1) / float(max(grid_size - 1, 1))
    r_max = max(float(row_mean.max()), 1e-4)
    c_max = max(float(col_mean.max()), 1e-4)

    for i in range(grid_size):
        py = int(round(oy + i * scale_g))
        # Right-side row density bar
        bw = int(round((float(row_mean[i]) / r_max) * (bar_sz - 6)))
        if bw > 0:
            dr.line([(ox + img_sz + 8, py), (ox + img_sz + 8 + bw, py)], fill=(14, 165, 233), width=2)
        # Left/Right 5th & 95th margin dots where row has ink
        if float(row_mean[i]) > 0.015:
            x_l = int(round(ox + float(row_q05[i]) * (img_sz - 1)))
            x_r = int(round(ox + float(row_q95[i]) * (img_sz - 1)))
            dr.ellipse([x_l - 2, py - 2, x_l + 2, py + 2], fill=(16, 185, 129))
            dr.ellipse([x_r - 2, py - 2, x_r + 2, py + 2], fill=(234, 88, 12))

    for j in range(grid_size):
        px = int(round(ox + j * scale_g))
        # Top column density bar
        bh = int(round((float(col_mean[j]) / c_max) * (bar_sz - 16)))
        if bh > 0:
            dr.line([(px, oy - 8), (px, oy - 8 - bh)], fill=(124, 58, 237), width=2)
        # Top/Bottom 5th & 95th dots where col has ink (subtle cyan/violet)
        if float(col_mean[j]) > 0.015:
            y_t = int(round(oy + float(col_q05[j]) * (img_sz - 1)))
            y_b = int(round(oy + float(col_q95[j]) * (img_sz - 1)))
            dr.point((px, y_t), fill=(37, 99, 235))
            dr.point((px, y_b), fill=(168, 85, 247))

    dr.text((ox + 2, pad), "Col ink density (top) · Row density (right) · q05=green  q95=orange", fill=(51, 65, 85))
    return canvas


def _crop_role_label(idx: int, n_int: int, n_edge: int, *, multiscale: bool = False) -> tuple[str, tuple[int, int, int]]:
    if multiscale:
        if idx < 2:
            return f"MAC {idx + 1}", (124, 58, 237)   # violet (macro / zoomed-out)
        if idx < 6:
            return f"MED {idx - 1}", (37, 99, 235)    # blue (medium / multi-word)
        if idx < 11:
            return f"FINE {idx - 5}", (13, 148, 136)  # teal (fine / glyph detail)
        return f"FB {idx - 10}", (100, 116, 139)      # slate (full-page fallback)
    if idx < n_int:
        return f"INT {idx + 1}", (13, 148, 136)  # teal
    e = idx - n_int
    if e < n_edge:
        names = ["EDGE L", "EDGE R", "EDGE T", "EDGE B"]
        return names[e % 4], (234, 88, 12)      # orange
    fb = e - n_edge
    return f"FB {fb + 1}", (100, 116, 139)      # slate


def _render_crops_overlay(
    rgb_u8: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray,
    *,
    n_int: int,
    n_edge: int,
    multiscale: bool = False,
    out_side: int = 448,
) -> Image.Image:
    pil = Image.fromarray(rgb_u8, mode="RGB").resize((out_side, out_side), Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(pil)
    w_max = max(float(weights.max()), 1e-4)

    # Draw lowest-weight boxes first so highest MIL-weight crops sit cleanly on top
    order = np.argsort(weights)
    for k in order:
        k_i = int(k)
        cx, cy = float(centers[k_i, 0]), float(centers[k_i, 1])
        r = float(radii[k_i])
        wk = float(weights[k_i])
        label, col = _crop_role_label(k_i, n_int, n_edge, multiscale=multiscale)

        x0 = max(0, int(round((cx - r) * (out_side - 1))))
        y0 = max(0, int(round((cy - r) * (out_side - 1))))
        x1 = min(out_side - 1, int(round((cx + r) * (out_side - 1))))
        y1 = min(out_side - 1, int(round((cy + r) * (out_side - 1))))
        bw = max(1, int(round(1.0 + 3.5 * (wk / w_max))))
        dr.rectangle([x0, y0, x1, y1], outline=col, width=bw)
        tag = f"{label} {wk:.2f}"
        tw = min(x1 - x0, len(tag) * 6 + 6)
        dr.rectangle([x0, y0, x0 + max(56, tw), min(out_side - 1, y0 + 13)], fill=col)
        dr.text((x0 + 3, y0 + 1), tag, fill=(255, 255, 255))
    return pil


def _render_crops_strip(
    crops4: torch.Tensor,
    weights: np.ndarray,
    *,
    n_int: int,
    n_edge: int,
    multiscale: bool = False,
    cell: int = 128,
) -> Image.Image:
    """Render 2×6 contact sheet of the K ΔI_RGB crops as Detail CNN sees them + MIL weight bar."""
    K = int(crops4.shape[0])
    cols = 6
    rows = max(1, (K + cols - 1) // cols)
    pad = 8
    head_h = 22
    W = pad + cols * (cell + pad)
    H = pad + rows * (cell + head_h + pad)
    canvas = Image.new("RGB", (W, H), (248, 250, 252))
    dr = ImageDraw.Draw(canvas)
    w_max = max(float(weights.max()), 1e-4)

    for k in range(K):
        r_idx = k // cols
        c_idx = k % cols
        x0 = pad + c_idx * (cell + pad)
        y0 = pad + r_idx * (cell + head_h + pad)
        wk = float(weights[k])
        label, col = _crop_role_label(k, n_int, n_edge, multiscale=multiscale)

        # Header + MIL attention bar
        dr.rectangle([x0, y0, x0 + cell - 1, y0 + head_h - 2], fill=(241, 245, 249))
        bar_w = int(round((wk / w_max) * (cell - 4)))
        dr.rectangle([x0 + 2, y0 + head_h - 6, x0 + 2 + bar_w, y0 + head_h - 3], fill=col)
        dr.text((x0 + 3, y0 + 2), f"{label}  w={wk:.2f}", fill=(15, 23, 42))

        # Convert ΔI_micro (ch 3..5 in 7-ch [norm_RGB, ΔI_micro, α_ink]) to crisp dark-stroke view + subtle α_ink tint
        if crops4.shape[1] >= 7:
            di = crops4[k, 3:6].detach().cpu().float().numpy()
            al = crops4[k, 6].detach().cpu().float().clamp(0.0, 1.0).numpy()
        else:
            di = crops4[k, :3].detach().cpu().float().numpy()
            al = crops4[k, 3].detach().cpu().float().clamp(0.0, 1.0).numpy()
        vis = np.clip(1.0 - np.clip(di, 0.0, 1.8) / 1.5, 0.0, 1.0)
        vis = np.transpose(vis, (1, 2, 0)) * 255.0
        # Subtle cyan rim where α_ink is high inside the crop
        tint = np.array([14.0, 165.0, 233.0], dtype=np.float32)[None, None, :]
        mix = (al * 0.25)[:, :, None]
        vis = vis * (1.0 - mix) + tint * mix
        crop_pil = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8), mode="RGB").resize(
            (cell, cell), Image.Resampling.BILINEAR
        )
        canvas.paste(crop_pil, (x0, y0 + head_h))
        border_w = 3 if wk >= 0.75 * w_max else 1
        dr.rectangle([x0, y0 + head_h, x0 + cell - 1, y0 + head_h + cell - 1], outline=col, width=border_w)
    return canvas


@torch.no_grad()
def save_step_snapshots(
    model: OrientHebModel,
    probes: list[dict[str, Any]],
    *,
    run_dir: Path,
    step: int,
    device: torch.device,
    eval_dtype: torch.dtype,
    val_summary: dict[str, Any] | None = None,
) -> Path:
    """Run model on fixed validation probes and save spatially-mappable visual snapshots."""
    was_training = model.training
    model.eval()
    use_amp = eval_dtype in (torch.bfloat16, torch.float16) and device.type in ("cuda", "mps")

    snaps_root = run_dir / "snapshots"
    step_dir = snaps_root / f"step_{int(step):06d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    n_int = model.config.num_interior_crops
    n_edge = model.config.num_edge_crops
    temp = model.temperature.clamp_min(0.05).to(dtype=torch.float32)

    probe_records: list[dict[str, Any]] = []
    for idx, p in enumerate(probes):
        glance_rgb = p["glance_rgb"].unsqueeze(0).to(device=device)
        detail_rgb = p["detail_rgb"].unsqueeze(0).to(device=device)
        gt_label = int(p["label"].item())
        gt_cw = CW_DEGREES[gt_label]

        with torch.autocast(device_type=device.type, dtype=eval_dtype, enabled=use_amp):
            out = model(glance_rgb, detail_rgb, apply_modality_dropout=False, return_crops=True, return_aux=True)

        pf = torch.softmax(out["logits"].float() / temp, dim=-1)[0].cpu().numpy()
        pg = torch.softmax(out["glance_logits"].float() / temp, dim=-1)[0].cpu().numpy()
        pd = torch.softmax(out["detail_logits"].float() / temp, dim=-1)[0].cpu().numpy()

        pred_f = CW_DEGREES[int(np.argmax(pf))]
        pred_g = CW_DEGREES[int(np.argmax(pg))]
        pred_d = CW_DEGREES[int(np.argmax(pd))]

        alpha_pred_t = out["alpha_prob"].detach().cpu().float()  # [1, 1, H2, W2]
        alpha_pred_np = alpha_pred_t[0, 0].numpy()
        alpha_gt_val = p.get("alpha_gt")
        if alpha_gt_val is not None:
            alpha_gt_np = alpha_gt_val.unsqueeze(0)[0, 0].numpy()
            if alpha_gt_np.shape != alpha_pred_np.shape:
                alpha_gt_np = _resize_mask_np(alpha_gt_np, alpha_pred_np.shape[0], alpha_pred_np.shape[1])
            p_bin = alpha_pred_np >= 0.45
            g_bin = alpha_gt_np >= 0.25
            iou: float | None = round(float((p_bin & g_bin).sum()) / float(max(1, int((p_bin | g_bin).sum()))), 4)
        else:
            alpha_gt_np = None
            iou = None

        box_norm = [round(float(v), 4) for v in out["boxes_norm"][0].detach().cpu().tolist()]
        centers = out["crop_centers"][0].detach().cpu().float().numpy()
        radii = out["crop_radii"][0].detach().cpu().float().numpy()
        weights = out["crop_weights"][0].detach().cpu().float().numpy()
        crops4 = out["crops4"][0].detach().cpu()

        rgb_u8 = _rgb01_to_u8(p["glance_rgb"])
        prefix = f"p{idx:02d}"

        f_alpha_ov = f"{prefix}_alpha_overlay.jpg"
        f_alpha_err = f"{prefix}_alpha_err.jpg"
        f_margins = f"{prefix}_margins.jpg"
        f_crops_ov = f"{prefix}_crops_overlay.jpg"
        f_crops_st = f"{prefix}_crops_strip.jpg"

        _render_alpha_overlay(rgb_u8, alpha_pred_np, box_norm).save(step_dir / f_alpha_ov, quality=85)
        _render_alpha_error(rgb_u8, alpha_pred_np, alpha_gt_np).save(step_dir / f_alpha_err, quality=85)
        _render_margins_view(alpha_pred_t, out["boxes_norm"].detach().cpu().float(), grid_size=model.config.margin_grid_size).save(
            step_dir / f_margins, quality=86
        )
        _render_crops_overlay(
            rgb_u8, centers, radii, weights, n_int=n_int, n_edge=n_edge, multiscale=model.config.multiscale_crops
        ).save(step_dir / f_crops_ov, quality=86)
        _render_crops_strip(
            crops4, weights, n_int=n_int, n_edge=n_edge, multiscale=model.config.multiscale_crops
        ).save(step_dir / f_crops_st, quality=86)

        char_probe: dict[str, Any] | None = None
        if model.char_head is not None and "char_logits" in out:
            raw_c_probs = torch.sigmoid(out["char_logits"][0].detach().float()).cpu().numpy()  # [K, 37]
            # Evaluate char_head on GT-aligned upright crops so every probe (even rotated ones!) shows upright char quality
            with torch.autocast(device_type=device.type, dtype=eval_dtype, enabled=use_amp):
                crops_up = apply_cw_rotation_tensor(out["crops4"], gt_label)
                up_c_t = model.predict_char_probs_on_crops(crops_up)
            assert up_c_t is not None
            up_c_probs = up_c_t[0].detach().cpu().numpy()  # [K, 37]

            # Pick the highest-weight FINE crop (indices 6..10 in multiscale) for selective anti-shortcut inspection
            if model.config.multiscale_crops and len(weights) >= 11:
                top_k = int(6 + np.argmax(weights[6:11]))
            else:
                top_k = int(np.argmax(weights))
            top_lbl, _ = _crop_role_label(top_k, n_int, n_edge, multiscale=model.config.multiscale_crops)

            cmap_val = p.get("char_map_gt")
            if cmap_val is not None:
                crop_gt = extract_crop_char_targets(
                    cmap_val.unsqueeze(0).to(device=device),
                    out["crop_centers"],
                    out["crop_radii"],
                )[0].detach().cpu().numpy()  # [K, 37]
                top_gt = [int(v > 0.5) for v in crop_gt[top_k].tolist()]
                page_gt = [int(v > 0.5) for v in crop_gt.max(axis=0).tolist()]
                p_bin_c = up_c_probs >= DEFAULT_CHAR_THRESHOLD
                g_bin_c = crop_gt > 0.5
                tp_c = int((p_bin_c & g_bin_c).sum())
                fp_c = int((p_bin_c & (~g_bin_c)).sum())
                fn_c = int(((~p_bin_c) & g_bin_c).sum())
                prec_c = round(tp_c / float(max(1, tp_c + fp_c)), 4)
                rec_c = round(tp_c / float(max(1, tp_c + fn_c)), 4)
                f1_c = round((2.0 * tp_c) / float(max(1, 2 * tp_c + fp_c + fn_c)), 4)
            else:
                top_gt = None
                page_gt = None
                prec_c = rec_c = f1_c = None

            char_probe = {
                "default_threshold": DEFAULT_CHAR_THRESHOLD,
                "top_crop_idx": top_k,
                "top_crop_label": top_lbl,
                "top_crop_upright_probs": [round(float(v), 3) for v in up_c_probs[top_k].tolist()],
                "top_crop_upright_gt": top_gt,
                "page_upright_probs": [round(float(v), 3) for v in up_c_probs.max(axis=0).tolist()],
                "page_upright_gt": page_gt,
                "page_raw_probs": [round(float(v), 3) for v in raw_c_probs.max(axis=0).tolist()],
                "crop_f1": f1_c,
                "crop_prec": prec_c,
                "crop_rec": rec_c,
            }

        rel_base = f"snapshots/step_{int(step):06d}"
        rec_probe: dict[str, Any] = {
            "id": prefix,
            "name": str(p.get("name", f"probe_{idx:02d}")),
            "gt_cw_deg": gt_cw,
            "pred_fused_cw": pred_f,
            "pred_glance_cw": pred_g,
            "pred_detail_cw": pred_d,
            "correct_fused": pred_f == gt_cw,
            "correct_glance": pred_g == gt_cw,
            "correct_detail": pred_d == gt_cw,
            "alpha_iou": iou,
            "monitor_only": bool(p.get("monitor_only", False)),
            "ink_fraction": round(float(out["ink_fraction"][0].item()), 5),
            "box_norm": box_norm,
            "fused_probs": {str(d): round(float(pf[i]), 4) for i, d in enumerate(CW_DEGREES)},
            "glance_probs": {str(d): round(float(pg[i]), 4) for i, d in enumerate(CW_DEGREES)},
            "detail_probs": {str(d): round(float(pd[i]), 4) for i, d in enumerate(CW_DEGREES)},
            "crop_weights": [round(float(w), 4) for w in weights.tolist()],
            "files": {
                "alpha_overlay": f"{rel_base}/{f_alpha_ov}",
                "alpha_err": f"{rel_base}/{f_alpha_err}",
                "margins": f"{rel_base}/{f_margins}",
                "crops_overlay": f"{rel_base}/{f_crops_ov}",
                "crops_strip": f"{rel_base}/{f_crops_st}",
            },
        }
        if char_probe is not None:
            rec_probe["char_probe"] = char_probe
        probe_records.append(rec_probe)

    meta = {
        "step": int(step),
        "char_vocab": HEBREW_CHAR_VOCAB if model.char_head is not None else "",
        "val_summary": val_summary or {},
        "probes": probe_records,
    }
    (step_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Update snapshots/index.json cleanly
    idx_path = snaps_root / "index.json"
    entries: list[dict[str, Any]] = []
    if idx_path.is_file():
        try:
            entries = json.loads(idx_path.read_text(encoding="utf-8")).get("snapshots", [])
        except Exception:
            entries = []
    entries = [e for e in entries if int(e.get("step", -1)) != int(step)]
    entries.append(
        {
            "step": int(step),
            "fused_acc": (val_summary or {}).get("fused_acc"),
            "glance_acc": (val_summary or {}).get("glance_acc"),
            "detail_acc": (val_summary or {}).get("detail_acc"),
            "alpha_iou": (val_summary or {}).get("alpha_iou"),
            "n_probes": len(probe_records),
        }
    )
    entries.sort(key=lambda e: int(e["step"]))
    idx_path.write_text(json.dumps({"snapshots": entries}, indent=2), encoding="utf-8")

    if was_training:
        model.train()
    return step_dir
