"""Detached training & real-world evaluation script for Stage 1 InkRegionDetector (Strategy 2).

Trains a ConvNeXt-Tiny + PPM + FPN whole-image primary ink-on-media detector on
full-page 2D+3D synthetic scenes (including two-page spreads, secondary decoy-text
media, thumbs/cloth surrounds, full-bleed scans, and UI chrome) and evaluates
zero-shot on ``0_p1.jpg`` and all 30 ``ink_sep/in_the_wild/`` pages.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .page_detector import (
    InkRegionDetector,
    compute_stage1_losses,
    extract_ink_rois,
    predict_page,
    render_stage1_overlay,
)
from .stage1_data import (
    STAGE1_ASPECT_BUCKETS,
    VAL_STAGE1_SPECS,
    Stage1BatchDataset,
    build_stage1_val_samples,
)
from document_synth.synth import list_in_the_wild_samples

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(__file__).resolve().parent / "runs"


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_stage1_val(
    model: InkRegionDetector,
    val_samples: list[dict[str, Any]],
    device: torch.device,
    thresh: float = 0.25,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate Stage 1 on the fixed 24-scene synthetic validation suite."""
    model.eval()
    tot_loss = 0.0
    tot_bce = 0.0
    tot_tv = 0.0
    tot_pg = 0.0

    core_tp = 0.0
    core_tot = 0.0
    spread_core_tp = 0.0
    spread_core_tot = 0.0

    reg_tp = 0.0
    reg_fp = 0.0
    reg_fn = 0.0

    off_fp = 0.0
    off_tot = 0.0

    decoy_fp = 0.0
    decoy_tot = 0.0

    page_inter = 0.0
    page_union = 0.0

    preds: list[dict[str, Any]] = []
    for sample in val_samples:
        rgb = sample["rgb"][None].to(device)
        reg_gt = sample["ink_region"][None].to(device)
        core_gt = sample["ink_core"][None].to(device)
        pm_gt = sample["page_mask"][None].to(device)
        dec_gt = sample["decoy_mask"][None].to(device)

        out = model(rgb)
        ls = compute_stage1_losses(
            out["ink_region_logits"],
            out["page_logits"],
            reg_gt,
            core_gt,
            pm_gt,
            decoy_mask_gt=dec_gt,
        )
        tot_loss += float(ls["loss_total"].item())
        tot_bce += float(ls["loss_region_bce"].item())
        tot_tv += float(ls["loss_tversky"].item())
        tot_pg += float(ls["loss_page"].item())

        p_reg = torch.sigmoid(out["ink_region_logits"])[0, 0].cpu().numpy()
        p_page = torch.sigmoid(out["page_logits"])[0, 0].cpu().numpy()
        g_reg = sample["ink_region"][0].numpy() > 0.5
        g_core = sample["ink_core"][0].numpy() > 0.5
        g_pm = sample["page_mask"][0].numpy() > 0.5
        g_dec = sample["decoy_mask"][0].numpy() > 0.5

        pred_reg = p_reg >= thresh
        pred_reg_tight = p_reg >= 0.40
        pred_pm = p_page >= 0.50

        if g_core.any():
            c_tp = float((pred_reg & g_core).sum())
            c_tot = float(g_core.sum())
            core_tp += c_tp
            core_tot += c_tot
            if sample["meta"]["composition"] == "two_page_spread":
                spread_core_tp += c_tp
                spread_core_tot += c_tot

        reg_tp += float((pred_reg_tight & g_reg).sum())
        reg_fp += float((pred_reg_tight & ~g_reg).sum())
        reg_fn += float((~pred_reg_tight & g_reg).sum())

        off = ~g_pm
        if off.any():
            off_fp += float((pred_reg & off).sum())
            off_tot += float(off.sum())

        if g_dec.any():
            decoy_fp += float((pred_reg & g_dec).sum())
            decoy_tot += float(g_dec.sum())

        page_inter += float((pred_pm & g_pm).sum())
        page_union += float((pred_pm | g_pm).sum())

        preds.append(
            {
                "tag": sample["tag"],
                "rgb_u8": sample["rgb_u8"],
                "ink_region_prob": p_reg,
                "page_prob": p_page,
                "ink_region_gt": g_reg,
                "decoy_gt": g_dec,
            }
        )

    n = max(1, len(val_samples))
    reg_iou = reg_tp / max(1.0, reg_tp + reg_fp + reg_fn)
    reg_f1 = (2.0 * reg_tp) / max(1.0, 2.0 * reg_tp + reg_fp + reg_fn)
    metrics = {
        "val_loss": round(tot_loss / n, 5),
        "val_bce": round(tot_bce / n, 5),
        "val_tversky": round(tot_tv / n, 5),
        "val_page_loss": round(tot_pg / n, 5),
        "ink_pixel_recall": round(100.0 * core_tp / max(1.0, core_tot), 3),
        "spread_ink_recall": round(100.0 * spread_core_tp / max(1.0, spread_core_tot), 3),
        "region_iou": round(reg_iou, 4),
        "region_f1": round(reg_f1, 4),
        "offpage_fpr": round(100.0 * off_fp / max(1.0, off_tot), 3),
        "decoy_media_fpr": round(100.0 * decoy_fp / max(1.0, decoy_tot), 3),
        "page_iou": round(page_inter / max(1.0, page_union), 4),
    }
    return metrics, preds


@torch.no_grad()
def evaluate_real_0p1(
    model: InkRegionDetector,
    device: torch.device,
    img_path: Path,
    max_side: int = 640,
    thresh: float = 0.25,
) -> tuple[dict[str, float], dict[str, Any] | None]:
    """Zero-shot Stage 1 probe on real ``0_p1.jpg`` (bottom-line + thumb + right floral cloth)."""
    if not img_path.exists():
        return {}, None
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    H, W = rgb.shape[:2]
    pred = predict_page(model, rgb, device=device, max_side=max_side)
    p_ink = pred["ink_region_prob"]
    p_page = pred["page_prob"]
    rois = extract_ink_rois(p_ink, thresh=thresh, pad_px=40)

    # Known landmark zones on 0_p1.jpg (1200x1600):
    # - Bottom text line directly above pink floral cloth: y in [H-110, H-32], x in [0.22W, 0.85W]
    # - Text directly above bottom-left thumb: y in [H-190, H-85], x in [0.06W, 0.28W]
    # - Right floral cloth strip: x in [0.92W, W]
    # - Bottom floral cloth strip: y in [H-24, H], x in [0.28W, 0.90W]
    bot_line = p_ink[H - 110 : H - 32, int(W * 0.22) : int(W * 0.85)]
    thumb_text = p_ink[H - 190 : H - 85, int(W * 0.06) : int(W * 0.28)]
    right_floral = p_ink[:, int(W * 0.92) :]
    bot_floral = p_ink[H - 24 :, int(W * 0.28) : int(W * 0.90)]

    metrics = {
        "real_0p1_bot_cov": round(100.0 * float((bot_line >= thresh).mean()), 2),
        "real_0p1_thumb_txt_cov": round(100.0 * float((thumb_text >= thresh).mean()), 2),
        "real_0p1_right_floral_fpr": round(100.0 * float((right_floral >= thresh).mean()), 3),
        "real_0p1_bot_floral_fpr": round(100.0 * float((bot_floral >= thresh).mean()), 3),
        "real_0p1_n_rois": len(rois),
        "real_0p1_roi_area_pct": round(100.0 * sum(r["area_frac"] for r in rois), 2),
    }
    return metrics, {
        "rgb_u8": rgb,
        "ink_region_prob": p_ink,
        "page_prob": p_page,
        "rois": rois,
    }


def _save_stage1_snapshots(
    snap_dir: Path,
    val_preds: list[dict[str, Any]],
    real_0p1: dict[str, Any] | None,
    model: InkRegionDetector,
    device: torch.device,
    wild_samples: list[dict[str, Any]],
    max_side: int = 640,
    thresh: float = 0.25,
    render_all_wild: bool = False,
) -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic validation 4x3 showcase (decoy sheets, 2-page spreads, faint pencil, full bleed, digital UI)
    show_tags = {
        "s1_surround_floral_thumb",
        "s1_surround_cover_3d",
        "s1_decoy_under_2d",
        "s1_decoy_under_3d",
        "s1_decoy_arch_3d",
        "s1_decoy_spread",
        "s1_spread_2d_heb",
        "s1_spread_3d_fold",
        "s1_faint_pencil",
        "s1_micro_ledger",
        "s1_fullbleed_heb",
        "s1_digital_ui_1",
    }
    picked = [p for p in val_preds if p["tag"] in show_tags] or val_preds[:12]
    cw, ch = 260, 320
    cols = 4
    rows = int(math.ceil(len(picked) / cols))
    grid = Image.new("RGB", (cols * (cw + 6) - 6, rows * (ch + 24) + 6), (20, 22, 28))
    dr = ImageDraw.Draw(grid)
    for idx, p in enumerate(picked):
        r, c = divmod(idx, cols)
        rois = extract_ink_rois(p["ink_region_prob"], thresh=thresh, pad_px=24)
        ov = render_stage1_overlay(p["rgb_u8"], p["ink_region_prob"], p["page_prob"], rois=rois, thresh=thresh)
        ov.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        x0 = c * (cw + 6)
        y0 = r * (ch + 24)
        dr.text((x0 + 4, y0 + 4), f"{p['tag']} ({len(rois)} ROI)", fill=(235, 238, 244))
        grid.paste(ov, (x0 + (cw - ov.width) // 2, y0 + 20 + (ch - ov.height) // 2))
    grid.save(snap_dir / "val_synth_grid.png")

    # 2. Real 0_p1.jpg full + zoomed bottom strip overlay
    if real_0p1 is not None:
        rgb = real_0p1["rgb_u8"]
        p_ink = real_0p1["ink_region_prob"]
        p_page = real_0p1["page_prob"]
        rois = real_0p1["rois"]
        ov_full = render_stage1_overlay(rgb, p_ink, p_page, rois=rois, thresh=thresh)
        ov_full_small = ov_full.copy()
        ov_full_small.thumbnail((720, 960), Image.Resampling.LANCZOS)
        ov_full_small.save(snap_dir / "real_0p1_full.png")

        H, W = rgb.shape[:2]
        bot_crop = ov_full.crop((0, max(0, H - 420), W, H))
        bot_crop.save(snap_dir / "real_0p1_bottom_strip.png")

    # 3. Real Wild pages contact sheet (12 stratified during training, ALL 30 at final step!)
    if wild_samples:
        use_wild = wild_samples if render_all_wild else wild_samples[:: max(1, len(wild_samples) // 12)][:12]
        wcols = 6 if render_all_wild else 4
        wrows = int(math.ceil(len(use_wild) / wcols))
        tw, th = (240, 280) if render_all_wild else (270, 320)
        wgrid = Image.new("RGB", (wcols * (tw + 6) - 6, wrows * (th + 24) + 6), (20, 22, 28))
        wdr = ImageDraw.Draw(wgrid)
        for idx, ws in enumerate(use_wild):
            im_path = Path(ws["path"])
            if not im_path.exists():
                continue
            rgb_w = np.asarray(Image.open(im_path).convert("RGB"), dtype=np.uint8)
            pred_w = predict_page(model, rgb_w, device=device, max_side=max_side)
            rois_w = extract_ink_rois(pred_w["ink_region_prob"], thresh=thresh, pad_px=40)
            ov_w = render_stage1_overlay(
                rgb_w, pred_w["ink_region_prob"], pred_w["page_prob"], rois=rois_w, thresh=thresh
            )
            ov_w.thumbnail((tw, th), Image.Resampling.LANCZOS)
            r, c = divmod(idx, wcols)
            x0 = c * (tw + 6)
            y0 = r * (th + 24)
            area_pct = int(round(100.0 * sum(rr["area_frac"] for rr in rois_w)))
            wdr.text((x0 + 4, y0 + 4), f"{ws['id']} | {len(rois_w)}R {area_pct}%", fill=(235, 238, 244))
            wgrid.paste(ov_w, (x0 + (tw - ov_w.width) // 2, y0 + 20 + (th - ov_w.height) // 2))
        wgrid.save(snap_dir / ("wild_all30_grid.png" if render_all_wild else "wild_probe_grid.png"))


def _resolve_stage1_resume_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted((path / "checkpoints").glob("step_*.pt"), reverse=True)
    return candidates[0] if candidates else path / "checkpoints" / "latest.pt"


def train_stage1(args: argparse.Namespace) -> Path:
    device = _pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    runs_root = Path(args.runs_dir) if getattr(args, "runs_dir", None) else RUNS_DIR
    run_id = args.run_id or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.run_name}"
    run_dir = runs_root / run_id
    ckpt_dir = run_dir / "checkpoints"
    snap_root = run_dir / "snapshots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_root.mkdir(parents=True, exist_ok=True)

    status_path = run_dir / "status.json"
    metrics_path = run_dir / "metrics.jsonl"
    stop_file = run_dir / "STOP"

    def write_status(state: str, step: int, message: str = "", extra: dict[str, Any] | None = None) -> None:
        payload = {
            "run_id": run_id,
            "run_name": args.run_name,
            "stage": "stage1_ink_region",
            "state": state,
            "pid": os.getpid(),
            "device": str(device),
            "step": step,
            "total_steps": args.steps,
            "progress_pct": round(100.0 * step / max(1, args.steps), 2),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "message": message,
        }
        if extra:
            payload.update(extra)
        _atomic_write_json(status_path, payload)

    write_status("initializing", 0, "Loading ConvNeXt-Tiny backbone & building fixed Stage-1 validation suite...")

    model = InkRegionDetector(
        fpn_dim=args.fpn_dim,
        pretrained_backbone=not args.no_pretrained,
        drop_path_rate=args.drop_path,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[stage1] Run {run_id} | device={device} | params={n_params/1e6:.2f}M | steps={args.steps}", flush=True)

    val_samples = build_stage1_val_samples(
        VAL_STAGE1_SPECS,
        texture_split="holdout",
        exotic_split="holdout",
    )
    wild_samples = list_in_the_wild_samples()
    real_0p1_path = ROOT_DIR / "0_p1.jpg"
    print(f"[stage1] Prepared {len(val_samples)} val scenes + {len(wild_samples)} wild pages", flush=True)

    # Save run config
    _atomic_write_json(
        run_dir / "config.json",
        {
            "run_id": run_id,
            "run_name": args.run_name,
            "stage": "stage1_ink_region",
            "model": model.config_dict(),
            "args": vars(args),
            "n_params": n_params,
        },
    )

    # Optimizer with differential LR (lower LR on pretrained ConvNeXt backbone)
    opt = torch.optim.AdamW(
        model.param_groups(lr=args.lr, backbone_lr_mult=args.backbone_lr_mult, weight_decay=args.weight_decay)
    )

    start_step = 0
    best_score = -1e9
    if getattr(args, "resume", None):
        ckpt_path = _resolve_stage1_resume_checkpoint(Path(args.resume))
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ck_res = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_res["model_state"])
        if "optimizer_state" in ck_res:
            opt.load_state_dict(ck_res["optimizer_state"])
        start_step = int(ck_res.get("step", 0))
        best_score = float(ck_res.get("best_score", -1e9))
        print(f"[stage1] Resumed from {ckpt_path} at step {start_step} (best_score={best_score:.4f})", flush=True)

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return max(0.05, float(step + 1) / float(max(1, args.warmup_steps)))
        t = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        t = min(1.0, max(0.0, t))
        min_ratio = float(args.min_lr) / float(max(1e-8, args.lr))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t))

    def set_step_lr(step: int) -> float:
        sc = lr_scale(step)
        dec_lr = args.lr * sc
        for idx, g in enumerate(opt.param_groups):
            g["lr"] = base_lrs[idx] * sc
        return dec_lr

    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    # Optionally freeze backbone for the first N steps so fresh FPN decoder warms up cleanly
    backbone_frozen = (args.freeze_backbone_steps > 0) and (start_step < args.freeze_backbone_steps)
    if backbone_frozen:
        model.set_backbone_trainable(False)
        print(f"[stage1] Backbone frozen for first {args.freeze_backbone_steps} steps", flush=True)

    ds = Stage1BatchDataset(
        batch_size=args.batch_size,
        base_seed=args.seed * 1000 + 17 + start_step * 7,
        texture_split="train",
        exotic_split="train",
        aspect_buckets=STAGE1_ASPECT_BUCKETS,
    )
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    data_iter = iter(loader)

    def log_metric(row: dict[str, Any]) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_ckpt(path: Path, step: int, val_metrics: dict[str, float], cur_best: float) -> None:
        payload = {
            "step": step,
            "stage": "stage1_ink_region",
            "model_config": model.config_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "best_score": cur_best,
            "val_metrics": val_metrics,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    # Step 0 baseline validation (skip on resume)
    last_val_row: dict[str, Any] = {}
    if start_step == 0:
        val_m, val_preds = evaluate_stage1_val(model, val_samples, device)
        real_m, real_0p1 = evaluate_real_0p1(model, device, real_0p1_path, max_side=args.eval_max_side)
        row0 = {"kind": "val", "step": 0, **val_m, **real_m}
        last_val_row = row0
        log_metric(row0)
        print(f"[stage1] step    0 | {json.dumps(row0)}", flush=True)
        write_status("running", 0, "Baseline step-0 validation complete", {"latest_val": row0})
        _save_stage1_snapshots(
            snap_root / "step_000000",
            val_preds,
            real_0p1,
            model,
            device,
            wild_samples,
            max_side=args.eval_max_side,
            render_all_wild=False,
        )

    t_start = time.perf_counter()
    ema_step_ms = None

    for step in range(start_step + 1, args.steps + 1):
        if stop_file.exists():
            print(f"[stage1] STOP file detected at step {step}; stopping cleanly.", flush=True)
            write_status("stopped", step - 1, "Stopped cleanly via STOP file")
            break

        if backbone_frozen and step > args.freeze_backbone_steps:
            model.set_backbone_trainable(True)
            backbone_frozen = False
            print(f"[stage1] Unfroze ConvNeXt-Tiny backbone at step {step}", flush=True)

        t0 = time.perf_counter()
        cur_lr = set_step_lr(step - 1)
        model.train()
        opt.zero_grad(set_to_none=True)

        acc_tot = 0.0
        acc_bce = 0.0
        acc_tv = 0.0
        acc_pg = 0.0
        for _ in range(args.grad_accum):
            batch = next(data_iter)
            rgb = batch["rgb"].to(device, non_blocking=True)
            reg_gt = batch["ink_region"].to(device, non_blocking=True)
            core_gt = batch["ink_core"].to(device, non_blocking=True)
            pm_gt = batch["page_mask"].to(device, non_blocking=True)
            dec_gt = batch["decoy_mask"].to(device, non_blocking=True)

            out = model(rgb)
            ls = compute_stage1_losses(
                out["ink_region_logits"],
                out["page_logits"],
                reg_gt,
                core_gt,
                pm_gt,
                decoy_mask_gt=dec_gt,
                page_loss_weight=args.page_loss_weight,
            )
            (ls["loss_total"] / float(args.grad_accum)).backward()
            acc_tot += float(ls["loss_total"].item()) / float(args.grad_accum)
            acc_bce += float(ls["loss_region_bce"].item()) / float(args.grad_accum)
            acc_tv += float(ls["loss_tversky"].item()) / float(args.grad_accum)
            acc_pg += float(ls["loss_page"].item()) / float(args.grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0).item())
        opt.step()

        step_ms = (time.perf_counter() - t0) * 1000.0
        ema_step_ms = step_ms if ema_step_ms is None else (0.85 * ema_step_ms + 0.15 * step_ms)

        if step % 10 == 0 or step == 1:
            t_row = {
                "kind": "train",
                "step": step,
                "lr": round(cur_lr, 7),
                "loss_total": round(acc_tot, 5),
                "loss_bce": round(acc_bce, 5),
                "loss_tversky": round(acc_tv, 5),
                "loss_page": round(acc_pg, 5),
                "grad_norm": round(grad_norm, 3),
                "step_ms": round(ema_step_ms, 1),
            }
            log_metric(t_row)
            eta_sec = (args.steps - step) * (ema_step_ms / 1000.0)
            write_status(
                "running",
                step,
                f"Training Stage 1 (step {step}/{args.steps})",
                {
                    "lr": round(cur_lr, 7),
                    "step_ms": round(ema_step_ms, 1),
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                    "eta_sec": round(eta_sec, 1),
                    "latest_train": t_row,
                    "latest_val": last_val_row,
                },
            )

        is_val = (step % args.val_every == 0) or (step == args.steps)
        if is_val:
            val_m, val_preds = evaluate_stage1_val(model, val_samples, device)
            real_m, real_0p1 = evaluate_real_0p1(model, device, real_0p1_path, max_side=args.eval_max_side)
            v_row = {"kind": "val", "step": step, **val_m, **real_m}
            last_val_row = v_row
            log_metric(v_row)
            print(
                f"[stage1] step {step:4d} | recall={val_m['ink_pixel_recall']:6.2f}% "
                f"spread_rec={val_m['spread_ink_recall']:6.2f}% reg_f1={val_m['region_f1']:.4f} "
                f"off_fpr={val_m['offpage_fpr']:5.2f}% decoy_fpr={val_m['decoy_media_fpr']:5.2f}% "
                f"pg_iou={val_m['page_iou']:.4f} | "
                f"0p1_bot={real_m.get('real_0p1_bot_cov', 0):5.1f}% "
                f"0p1_thmb={real_m.get('real_0p1_thumb_txt_cov', 0):5.1f}% "
                f"0p1_flr={real_m.get('real_0p1_right_floral_fpr', 0):.2f}%",
                flush=True,
            )

            # Composite selection score: prioritize >=99% ink recall + clean region F1 + low off-page/decoy FPR
            score = (
                0.50 * (val_m["ink_pixel_recall"] / 100.0)
                + 0.30 * val_m["region_f1"]
                + 0.20 * val_m["page_iou"]
                - 0.25 * (val_m["offpage_fpr"] / 100.0)
                - 0.25 * (val_m["decoy_media_fpr"] / 100.0)
            )
            is_best = score > best_score
            if is_best:
                best_score = score
            if os.environ.get("INKSEP_DURABLE_STEPS") == "1":
                torch.save(
                    {
                        "step": step,
                        "stage": "stage1_ink_region",
                        "model_config": model.config_dict(),
                        "model_state": model.state_dict(),
                        "optimizer_state": opt.state_dict(),
                        "best_score": best_score,
                        "val_metrics": v_row,
                    },
                    ckpt_dir / f"step_{step:06d}.pt",
                )
            save_ckpt(ckpt_dir / "latest.pt", step, v_row, best_score)
            if is_best:
                save_ckpt(ckpt_dir / "best.pt", step, v_row, best_score)

            write_status(
                "running",
                step,
                f"Validated Stage 1 (step {step}/{args.steps})",
                {
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                    "eta_sec": round((args.steps - step) * (ema_step_ms / 1000.0), 1) if ema_step_ms else None,
                    "latest_val": v_row,
                },
            )

            if (step % args.snapshot_every == 0) or (step == args.steps):
                _save_stage1_snapshots(
                    snap_root / f"step_{step:06d}",
                    val_preds,
                    real_0p1,
                    model,
                    device,
                    wild_samples,
                    max_side=args.eval_max_side,
                    render_all_wild=(step == args.steps),
                )

    if not stop_file.exists():
        write_status(
            "completed",
            args.steps,
            "Stage 1 training completed",
            {
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "eta_sec": 0.0,
                "latest_val": last_val_row,
            },
        )
    return run_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Stage 1 Whole-Image Ink-Region Detector")
    p.add_argument("--run-id", type=str, default="")
    p.add_argument("--run-name", type=str, default="stage1_ink_region_convnext")
    p.add_argument("--runs-dir", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--fpn-dim", type=int, default=128)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--drop-path", type=float, default=0.10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--backbone-lr-mult", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=30)
    p.add_argument("--freeze-backbone-steps", type=int, default=30)
    p.add_argument("--page-loss-weight", type=float, default=0.50)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--snapshot-every", type=int, default=100)
    p.add_argument("--eval-max-side", type=int, default=640)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=101)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train_stage1(args)


if __name__ == "__main__":
    main()
