"""Training script for Orient Heb (Dual-Stream 4-Way Hebrew Orientation).

Supports NVIDIA CUDA (L4/A100 bf16), Apple Silicon MPS, and CPU.
Logs fused, glance-only, and detail-only 4-way accuracies alongside α_ink IoU separately
so stream contributions and foreground mask quality can be audited at every checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from orient_heb.data import (
    DEFAULT_DONATED_MANIFEST,
    OrientHebSynthDataset,
    build_fixed_synth_val_suite,
    build_monitor_donated_probes,
)
from orient_heb.model import (
    CW_DEGREES,
    OrientHebConfig,
    OrientHebModel,
    compute_orient_heb_loss,
    pick_device,
)
from orient_heb.viz import save_step_snapshots


def _build_optimizer(
    model: OrientHebModel,
    lr: float,
    weight_decay: float,
    *,
    backbone_lr_mult: float = 0.4,
) -> torch.optim.Optimizer:
    extra_stem_params: list[torch.nn.Parameter] = []
    bb_decay: list[torch.nn.Parameter] = []
    bb_no_decay: list[torch.nn.Parameter] = []
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if "extra_conv" in name or "extra_gate" in name:
            extra_stem_params.append(p)
        elif name.startswith(("glance_enc.", "detail_enc.")):
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (head_no_decay if is_no_decay else head_decay).append(p)

    bb_lr = lr * float(backbone_lr_mult)
    groups = [
        {"params": head_decay, "lr": lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": bb_decay, "lr": bb_lr, "weight_decay": weight_decay},
        {"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0},
    ]
    if extra_stem_params:
        groups.append({"params": extra_stem_params, "lr": lr * 2.5, "weight_decay": 0.0})
    return torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.999), eps=1e-8)


def _cosine_lr_scale(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_synth_suite(
    model: OrientHebModel,
    suite: list[dict[str, Any]],
    *,
    device: torch.device,
    eval_dtype: torch.dtype,
    batch_size: int = 8,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    use_amp = eval_dtype in (torch.bfloat16, torch.float16) and device.type in ("cuda", "mps")

    n_valid = 0
    fused_ok = 0
    glance_ok = 0
    detail_ok = 0
    per_cls_ok = [0, 0, 0, 0]
    per_cls_tot = [0, 0, 0, 0]
    iou_sum = 0.0
    ce_sum = 0.0
    char_f1_sum = 0.0
    char_rot_fp_sum = 0.0
    char_batches = 0
    n_batches = 0

    for i in range(0, len(suite), batch_size):
        chunk = suite[i : i + batch_size]
        glance_rgb = torch.stack([c["glance_rgb"] for c in chunk], dim=0).to(device=device)
        detail_rgb = torch.stack([c["detail_rgb"] for c in chunk], dim=0).to(device=device)
        alpha_gt = torch.stack([c["alpha_gt"] for c in chunk], dim=0).to(device=device)
        dist_gt = torch.stack([c["distractor_gt"] for c in chunk], dim=0).to(device=device)
        char_map_gt = (
            torch.stack([c["char_map_gt"] for c in chunk], dim=0).to(device=device)
            if "char_map_gt" in chunk[0]
            else None
        )
        labels = torch.stack([c["label"] for c in chunk], dim=0).to(device=device)
        is_blank = torch.stack([c["is_blank"] for c in chunk], dim=0).to(device=device)

        with torch.autocast(device_type=device.type, dtype=eval_dtype, enabled=use_amp):
            out = model(glance_rgb, detail_rgb, apply_modality_dropout=False, return_aux=True)
        losses = compute_orient_heb_loss(
            out, labels, alpha_gt, dist_gt, char_map_gt=char_map_gt, is_blank=is_blank
        )

        valid_mask = ~is_blank
        if valid_mask.any():
            y = labels[valid_mask]
            pf = out["logits"][valid_mask].argmax(dim=-1)
            pg = out["glance_logits"][valid_mask].argmax(dim=-1)
            pd = out["detail_logits"][valid_mask].argmax(dim=-1)
            n_valid += int(y.numel())
            fused_ok += int((pf == y).sum().item())
            glance_ok += int((pg == y).sum().item())
            detail_ok += int((pd == y).sum().item())
            for cls_i in range(4):
                cm = y == cls_i
                cnt = int(cm.sum().item())
                per_cls_tot[cls_i] += cnt
                per_cls_ok[cls_i] += int((pf[cm] == cls_i).sum().item())

        iou_sum += float(losses["alpha_iou"].item())
        ce_sum += float(losses["ce_fused"].item())
        if "char_logits" in out and char_map_gt is not None:
            char_f1_sum += float(losses["char_f1"].item())
            char_rot_fp_sum += float(losses["char_rot_fp"].item())
            char_batches += 1
        n_batches += 1

    if was_training:
        model.train()

    denom = max(1, n_valid)
    res: dict[str, Any] = {
        "n_valid": n_valid,
        "fused_acc": round(fused_ok / denom, 4),
        "glance_acc": round(glance_ok / denom, 4),
        "detail_acc": round(detail_ok / denom, 4),
        "per_deg_acc": {
            str(CW_DEGREES[c]): round(per_cls_ok[c] / max(1, per_cls_tot[c]), 4)
            for c in range(4)
        },
        "alpha_iou": round(iou_sum / max(1, n_batches), 4),
        "ce_fused": round(ce_sum / max(1, n_batches), 4),
    }
    if char_batches > 0:
        res["char_f1"] = round(char_f1_sum / char_batches, 4)
        res["char_rot_fp"] = round(char_rot_fp_sum / char_batches, 4)
    return res


def train(args: argparse.Namespace) -> Path:
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif args.precision == "bf16" and device.type == "mps":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float32
    use_amp = amp_dtype in (torch.bfloat16, torch.float16) and device.type in ("cuda", "mps")

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = OrientHebConfig(
        glance_size=args.glance_size,
        crop_size=args.crop_size,
        backbone_name=args.backbone,
        detail_backbone_name=args.detail_backbone,
        use_detail_s3=not args.no_detail_s3,
        use_char_aux=not args.no_char_aux,
        scale_group_dropout=not args.no_scale_group_dropout,
        drop_glance_prob=args.drop_glance_prob,
        drop_detail_prob=args.drop_detail_prob,
        drop_margin_prob=args.drop_margin_prob,
        balanced_fusion=True,
        detail_only_orient=not args.legacy_dual_stream,
        multiscale_crops=not args.legacy_single_scale,
        train_random_crop_prob=args.train_random_crop_prob,
    )
    model = OrientHebModel(cfg, pretrained_backbone=args.pretrained).to(device)
    if args.resume:
        loaded = OrientHebModel.from_pretrained(args.resume, device=device)
        model.load_state_dict(loaded.state_dict(), strict=True)
    elif args.init_localizer:
        # Warm-start ONLY the Ink Localizer (glance_enc + alpha_head) from an earlier checkpoint (e.g. v3)
        # while keeping Detail nano + MIL + char_head freshly initialized for fast local canaries!
        src = OrientHebModel.from_pretrained(args.init_localizer, device="cpu").state_dict()
        dst = model.state_dict()
        copied = 0
        for k, v in src.items():
            if k.startswith(("glance_enc.", "alpha_head.")) and k in dst and dst[k].shape == v.shape:
                dst[k] = v.to(device=device, dtype=dst[k].dtype)
                copied += 1
        model.load_state_dict(dst, strict=True)
        print(json.dumps({"init_localizer": args.init_localizer, "tensors_loaded": copied}), flush=True)

    optimizer = _build_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        backbone_lr_mult=args.backbone_lr_mult if args.pretrained else 1.0,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    ds = OrientHebSynthDataset(
        glance_size=cfg.glance_size,
        detail_size=args.detail_size,
        base_seed=args.seed,
        hebrew_hand_ratio=args.hebrew_hand_ratio,
        pure_neg_ratio=args.pure_neg_ratio,
        heavy_bleed_ratio=args.heavy_bleed_ratio,
        faint_ink_ratio=args.faint_ink_ratio,
        paired_4rot=args.paired_4rot,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_suite = build_fixed_synth_val_suite(
        n_pages=args.val_pages,
        glance_size=cfg.glance_size,
        detail_size=args.detail_size,
        seed=args.seed + 999,
    )

    (run_dir / "config.json").write_text(
        json.dumps({"model": cfg.to_dict(), "args": vars(args), "device": str(device)}, indent=2),
        encoding="utf-8",
    )
    metrics_path = run_dir / "metrics.jsonl"
    status_path = run_dir / "status.json"
    snap_probes = list(val_suite[: max(0, min(int(args.snap_probes), len(val_suite)))])
    # Optionally append 1–2 real donated visual-only probes (NEVER scored in val_summary or best_score!)
    mon_dir = args.monitor_donated_dir.strip()
    if mon_dir:
        mon_probes = build_monitor_donated_probes(
            mon_dir,
            manifest_path=DEFAULT_DONATED_MANIFEST,
            glance_size=cfg.glance_size,
            detail_size=args.detail_size,
        )
        snap_probes.extend(mon_probes)

    def _write_status(state: str, step: int, latest_val: dict[str, Any] | None = None, error: str | None = None) -> None:
        payload: dict[str, Any] = {
            "state": state,
            "pid": os.getpid(),
            "step": int(step),
            "total_steps": int(args.steps),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "device": str(device),
            "precision": str(amp_dtype).replace("torch.", ""),
            "glance_size": cfg.glance_size,
            "detail_size": int(args.detail_size),
            "crop_size": cfg.crop_size,
            "best_score": round(best_score, 4) if best_score > -1e8 else None,
            "best_step": best_step if best_step > 0 else None,
            "updated_at": time.time(),
        }
        if latest_val is not None:
            payload["latest_val"] = latest_val
        if error:
            payload["error"] = error
        tmp = status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    best_score = -1e9
    best_step = 0
    latest_val_res: dict[str, Any] | None = None
    data_iter = iter(loader)
    model.train()
    t0 = time.perf_counter()
    _write_status("running", 0)

    try:
        for step in range(1, args.steps + 1):
            scale = _cosine_lr_scale(step - 1, args.warmup_steps, args.steps)
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * scale

            optimizer.zero_grad(set_to_none=True)
            accum_metrics: dict[str, float] = {
                "loss": 0.0,
                "ce_fused": 0.0,
                "ce_glance": 0.0,
                "ce_detail": 0.0,
                "scale_loss": 0.0,
                "char_loss": 0.0,
                "char_f1": 0.0,
                "char_rot_fp": 0.0,
                "mask_loss": 0.0,
                "dist_loss": 0.0,
                "alpha_iou": 0.0,
            }
            for _ in range(args.grad_accum):
                batch = next(data_iter)
                glance_rgb = batch["glance_rgb"].to(device=device, non_blocking=True)
                detail_rgb = batch["detail_rgb"].to(device=device, non_blocking=True)
                alpha_gt = batch["alpha_gt"].to(device=device, non_blocking=True)
                dist_gt = batch["distractor_gt"].to(device=device, non_blocking=True)
                char_map_gt = batch["char_map_gt"].to(device=device, non_blocking=True)
                labels = batch["label"].to(device=device, non_blocking=True)
                is_blank = batch["is_blank"].to(device=device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(glance_rgb, detail_rgb)
                    losses = compute_orient_heb_loss(
                        out,
                        labels,
                        alpha_gt,
                        dist_gt,
                        char_map_gt=char_map_gt,
                        is_blank=is_blank,
                        lambda_glance=args.lambda_glance,
                        lambda_detail=args.lambda_detail,
                        lambda_scale=args.lambda_scale,
                        lambda_char=args.lambda_char,
                        lambda_mask=args.lambda_mask,
                        lambda_dist=args.lambda_dist,
                    )
                (losses["loss"] / float(args.grad_accum)).backward()
                for k in accum_metrics:
                    accum_metrics[k] += float(losses[k].item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            do_val = (step == 1 and args.snap_step1) or (step % args.val_every == 0) or (step == args.steps)
            if step == 1 or step % args.log_every == 0 or do_val:
                rec: dict[str, Any] = {
                    "step": step,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "lr": round(optimizer.param_groups[0]["lr"], 7),
                    **{k: round(v, 4) for k, v in accum_metrics.items()},
                }
                if do_val:
                    val_res = evaluate_synth_suite(
                        model, val_suite, device=device, eval_dtype=amp_dtype, batch_size=max(2, args.batch_size)
                    )
                    latest_val_res = val_res
                    rec["val"] = val_res
                    if snap_probes:
                        save_step_snapshots(
                            model,
                            snap_probes,
                            run_dir=run_dir,
                            step=step,
                            device=device,
                            eval_dtype=amp_dtype,
                            val_summary=val_res,
                        )
                    if step % args.val_every == 0 or step == args.steps:
                        model.save_pretrained(ckpt_dir / "latest", metadata={"step": step, "val": val_res})
                        # Primary: orientation accuracy; tie-breakers once accuracy saturates:
                        # lower cross-entropy loss + crisper α_ink IoU (so best keeps improving past first 100% step!)
                        score = (
                            float(val_res["fused_acc"])
                            - 0.15 * float(val_res["ce_fused"])
                            + 0.10 * float(val_res["alpha_iou"])
                        )
                        if score > best_score:
                            best_score = score
                            best_step = int(step)
                            model.save_pretrained(ckpt_dir / "best", metadata={"step": step, "val": val_res})
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                _write_status("running", step, latest_val=latest_val_res)
                print(json.dumps(rec), flush=True)
    except Exception as exc:
        _write_status("failed", step if "step" in locals() else 0, latest_val=latest_val_res, error=str(exc))
        raise

    _write_status("completed", args.steps, latest_val=latest_val_res)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train Orient Heb (Dual-Stream 4-Way Hebrew Orientation)")
    p.add_argument("--run-dir", default="orient_heb/runs/orient-heb-v1")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--backbone", default="convnextv2_atto")
    p.add_argument("--detail-backbone", default="convnextv2_nano")
    p.add_argument("--no-detail-s3", action="store_true", help="Use only s4 on Detail encoder (legacy)")
    p.add_argument("--no-char-aux", action="store_true", help="Disable training-only 37-char presence head")
    p.add_argument("--no-scale-group-dropout", action="store_true", help="Disable MIL scale-group dropout")
    p.add_argument("--pretrained", action="store_true", help="Load timm ImageNet pretrained ConvNeXtV2 weights")
    p.add_argument("--resume", default="", help="Optional OrientHebModel checkpoint directory to resume from")
    p.add_argument("--init-localizer", default="", help="Optional checkpoint to warm-start glance_enc + alpha_head only")
    p.add_argument("--glance-size", type=int, default=768)
    p.add_argument("--detail-size", type=int, default=1024)
    p.add_argument("--crop-size", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=4, help="On-device microbatch size (<=4 works with paired-4)")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--paired-4rot", action="store_true", default=True, help="Emit (0,180,90,270) of each page together")
    p.add_argument("--no-paired-4rot", dest="paired_4rot", action="store_false")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=120)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr-mult", type=float, default=0.4, help="LR multiplier for pretrained ConvNeXtV2 backbones")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--drop-glance-prob", type=float, default=0.45)
    p.add_argument("--drop-detail-prob", type=float, default=0.10)
    p.add_argument("--drop-margin-prob", type=float, default=0.35)
    p.add_argument("--train-random-crop-prob", type=float, default=0.12)
    p.add_argument("--legacy-dual-stream", action="store_true", help="Use legacy v1/v2 Glance+Fusion orientation head")
    p.add_argument("--legacy-single-scale", action="store_true", help="Use legacy v1/v2 single-scale Detail crops")
    p.add_argument("--lambda-glance", type=float, default=0.35)
    p.add_argument("--lambda-detail", type=float, default=0.55)
    p.add_argument("--lambda-scale", type=float, default=0.60)
    p.add_argument("--lambda-char", type=float, default=0.40)
    p.add_argument("--lambda-mask", type=float, default=1.0)
    p.add_argument("--lambda-dist", type=float, default=0.20)
    p.add_argument("--hebrew-hand-ratio", type=float, default=0.86, help="Share of handwritten Hebrew vs hebrew_all/digital")
    p.add_argument("--pure-neg-ratio", type=float, default=0.02)
    p.add_argument("--heavy-bleed-ratio", type=float, default=0.25)
    p.add_argument("--faint-ink-ratio", type=float, default=0.14)
    p.add_argument("--val-pages", type=int, default=64)
    p.add_argument("--snap-probes", type=int, default=6, help="Number of handwritten synth val probes rendered")
    p.add_argument(
        "--monitor-donated-dir",
        default="",
        help="Optional dir with 1-2 real donated JPEGs for visual-only monitoring (never scored or leaked into training)",
    )
    p.add_argument("--snap-step1", action="store_true", default=True, help="Save initial Step-1 baseline visual snapshot")
    p.add_argument("--no-snap-step1", dest="snap_step1", action="store_false")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
