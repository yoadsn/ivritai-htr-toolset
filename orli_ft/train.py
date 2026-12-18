"""Standalone Kraken-free PyTorch ORLI finetuning harness (MPS / AMD ROCm / CUDA / CPU).

Trains directly on full-page synthetic RGB document images from ``document_synth.synth``
(parallel to InkSep Stage 1+2) with a Hebrew-focused multi-script distribution,
evaluates with BOTH teacher-forced loss AND real autoregressive ``generate()``
(Hebrew vs. Other Scripts + Real In-the-Wild visual probes), and writes live
monitoring artifacts to ``orli_ft/runs/<run_name>/`` for the InkSep Lab viewer.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from orli_ft.core.metrics import aggregate_metrics, evaluate_page
from orli_ft.data import (
    OrliSynthDataset,
    build_orli_bleed_val_samples,
    build_layout_val_samples,
    build_orli_marginalia_val_samples,
    build_orli_val_samples,
    build_real_orli_probes,
    collate_orli_batch,
    render_orli_overlay,
)
from orli_ft.model import (
    DEFAULT_PRETRAINED_PATH,
    OrliModel,
    compute_ink_mask_loss,
    compute_orli_loss,
    pick_device,
    preprocess_image,
)

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _parse_image_size(raw: str) -> tuple[int, int]:
    parts = raw.lower().replace("*", "x").replace(",", "x").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --image-size {raw!r}; expected HxW like 1920x1440")
    h, w = int(parts[0]), int(parts[1])
    if h < 256 or w < 256 or h % 32 != 0 or w % 32 != 0:
        raise ValueError(f"Image size must be >= 256 and divisible by 32, got {(h, w)}")
    return (h, w)


def _clean_float(val: float | int | None, digits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def count_duplicate_lines(polylines_px: torch.Tensor, thresh_px: float = 8.0) -> int:
    """Count predicted baselines whose mean vertex distance to an earlier line is < thresh_px."""
    n = int(polylines_px.shape[0])
    if n < 2:
        return 0
    pts = polylines_px.float()  # [N, K, 2]
    dups = 0
    for i in range(1, n):
        diffs = pts[:i] - pts[i : i + 1]  # [i, K, 2]
        dists = torch.linalg.norm(diffs, dim=-1).mean(dim=-1)  # [i]
        if float(dists.min().item()) < thresh_px:
            dups += 1
    return dups


def build_optimizer(
    model: OrliModel,
    *,
    base_lr: float,
    weight_decay: float,
    freeze_encoder: bool,
    encoder_freeze_mode: str | None = None,
    encoder_lr_mult: float | None = None,
    stem_extra_lr_mult: float = 3.0,
    reg_lr_mult: float = 2.5,
    train_mask_only: bool = False,
    mask_lr_mult: float = 10.0,
) -> torch.optim.AdamW:
    """AdamW with differential LRs (stem_extra / enc / neck+dec / reg / mask)."""
    eff_enc_mode = encoder_freeze_mode if encoder_freeze_mode is not None else ("all" if freeze_encoder else "none")
    if train_mask_only:
        model.freeze_baseline_for_mask_training(True)
    else:
        model.set_encoder_freeze_mode(eff_enc_mode)

    def _split_decay(
        named_params: list[tuple[str, torch.nn.Parameter]],
    ) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
        decay, no_decay = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay.append(p)
            else:
                decay.append(p)
        return decay, no_decay

    enc_mult = (
        float(encoder_lr_mult)
        if encoder_lr_mult is not None
        else (0.25 if eff_enc_mode == "deep" else 0.1)
    )
    groups: list[dict[str, Any]] = []

    # Separate RlumStem's zero-init extra_conv (Delta_I + R_lum) from pretrained encoder weights
    enc_extra_named: list[tuple[str, torch.nn.Parameter]] = []
    enc_base_named: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.nn["encoder"].named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("stem_0.extra_conv."):
            enc_extra_named.append((name, p))
        else:
            enc_base_named.append((name, p))

    for label, named, mult in [
        ("stem_extra", enc_extra_named, float(stem_extra_lr_mult)),
        ("encoder", enc_base_named, enc_mult),
    ]:
        dec, nodec = _split_decay(named)
        if dec:
            groups.append({"name": f"{label}_decay", "params": dec, "lr": base_lr * mult, "lr_mult": mult, "weight_decay": weight_decay})
        if nodec:
            groups.append({"name": f"{label}_nodecay", "params": nodec, "lr": base_lr * mult, "lr_mult": mult, "weight_decay": 0.0})

    specs: list[tuple[str, torch.nn.Module, float]] = [
        ("adapter", model.nn["adapter"], 1.0),
        ("decoder", model.nn["decoder"], 1.0),
        ("regressor", model.nn["regressor"], float(reg_lr_mult)),
    ]
    if model.enable_ink_mask and "ink_mask_head" in model.nn:
        m_mult = 1.0 if train_mask_only else float(mask_lr_mult)
        specs.append(("ink_mask_head", model.nn["ink_mask_head"], m_mult))

    for label, mod, mult in specs:
        dec, nodec = _split_decay(list(mod.named_parameters()))
        if dec:
            groups.append({"name": f"{label}_decay", "params": dec, "lr": base_lr * mult, "lr_mult": mult, "weight_decay": weight_decay})
        if nodec:
            groups.append({"name": f"{label}_nodecay", "params": nodec, "lr": base_lr * mult, "lr_mult": mult, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999))


def set_schedule_lr(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        scale = float(step + 1) / float(max(1, warmup_steps))
    else:
        denom = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    cur_base = base_lr * scale
    for pg in optimizer.param_groups:
        pg["lr"] = cur_base * float(pg.get("lr_mult", 1.0))
    return cur_base


def _summarize_group(pages: list[dict[str, Any]]) -> dict[str, Any]:
    if not pages:
        return {}
    agg = aggregate_metrics(pages)
    n = len(pages)
    eos_rate = sum(1 for p in pages if p.get("eos_reached")) / float(n)
    dup_total = sum(int(p.get("dup_count", 0)) for p in pages)
    pred_total = sum(int(p.get("num_pred", 0)) for p in pages)
    gt_total = sum(int(p.get("num_gt", 0)) for p in pages)
    return {
        "n_pages": n,
        "f1": _clean_float(agg.get("f1")),
        "precision": _clean_float(agg.get("precision")),
        "recall": _clean_float(agg.get("recall")),
        "kendall_tau": _clean_float(agg.get("kendall_tau")),
        "spearman_footrule": _clean_float(agg.get("spearman_footrule")),
        "eos_rate": round(eos_rate, 4),
        "dup_count": dup_total,
        "avg_pred_lines": round(pred_total / float(n), 2),
        "avg_gt_lines": round(gt_total / float(n), 2),
    }


@torch.no_grad()
def evaluate_and_snapshot(
    model: OrliModel,
    val_samples: list[dict[str, Any]],
    real_probes: list[dict[str, Any]],
    *,
    step: int,
    run_dir: Path,
    device: torch.device,
    use_bf16: bool,
    max_val_lines: int = 96,
    save_snapshots: bool = True,
    marginalia_samples: list[dict[str, Any]] | None = None,
    bleed_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run teacher-forced val loss + real autoregressive generate() metrics + visual snapshots."""
    t_start = time.perf_counter()
    was_training = model.training
    model.eval()
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # 1. Teacher-forced validation losses across the fixed 12-page suite
    tf_loss, tf_cls, tf_curve, tf_final_curve, tf_anchor = 0.0, 0.0, 0.0, 0.0, 0.0
    core_samples = [s for s in val_samples if s["group"] != "layout"]
    for sample in core_samples:
        batch = collate_orli_batch([sample])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ls = compute_orli_loss(model, batch)
        tf_loss += float(ls["loss"].item())
        tf_cls += float(ls["cls_loss"].item())
        tf_curve += float(ls["curve_loss"].item())
        tf_final_curve += float(ls["final_curve_loss"].item())
        tf_anchor += float(ls["anchor_loss"].item())
    n_val = max(1, len(core_samples))

    snap_step_dir = run_dir / "snapshots" / f"step_{step:06d}"
    inputs_dir = run_dir / "snapshots" / "inputs"
    if save_snapshots:
        snap_step_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir.mkdir(parents=True, exist_ok=True)

    # 2. Real autoregressive generate() evaluation on every validation sample
    per_page_records: list[dict[str, Any]] = []
    layout_pages = []
    hebrew_pages: list[dict[str, Any]] = []
    other_pages: list[dict[str, Any]] = []
    pure_neg_pages: list[dict[str, Any]] = []
    snap_probes: list[dict[str, Any]] = []

    for sample in val_samples:
        gen = model.generate(sample["image_pil"], max_lines=max_val_lines, eval_dtype=eval_dtype)[0]
        pred_curves = gen["curves"]  # [P, 21]
        pred_px = gen["polylines_px"]  # [P, 16, 2]
        gt_flat = sample["gt_polylines_flat"]  # [G, 32]
        ow, oh = sample["width"], sample["height"]
        tol = max(10.0, round(0.015 * float(min(ow, oh)), 1))

        page_m = evaluate_page(
            pred_curves=pred_curves,
            gt_curves=gt_flat,
            image_size=(ow, oh),
            tol=tol,
            match_threshold=0.5,
            spacing=5.0,
            num_baseline_points=model.baseline_num_points,
        )
        dups = count_duplicate_lines(pred_px)
        page_m["eos_reached"] = bool(gen["eos_reached"])
        page_m["dup_count"] = int(dups)

        rec = {
            "id": sample["id"],
            "label": sample["label"],
            "group": sample["group"],
            "source": sample["source"],
            "reading_direction": sample["reading_direction"],
            "f1": _clean_float(page_m["f1"]),
            "precision": _clean_float(page_m["precision"]),
            "recall": _clean_float(page_m["recall"]),
            "kendall_tau": _clean_float(page_m["kendall_tau"]),
            "spearman_footrule": _clean_float(page_m["spearman_footrule"]),
            "num_pred": int(page_m["num_pred"]),
            "num_gt": int(page_m["num_gt"]),
            "eos_reached": bool(gen["eos_reached"]),
            "dup_count": int(dups),
        }
        per_page_records.append(rec)

        if sample["group"] == "layout":
            layout_pages.append(page_m)
        elif sample["group"] == "hebrew":
            hebrew_pages.append(page_m)
        elif sample["group"] == "other":
            other_pages.append(page_m)
        else:
            pure_neg_pages.append(page_m)

        if save_snapshots:
            in_rel = f"inputs/{sample['id']}_input.jpg"
            in_path = run_dir / "snapshots" / in_rel
            if not in_path.exists():
                sample["image_pil"].save(in_path, quality=90)
            ov_name = f"{sample['id']}_overlay.jpg"
            ov_img = render_orli_overlay(
                sample["image_pil"],
                pred_px.numpy(),
                gt_px=sample["baselines_px"],
                max_side=900,
            )
            ov_img.save(snap_step_dir / ov_name, quality=88)
            snap_probes.append(
                {
                    **rec,
                    "has_gt": True,
                    "files": {
                        "input": f"../{in_rel}",
                        "overlay": ov_name,
                    },
                }
            )

    # 2b. Dedicated synthetic marginalia holdout suite (kept separate from the 12 core val pages
    # so core val_loss / F1 remain strictly apples-to-apples across runs)
    marg_pages: list[dict[str, Any]] = []
    marg_records: list[dict[str, Any]] = []
    marg_tf_loss = 0.0
    if marginalia_samples:
        for sample in marginalia_samples:
            batch = collate_orli_batch([sample])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ls = compute_orli_loss(model, batch)
            marg_tf_loss += float(ls["loss"].item())

            gen = model.generate(sample["image_pil"], max_lines=max_val_lines, eval_dtype=eval_dtype)[0]
            pred_curves = gen["curves"]
            pred_px = gen["polylines_px"]
            gt_flat = sample["gt_polylines_flat"]
            ow, oh = sample["width"], sample["height"]
            tol = max(10.0, round(0.015 * float(min(ow, oh)), 1))

            page_m = evaluate_page(
                pred_curves=pred_curves,
                gt_curves=gt_flat,
                image_size=(ow, oh),
                tol=tol,
                match_threshold=0.5,
                spacing=5.0,
                num_baseline_points=model.baseline_num_points,
            )
            dups = count_duplicate_lines(pred_px)
            page_m["eos_reached"] = bool(gen["eos_reached"])
            page_m["dup_count"] = int(dups)
            marg_pages.append(page_m)

            rec = {
                "id": sample["id"],
                "label": sample["label"],
                "group": "marginalia",
                "source": sample["source"],
                "reading_direction": sample["reading_direction"],
                "f1": _clean_float(page_m["f1"]),
                "precision": _clean_float(page_m["precision"]),
                "recall": _clean_float(page_m["recall"]),
                "kendall_tau": _clean_float(page_m["kendall_tau"]),
                "spearman_footrule": _clean_float(page_m["spearman_footrule"]),
                "num_pred": int(page_m["num_pred"]),
                "num_gt": int(page_m["num_gt"]),
                "eos_reached": bool(gen["eos_reached"]),
                "dup_count": int(dups),
            }
            marg_records.append(rec)
            per_page_records.append(rec)

            if save_snapshots:
                in_rel = f"inputs/{sample['id']}_input.jpg"
                in_path = run_dir / "snapshots" / in_rel
                if not in_path.exists():
                    sample["image_pil"].save(in_path, quality=90)
                ov_name = f"{sample['id']}_overlay.jpg"
                ov_img = render_orli_overlay(
                    sample["image_pil"],
                    pred_px.numpy(),
                    gt_px=sample["baselines_px"],
                    max_side=900,
                )
                ov_img.save(snap_step_dir / ov_name, quality=88)
                snap_probes.append(
                    {
                        **rec,
                        "has_gt": True,
                        "files": {
                            "input": f"../{in_rel}",
                            "overlay": ov_name,
                        },
                    }
                )

    # 2c. Dedicated synthetic thin-paper bleed-through holdout suite (kept separate from core & marginalia)
    bleed_fg_pages: list[dict[str, Any]] = []
    bleed_neg_pages: list[dict[str, Any]] = []
    bleed_tf_loss = 0.0
    if bleed_samples:
        for sample in bleed_samples:
            batch = collate_orli_batch([sample])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ls = compute_orli_loss(model, batch)
            bleed_tf_loss += float(ls["loss"].item())

            gen = model.generate(sample["image_pil"], max_lines=max_val_lines, eval_dtype=eval_dtype)[0]
            pred_curves = gen["curves"]
            pred_px = gen["polylines_px"]
            gt_flat = sample["gt_polylines_flat"]
            ow, oh = sample["width"], sample["height"]
            tol = max(10.0, round(0.015 * float(min(ow, oh)), 1))

            page_m = evaluate_page(
                pred_curves=pred_curves,
                gt_curves=gt_flat,
                image_size=(ow, oh),
                tol=tol,
                match_threshold=0.5,
                spacing=5.0,
                num_baseline_points=model.baseline_num_points,
            )
            dups = count_duplicate_lines(pred_px)
            page_m["eos_reached"] = bool(gen["eos_reached"])
            page_m["dup_count"] = int(dups)
            if int(page_m["num_gt"]) > 0:
                bleed_fg_pages.append(page_m)
            else:
                bleed_neg_pages.append(page_m)

            rec = {
                "id": sample["id"],
                "label": sample["label"],
                "group": "bleed",
                "source": sample["source"],
                "reading_direction": sample["reading_direction"],
                "f1": _clean_float(page_m["f1"]),
                "precision": _clean_float(page_m["precision"]),
                "recall": _clean_float(page_m["recall"]),
                "kendall_tau": _clean_float(page_m["kendall_tau"]),
                "spearman_footrule": _clean_float(page_m["spearman_footrule"]),
                "num_pred": int(page_m["num_pred"]),
                "num_gt": int(page_m["num_gt"]),
                "eos_reached": bool(gen["eos_reached"]),
                "dup_count": int(dups),
            }
            per_page_records.append(rec)

            if save_snapshots:
                in_rel = f"inputs/{sample['id']}_input.jpg"
                in_path = run_dir / "snapshots" / in_rel
                if not in_path.exists():
                    sample["image_pil"].save(in_path, quality=90)
                ov_name = f"{sample['id']}_overlay.jpg"
                ov_img = render_orli_overlay(
                    sample["image_pil"],
                    pred_px.numpy(),
                    gt_px=sample["baselines_px"],
                    max_side=900,
                )
                ov_img.save(snap_step_dir / ov_name, quality=88)
                snap_probes.append(
                    {
                        **rec,
                        "has_gt": True,
                        "files": {
                            "input": f"../{in_rel}",
                            "overlay": ov_name,
                        },
                    }
                )

    # 3. Qualitative autoregressive generation on Real In-the-Wild pages
    real_records: list[dict[str, Any]] = []
    for rp in real_probes:
        gen = model.generate(rp["image_pil"], max_lines=max_val_lines, eval_dtype=eval_dtype)[0]
        pred_px = gen["polylines_px"]
        dups = count_duplicate_lines(pred_px)
        rec = {
            "id": rp["id"],
            "label": rp["label"],
            "group": "real",
            "source": Path(rp["path"]).name,
            "num_pred": int(gen["num_lines"]),
            "eos_reached": bool(gen["eos_reached"]),
            "dup_count": int(dups),
        }
        real_records.append(rec)
        if save_snapshots:
            in_rel = f"inputs/{rp['id']}_input.jpg"
            in_path = run_dir / "snapshots" / in_rel
            if not in_path.exists():
                rp["image_pil"].save(in_path, quality=90)
            ov_name = f"{rp['id']}_overlay.jpg"
            ov_img = render_orli_overlay(rp["image_pil"], pred_px.numpy(), gt_px=None, max_side=900)
            ov_img.save(snap_step_dir / ov_name, quality=88)
            snap_probes.append(
                {
                    **rec,
                    "has_gt": False,
                    "files": {
                        "input": f"../{in_rel}",
                        "overlay": ov_name,
                    },
                }
            )

    non_neg_pages = hebrew_pages + other_pages
    overall_summary = _summarize_group(non_neg_pages)
    hebrew_summary = _summarize_group(hebrew_pages)
    other_summary = _summarize_group(other_pages)
    marginalia_summary = _summarize_group(marg_pages) if marg_pages else {}
    if marginalia_summary:
        marginalia_summary["val_loss"] = round(marg_tf_loss / float(len(marg_pages)), 5)
    bleed_summary = _summarize_group(bleed_fg_pages) if bleed_fg_pages else {}
    if bleed_samples:
        bleed_summary["val_loss"] = round(bleed_tf_loss / float(len(bleed_samples)), 5)
        bleed_summary["neg_fp_lines"] = sum(int(p.get("num_pred", 0)) for p in bleed_neg_pages)
        bleed_summary["n_neg_pages"] = len(bleed_neg_pages)
    pure_neg_summary = {
        "n_pages": len(pure_neg_pages),
        "fp_lines": sum(int(p.get("num_pred", 0)) for p in pure_neg_pages),
        "eos_rate": round(
            sum(1 for p in pure_neg_pages if p.get("eos_reached")) / float(max(1, len(pure_neg_pages))),
            4,
        ),
    }

    eval_sec = round(time.perf_counter() - t_start, 2)
    val_payload: dict[str, Any] = {
        "type": "val",
        "step": int(step),
        "ts": _now_iso(),
        "eval_sec": eval_sec,
        "val_loss": round(tf_loss / n_val, 5),
        "val_cls_loss": round(tf_cls / n_val, 5),
        "val_curve_loss": round(tf_curve / n_val, 5),
        "val_final_curve_loss": round(tf_final_curve / n_val, 5),
        "val_anchor_loss": round(tf_anchor / n_val, 5),
        "overall": overall_summary,
        "layout": _summarize_group(layout_pages) if layout_pages else {},
        "hebrew": hebrew_summary,
        "other": other_summary,
        "marginalia": marginalia_summary,
        "bleed": bleed_summary,
        "pure_neg": pure_neg_summary,
        "per_page": per_page_records,
        "real_probes": real_records,
    }

    if save_snapshots:
        snap_meta = {
            "step": int(step),
            "ts": val_payload["ts"],
            "overall": overall_summary,
            "layout": val_payload["layout"],
            "hebrew": hebrew_summary,
            "other": other_summary,
            "marginalia": marginalia_summary,
            "bleed": bleed_summary,
            "pure_neg": pure_neg_summary,
            "val_loss": val_payload["val_loss"],
            "probes": snap_probes,
        }
        _atomic_write_json(snap_step_dir / "meta.json", snap_meta)

        idx_path = run_dir / "snapshots" / "index.json"
        if idx_path.exists():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception:
                idx_data = {"steps": [], "entries": []}
        else:
            idx_data = {"steps": [], "entries": []}
        entries = [e for e in idx_data.get("entries", []) if int(e.get("step", -1)) != int(step)]
        entries.append(
            {
                "step": int(step),
                "dir": f"step_{step:06d}",
                "val_loss": val_payload["val_loss"],
                "overall_f1": overall_summary.get("f1"),
                "hebrew_f1": hebrew_summary.get("f1"),
                "other_f1": other_summary.get("f1"),
                "kendall_tau": overall_summary.get("kendall_tau"),
                "eos_rate": overall_summary.get("eos_rate"),
            }
        )
        entries.sort(key=lambda e: int(e["step"]))
        idx_data = {"steps": [int(e["step"]) for e in entries], "entries": entries}
        _atomic_write_json(idx_path, idx_data)

    if was_training:
        model.train(True)
    return val_payload


@torch.no_grad()
def evaluate_ink_mask_suite(
    model: OrliModel,
    all_val_samples: list[dict[str, Any]],
    real_probes: list[dict[str, Any]],
    *,
    step: int,
    run_dir: Path,
    device: torch.device,
    use_bf16: bool,
    save_snapshots: bool = True,
) -> dict[str, Any]:
    """Evaluate auxiliary InkMaskFPNHead across synthetic val suites + render real mask previews."""
    if not model.enable_ink_mask or "ink_mask_head" not in model.nn:
        return {}
    was_training = model.training
    model.eval()
    snap_step_dir = run_dir / "snapshots" / f"step_{step:06d}"
    if save_snapshots:
        snap_step_dir.mkdir(parents=True, exist_ok=True)

    tot_loss = 0.0
    ious: list[float] = []
    f1s: list[float] = []
    bleed_ious: list[float] = []
    bleed_neg_fprs: list[float] = []
    pure_neg_fprs: list[float] = []

    for sample in all_val_samples:
        img = sample["image"].unsqueeze(0).to(device)
        gt = sample["ink_alpha"].unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_mask_only(img)
            ml = compute_ink_mask_loss(logits, gt)
        tot_loss += float(ml["mask_loss"].item())
        prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        gt_np = gt[0, 0].float().cpu().numpy()

        gt_bin = gt_np >= 0.20
        pr_bin = prob >= 0.35
        if int(gt_bin.sum()) > 16:
            inter = float((pr_bin & gt_bin).sum())
            union = float((pr_bin | gt_bin).sum()) + 1e-6
            iou = inter / union
            f1 = (2.0 * inter) / (float(pr_bin.sum()) + float(gt_bin.sum()) + 1e-6)
            ious.append(iou)
            f1s.append(f1)
            if sample.get("group") == "bleed":
                bleed_ious.append(iou)
        else:
            fpr = float(pr_bin.mean())
            if sample.get("group") == "bleed":
                bleed_neg_fprs.append(fpr)
            else:
                pure_neg_fprs.append(fpr)

        if save_snapshots:
            # Save clean inverted white-bg ink preview (1 - alpha)
            vis = Image.fromarray((np.clip(1.0 - prob, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            vis.save(snap_step_dir / f"{sample['id']}_mask.jpg", quality=86)

    if save_snapshots:
        for rp in real_probes:
            img = preprocess_image(rp["image_pil"], model.config.image_size, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model.forward_mask_only(img)
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            vis = Image.fromarray((np.clip(1.0 - prob, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
            vis.save(snap_step_dir / f"{rp['id']}_mask.jpg", quality=86)

    if was_training:
        model.train(True)

    n = max(1, len(all_val_samples))
    return {
        "mask_loss": round(tot_loss / n, 5),
        "mask_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mask_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "bleed_mask_iou": round(float(np.mean(bleed_ious)), 4) if bleed_ious else None,
        "bleed_neg_fpr": round(float(np.mean(bleed_neg_fprs)), 5) if bleed_neg_fprs else None,
        "pure_neg_fpr": round(float(np.mean(pure_neg_fprs)), 5) if pure_neg_fprs else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone PyTorch ORLI finetuning (MPS / ROCm / CUDA)")
    p.add_argument("--run-name", type=str, default="", help="Run folder name under --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="Root folder for ORLI runs")
    p.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED_PATH, help="Base ORLI safetensors or checkpoint dir")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--image-size", type=str, default="1920x1440", help="HxW model input resolution (e.g. 1920x1440 or 1280x960)")
    p.add_argument("--steps", type=int, default=40, help="Total optimizer steps")
    p.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per forward/backward")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation micro-batches per step")
    p.add_argument("--lr", type=float, default=3e-5, help="Base learning rate (adapter/decoder; 0.1x enc, reg-lr-mult x reg)")
    p.add_argument("--reg-lr-mult", type=float, default=2.5, help="LR multiplier for CurveRegressionHead (2.0-2.5 recommended for finetuning)")
    p.add_argument("--warmup-steps", type=int, default=6)
    p.add_argument("--min-lr-ratio", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--encoder-input-mode",
        type=str,
        default=None,
        choices=["rgb", "rlum9ch"],
        help="Encoder front-end ('rgb' legacy 3-ch, or 'rlum9ch' 9-ch [RGB, Delta_I, R_lum] with zero-init warm start)",
    )
    p.add_argument(
        "--encoder-freeze",
        type=str,
        default=None,
        choices=["all", "deep", "none"],
        help="Override --freeze-encoder: 'all' (freeze entire encoder), 'deep' (unfreeze stem+stages_0 only), 'none'",
    )
    p.add_argument("--encoder-lr-mult", type=float, default=None, help="LR multiplier for trainable pretrained encoder params (default 0.25 for deep, 0.1 for none)")
    p.add_argument("--stem-extra-lr-mult", type=float, default=3.0, help="LR multiplier for RlumStem extra (Delta_I + R_lum) conv weights")
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-ink-mask", action=argparse.BooleanOptionalAction, default=False, help="Attach auxiliary 1/2-res InkMaskFPNHead on top of ORLI for single-pass cutout polygons")
    p.add_argument("--mask-stem-mode", type=str, default=None, choices=["legacy", "rlum_ms"], help="InkMaskFPNHead detail stem ('legacy' 9-ch 32d, or 'rlum_ms' 12-ch 48d sharing G_80 R_lum + micro G_5 Delta_I)")
    p.add_argument("--train-mask-only", action=argparse.BooleanOptionalAction, default=False, help="Freeze 100% of ORLI baseline weights and train only InkMaskFPNHead (fast Phase-1)")
    p.add_argument("--mask-loss-weight", type=float, default=1.0, help="Auxiliary mask loss weight when jointly training baselines + mask head")
    p.add_argument("--mask-loss-warmup-steps", type=int, default=0, help="Linearly ramp auxiliary mask loss weight from 0 to --mask-loss-weight over first N steps")
    p.add_argument("--detach-mask-neck", action=argparse.BooleanOptionalAction, default=False, help="Detach OrliHybridNeck pyramid entering InkMaskFPNHead (keeps Stage-0 attached to stem/stages_0)")
    p.add_argument("--mask-lr-mult", type=float, default=10.0, help="LR multiplier for InkMaskFPNHead during joint training (unused in --train-mask-only where base --lr applies directly)")
    p.add_argument("--hebrew-ratio", type=float, default=0.70, help="Fraction of Hebrew pages in training mix")
    p.add_argument("--layout-ratio", type=float, default=0.0, help="Donation-style blocks among eligible font pages")
    p.add_argument("--layout-probe", type=Path, help="Optional original photo for snapshot overlays, never training")
    p.add_argument("--pure-neg-ratio", type=float, default=0.02, help="Fraction of blank negative pages")
    p.add_argument("--marginalia-ratio", type=float, default=0.12, help="Fraction of non-negative pages with marginalia/short lines (0.0-1.0)")
    p.add_argument("--heavy-bleed-ratio", type=float, default=0.30, help="Fraction of non-digital pages with realistic thin-paper heavy bleed-through (0.0-1.0)")
    p.add_argument("--faint-ink-ratio", type=float, default=0.0, help="Fraction of non-digital non-negative pages forced to faint_pencil/graphite with off/light bleed (0.0-1.0)")
    p.add_argument("--shadow-aug-ratio", type=float, default=0.0, help="Fraction of non-digital pages with localized dark corner/gutter cast shadow (0.0-1.0)")
    p.add_argument("--eval-every", type=int, default=10, help="Run autoregressive validation & snapshots every N steps")
    p.add_argument("--resume", type=Path, default=None, help="Resume an existing run directory from checkpoints/latest.safetensors + trainer_state.pt")
    p.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N eval intervals without improvement (0=disabled)")
    p.add_argument("--min-steps", type=int, default=400, help="Minimum steps before early stopping can trigger")
    p.add_argument("--max-val-lines", type=int, default=96, help="Max autoregressive lines per validation page")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (2-4 recommended for long runs)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0 <= args.layout_ratio <= 1:
        raise ValueError("--layout-ratio must be between 0 and 1")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = pick_device(args.device)
    image_size = _parse_image_size(args.image_size)
    use_bf16 = args.precision == "bf16"

    ts_prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
    resume_dir = Path(args.resume) if args.resume is not None else None
    run_name = args.run_name.strip() or (resume_dir.name if resume_dir is not None else f"{ts_prefix}_orli_hebrew_{image_size[0]}x{image_size[1]}")
    run_dir = resume_dir if resume_dir is not None else (Path(args.runs_dir) / run_name)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    weights_source = args.pretrained
    resume_state: dict[str, Any] | None = None
    if resume_dir is not None:
        step_ckpts = sorted(ckpt_dir.glob("step_*.safetensors"))
        latest_ckpt = ckpt_dir / "latest.safetensors"
        if latest_ckpt.is_file():
            weights_source = latest_ckpt
        elif step_ckpts:
            weights_source = step_ckpts[-1]
        state_file = ckpt_dir / "trainer_state.pt"
        if state_file.is_file():
            resume_state = torch.load(state_file, map_location="cpu", weights_only=False)
            print(f"[ORLI-FT] Resuming from {weights_source} (step={resume_state.get('step', 0)})", flush=True)

    enable_ink_mask = bool(args.enable_ink_mask or args.train_mask_only)
    eff_encoder_freeze = args.encoder_freeze if args.encoder_freeze is not None else ("all" if args.freeze_encoder else "none")
    print(f"[ORLI-FT] Starting run: {run_name}", flush=True)
    print(
        f"[ORLI-FT] Device={device} precision={args.precision} image_size={image_size} "
        f"enc_input={args.encoder_input_mode or 'auto'} mask_stem={args.mask_stem_mode or 'auto'} "
        f"enc_freeze={eff_encoder_freeze} ink_mask={enable_ink_mask} "
        f"mask_only={args.train_mask_only} detach_mask_neck={args.detach_mask_neck}",
        flush=True,
    )

    model = OrliModel.from_pretrained(
        weights_source,
        image_size=image_size,
        enable_ink_mask=enable_ink_mask,
        encoder_input_mode=args.encoder_input_mode,
        mask_stem_mode=args.mask_stem_mode,
        device=device,
    )
    model.set_gradient_checkpointing(args.grad_checkpoint)
    optimizer = build_optimizer(
        model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        freeze_encoder=args.freeze_encoder,
        encoder_freeze_mode=eff_encoder_freeze,
        encoder_lr_mult=args.encoder_lr_mult,
        stem_extra_lr_mult=float(args.stem_extra_lr_mult),
        reg_lr_mult=args.reg_lr_mult,
        train_mask_only=bool(args.train_mask_only),
        mask_lr_mult=float(args.mask_lr_mult),
    )
    if resume_state and "optimizer" in resume_state:
        try:
            optimizer.load_state_dict(resume_state["optimizer"])
        except Exception as exc:
            print(f"[ORLI-FT] Warning: could not load optimizer state on resume ({exc!r}); continuing fresh AdamW moments", flush=True)

    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config_payload = {
        "run_name": run_name,
        "stage": "orli_finetune",
        "pretrained": str(args.pretrained),
        "model_variant": model.config.model_variant,
        "encoder_input_mode": model.config.encoder_input_mode,
        "mask_stem_mode": model.config.mask_stem_mode,
        "device": str(device),
        "precision": args.precision,
        "image_size": list(image_size),
        "encoder_tokens": int(model.encoder_token_count),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "effective_batch_size": int(args.batch_size * args.grad_accum),
        "lr": float(args.lr),
        "reg_lr_mult": float(args.reg_lr_mult),
        "encoder_lr_mult": float(args.encoder_lr_mult) if args.encoder_lr_mult is not None else (0.25 if eff_encoder_freeze == "deep" else 0.1),
        "stem_extra_lr_mult": float(args.stem_extra_lr_mult),
        "warmup_steps": int(args.warmup_steps),
        "min_lr_ratio": float(args.min_lr_ratio),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "freeze_encoder": bool(eff_encoder_freeze == "all"),
        "encoder_freeze_mode": eff_encoder_freeze,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "enable_ink_mask": bool(enable_ink_mask),
        "train_mask_only": bool(args.train_mask_only),
        "mask_loss_weight": float(args.mask_loss_weight),
        "mask_loss_warmup_steps": int(args.mask_loss_warmup_steps),
        "detach_mask_neck": bool(args.detach_mask_neck),
        "mask_lr_mult": float(args.mask_lr_mult),
        "hebrew_ratio": float(args.hebrew_ratio),
        "pure_neg_ratio": float(args.pure_neg_ratio),
        "marginalia_ratio": float(args.marginalia_ratio),
        "layout_ratio": args.layout_ratio,
        "faint_ink_ratio": float(args.faint_ink_ratio),
        "shadow_aug_ratio": float(args.shadow_aug_ratio),
        "torch_version": str(torch.__version__),
        "hip_version": torch.version.hip,
        "heavy_bleed_ratio": float(args.heavy_bleed_ratio),
        "eval_every": int(args.eval_every),
        "early_stop_patience": int(args.early_stop_patience),
        "min_steps": int(args.min_steps),
        "max_val_lines": int(args.max_val_lines),
        "num_workers": int(args.num_workers),
        "seed": int(args.seed),
        "n_params_total": int(n_params_total),
        "n_params_trainable": int(n_params_trainable),
        "created_at": _now_iso(),
    }
    _atomic_write_json(run_dir / "config.json", config_payload)

    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[ORLI-FT] Received signal {signum}; finishing current step cleanly...", flush=True)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    metrics_path = run_dir / "metrics.jsonl"
    status_path = run_dir / "status.json"

    def _write_status(
        state: str,
        step: int,
        samples_seen: int,
        step_ms: float | None,
        cur_lr: float,
        best_val_f1: float,
        best_hebrew_f1: float,
        latest_train: dict[str, Any] | None,
        latest_val: dict[str, Any] | None,
    ) -> None:
        rem_steps = max(0, args.steps - step)
        eta_sec = (rem_steps * (step_ms / 1000.0)) if (step_ms and state == "running") else 0.0
        _atomic_write_json(
            status_path,
            {
                "run_name": run_name,
                "stage": "orli_finetune",
                "state": state,
                "pid": os.getpid(),
                "device": str(device),
                "precision": args.precision,
                "image_size": list(image_size),
                "step": int(step),
                "total_steps": int(args.steps),
                "progress_pct": round(100.0 * float(step) / float(max(1, args.steps)), 1),
                "samples_seen": int(samples_seen),
                "step_ms": round(step_ms, 1) if step_ms is not None else None,
                "eta_sec": round(eta_sec, 1),
                "lr": float(cur_lr),
                "best_val_f1": _clean_float(best_val_f1) if best_val_f1 >= 0 else None,
                "best_hebrew_f1": _clean_float(best_hebrew_f1) if best_hebrew_f1 >= 0 else None,
                "latest_train": latest_train,
                "latest_val": latest_val,
                "updated_at": _now_iso(),
            },
        )

    print("[ORLI-FT] Building fixed 12-page multi-script validation suite + 3 marginalia + 3 bleed pages + real probes...", flush=True)
    val_samples = build_orli_val_samples(image_size=image_size, num_points=model.baseline_num_points)
    if args.layout_ratio:
        val_samples.extend(build_layout_val_samples(image_size=image_size, num_points=model.baseline_num_points))
    marginalia_val_samples = build_orli_marginalia_val_samples(image_size=image_size, num_points=model.baseline_num_points)
    bleed_val_samples = build_orli_bleed_val_samples(image_size=image_size, num_points=model.baseline_num_points)
    real_probes = build_real_orli_probes(args.layout_probe)
    print(
        f"[ORLI-FT] Ready: {len(val_samples)} core + layout val pages + "
        f"{len(marginalia_val_samples)} marginalia + {len(bleed_val_samples)} bleed pages + {len(real_probes)} real probes | "
        f"train marginalia_ratio={args.marginalia_ratio:.2f} heavy_bleed_ratio={args.heavy_bleed_ratio:.2f} "
        f"faint_ink_ratio={args.faint_ink_ratio:.2f} shadow_aug_ratio={args.shadow_aug_ratio:.2f}",
        flush=True,
    )

    best_val_f1 = -1.0
    best_hebrew_f1 = -1.0
    best_marg_f1 = -1.0
    best_bleed_f1 = -1.0
    best_layout_f1: float | None = None
    best_mask_iou = -1.0
    best_mask_loss = float("inf")
    best_val_loss = float("inf")
    best_tau = -1.0
    evals_no_improve = 0
    converged = False
    latest_train: dict[str, Any] | None = None
    latest_val: dict[str, Any] | None = None
    samples_seen = 0
    ema_step_ms: float | None = None
    start_step = 0
    val0: dict[str, Any] = {}
    all_val_for_mask = val_samples + marginalia_val_samples + bleed_val_samples
    durable_steps = os.environ.get("ORLI_DURABLE_STEPS", "").strip().lower() in ("1", "true", "yes")

    def _save_trainer_state(cur_step: int) -> None:
        tmp = ckpt_dir / f".trainer_state.{os.getpid()}.pt"
        torch.save(
            {
                "step": int(cur_step),
                "samples_seen": int(samples_seen),
                "best_val_f1": float(best_val_f1),
                "best_hebrew_f1": float(best_hebrew_f1),
                "best_marg_f1": float(best_marg_f1),
                "best_bleed_f1": float(best_bleed_f1),
                "best_layout_f1": best_layout_f1,
                "best_mask_iou": float(best_mask_iou),
                "best_mask_loss": float(best_mask_loss),
                "best_val_loss": float(best_val_loss),
                "best_tau": float(best_tau),
                "evals_no_improve": int(evals_no_improve),
                "ema_step_ms": ema_step_ms,
                "latest_train": latest_train,
                "latest_val": latest_val,
                "val0": val0,
                "optimizer": optimizer.state_dict(),
            },
            tmp,
        )
        os.replace(tmp, ckpt_dir / "trainer_state.pt")

    if resume_state is not None:
        start_step = int(resume_state.get("step", 0))
        samples_seen = int(resume_state.get("samples_seen", 0))
        best_val_f1 = float(resume_state.get("best_val_f1", -1.0))
        best_hebrew_f1 = float(resume_state.get("best_hebrew_f1", -1.0))
        best_marg_f1 = float(resume_state.get("best_marg_f1", -1.0))
        best_bleed_f1 = float(resume_state.get("best_bleed_f1", -1.0))
        best_layout_f1 = resume_state.get("best_layout_f1")
        best_mask_iou = float(resume_state.get("best_mask_iou", -1.0))
        best_mask_loss = float(resume_state.get("best_mask_loss", float("inf")))
        best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        best_tau = float(resume_state.get("best_tau", -1.0))
        evals_no_improve = int(resume_state.get("evals_no_improve", 0))
        ema_step_ms = resume_state.get("ema_step_ms")
        latest_train = resume_state.get("latest_train")
        latest_val = resume_state.get("latest_val")
        val0 = resume_state.get("val0") or {}

    _write_status("running", start_step, samples_seen, ema_step_ms, args.lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)

    if start_step == 0:
        # Step 0 baseline evaluation (pretrained weights before any finetuning update!)
        print("[ORLI-FT] Running Step 0 pretrained baseline evaluation...", flush=True)
        val0 = evaluate_and_snapshot(
            model,
            val_samples,
            real_probes,
            step=0,
            run_dir=run_dir,
            device=device,
            use_bf16=use_bf16,
            max_val_lines=args.max_val_lines,
            save_snapshots=True,
            marginalia_samples=marginalia_val_samples,
            bleed_samples=bleed_val_samples,
        )
        if enable_ink_mask:
            val0["ink_mask"] = evaluate_ink_mask_suite(
                model, all_val_for_mask, real_probes, step=0, run_dir=run_dir, device=device, use_bf16=use_bf16, save_snapshots=True
            )
            if val0["ink_mask"].get("mask_iou") is not None:
                best_mask_iou = float(val0["ink_mask"]["mask_iou"])
            if val0["ink_mask"].get("mask_loss") is not None:
                best_mask_loss = float(val0["ink_mask"]["mask_loss"])
        _append_jsonl(metrics_path, val0)
        latest_val = val0
        best_layout_f1 = val0["layout"].get("f1")
        if val0["overall"].get("f1") is not None:
            best_val_f1 = float(val0["overall"]["f1"])
        if val0["hebrew"].get("f1") is not None:
            best_hebrew_f1 = float(val0["hebrew"]["f1"])
        if val0.get("marginalia", {}).get("f1") is not None:
            best_marg_f1 = float(val0["marginalia"]["f1"])
        if val0.get("bleed", {}).get("f1") is not None:
            best_bleed_f1 = float(val0["bleed"]["f1"])
        if val0.get("val_loss") is not None:
            best_val_loss = float(val0["val_loss"])
        if val0["overall"].get("kendall_tau") is not None:
            best_tau = float(val0["overall"]["kendall_tau"])
        m0 = val0.get("marginalia") or {}
        b0 = val0.get("bleed") or {}
        print(
            f"[ORLI-FT] Step 0 (Pretrained) | val_loss={val0['val_loss']:.4f} | "
            f"Overall F1={val0['overall'].get('f1')} | Hebrew F1={val0['hebrew'].get('f1')} | "
            f"Other F1={val0['other'].get('f1')} | Layout F1={best_layout_f1} | Marg F1={m0.get('f1')} | "
            f"Bleed F1={b0.get('f1')} (negFP={b0.get('neg_fp_lines')}) | "
            f"tau={val0['overall'].get('kendall_tau')} | EOS={val0['overall'].get('eos_rate')} ({val0['eval_sec']}s)",
            flush=True,
        )
        _write_status("running", 0, samples_seen, ema_step_ms, args.lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)

    # Streaming synthetic full-page training loader (offset seed by start_step on resume)
    train_ds = OrliSynthDataset(
        image_size=image_size,
        hebrew_ratio=args.hebrew_ratio,
        pure_neg_ratio=args.pure_neg_ratio,
        marginalia_ratio=args.marginalia_ratio,
        layout_ratio=args.layout_ratio,
        heavy_bleed_ratio=args.heavy_bleed_ratio,
        faint_ink_ratio=args.faint_ink_ratio,
        shadow_aug_ratio=args.shadow_aug_ratio,
        return_ink_mask=enable_ink_mask,
        base_seed=args.seed * 1000 + 17 + start_step * 97,
        num_points=model.baseline_num_points,
    )
    loader_kw: dict[str, Any] = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_orli_batch,
    )
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, **loader_kw)
    data_iter = iter(train_loader)

    model.train(True)
    step = start_step
    try:
        for step in range(start_step + 1, args.steps + 1):
            if stop_requested:
                break
            cur_lr = set_schedule_lr(
                optimizer,
                step=step - 1,
                total_steps=args.steps,
                base_lr=args.lr,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
            )
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()

            acc_loss = 0.0
            acc_cls = 0.0
            acc_curve = 0.0
            acc_final_curve = 0.0
            acc_anchor = 0.0
            acc_mask = 0.0

            for _ in range(args.grad_accum):
                batch = next(data_iter)
                samples_seen += int(batch["image"].shape[0])
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if args.train_mask_only:
                        m_logits = model.forward_mask_only(batch["image"])
                        ml = compute_ink_mask_loss(
                            m_logits,
                            batch["ink_alpha"],
                            distractor_mask=batch.get("distractor_mask"),
                        )
                        ls = {"loss": ml["mask_loss"], "mask_loss": ml["mask_loss"]}
                    else:
                        eff_mask_w = float(args.mask_loss_weight) if enable_ink_mask else 0.0
                        if eff_mask_w > 0.0 and args.mask_loss_warmup_steps > 0:
                            eff_mask_w *= min(1.0, float(step) / float(args.mask_loss_warmup_steps))
                        ls = compute_orli_loss(
                            model,
                            batch,
                            mask_loss_weight=eff_mask_w,
                            detach_mask_neck=bool(args.detach_mask_neck),
                        )
                    scaled_loss = ls["loss"] / float(args.grad_accum)
                scaled_loss.backward()
                acc_loss += float(ls["loss"].item()) / float(args.grad_accum)
                if "cls_loss" in ls:
                    acc_cls += float(ls["cls_loss"].item()) / float(args.grad_accum)
                    acc_curve += float(ls["curve_loss"].item()) / float(args.grad_accum)
                    acc_final_curve += float(ls["final_curve_loss"].item()) / float(args.grad_accum)
                    acc_anchor += float(ls["anchor_loss"].item()) / float(args.grad_accum)
                if "mask_loss" in ls:
                    acc_mask += float(ls["mask_loss"].item()) / float(args.grad_accum)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.grad_clip,
                    error_if_nonfinite=True,
                ).item()
            )
            optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0
            ema_step_ms = step_ms if ema_step_ms is None else (0.7 * ema_step_ms + 0.3 * step_ms)

            stem_extra_norm = model.stem_extra_weight_norm()
            train_rec = {
                "type": "train",
                "step": int(step),
                "ts": _now_iso(),
                "loss": round(acc_loss, 5),
                "cls_loss": round(acc_cls, 5),
                "curve_loss": round(acc_curve, 5),
                "final_curve_loss": round(acc_final_curve, 5),
                "anchor_loss": round(acc_anchor, 5),
                "mask_loss": round(acc_mask, 5) if enable_ink_mask else None,
                "stem_extra_norm": round(stem_extra_norm, 5) if stem_extra_norm is not None else None,
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "lr": float(cur_lr),
                "step_ms": round(step_ms, 1),
                "samples_seen": int(samples_seen),
            }
            _append_jsonl(metrics_path, train_rec)
            latest_train = train_rec
            if step == 1 and args.layout_ratio and not args.train_mask_only:
                model.save_pretrained(ckpt_dir, filename="latest.safetensors")

            if step == 1 or step % 5 == 0 or step == args.steps:
                if args.train_mask_only:
                    print(
                        f"[ORLI-FT] step {step:4d}/{args.steps} | mask_loss={acc_mask:.4f} | "
                        f"gnorm={grad_norm:.2f} lr={cur_lr:.2e} | {step_ms/1000:.2f}s/step",
                        flush=True,
                    )
                else:
                    m_str = f" mask={acc_mask:.4f}" if enable_ink_mask else ""
                    sx_str = f" rlum_w={stem_extra_norm:.4f}" if stem_extra_norm is not None else ""
                    print(
                        f"[ORLI-FT] step {step:4d}/{args.steps} | loss={acc_loss:.4f} "
                        f"(cls={acc_cls:.4f} curve={acc_curve:.4f} anc={acc_anchor:.4f}{m_str}{sx_str}) | "
                        f"gnorm={grad_norm:.2f} lr={cur_lr:.2e} | {step_ms/1000:.2f}s/step",
                        flush=True,
                    )

            do_eval = (step % args.eval_every == 0) or (step == args.steps)
            if do_eval:
                if device.type == "mps":
                    torch.mps.empty_cache()
                if args.train_mask_only:
                    # Baselines are 100% frozen & unchanged from Step 0; only evaluate mask suite!
                    t_me = time.perf_counter()
                    m_res = evaluate_ink_mask_suite(
                        model, all_val_for_mask, real_probes, step=step, run_dir=run_dir, device=device, use_bf16=use_bf16, save_snapshots=True
                    )
                    val_rec = {
                        "type": "val",
                        "step": int(step),
                        "ts": _now_iso(),
                        "eval_sec": round(time.perf_counter() - t_me, 2),
                        "val_loss": m_res.get("mask_loss", 0.0),
                        "overall": val0["overall"],
                        "layout": val0["layout"],
                        "hebrew": val0["hebrew"],
                        "other": val0["other"],
                        "marginalia": val0.get("marginalia", {}),
                        "bleed": val0.get("bleed", {}),
                        "pure_neg": val0.get("pure_neg", {}),
                        "ink_mask": m_res,
                    }
                else:
                    val_rec = evaluate_and_snapshot(
                        model,
                        val_samples,
                        real_probes,
                        step=step,
                        run_dir=run_dir,
                        device=device,
                        use_bf16=use_bf16,
                        max_val_lines=args.max_val_lines,
                        save_snapshots=True,
                        marginalia_samples=marginalia_val_samples,
                        bleed_samples=bleed_val_samples,
                    )
                    if enable_ink_mask:
                        val_rec["ink_mask"] = evaluate_ink_mask_suite(
                            model, all_val_for_mask, real_probes, step=step, run_dir=run_dir, device=device, use_bf16=use_bf16, save_snapshots=True
                        )
                sx_val = model.stem_extra_weight_norm()
                if sx_val is not None:
                    val_rec["stem_extra_norm"] = round(sx_val, 5)
                _append_jsonl(metrics_path, val_rec)
                latest_val = val_rec

                model.save_pretrained(ckpt_dir, filename="latest.safetensors")
                _save_trainer_state(step)
                if durable_steps and step == args.steps:
                    model.save_pretrained(ckpt_dir, filename=f"step_{step:06d}.safetensors")
                im_m = val_rec.get("ink_mask") or {}
                cur_miou = im_m.get("mask_iou")
                cur_mloss = im_m.get("mask_loss")
                cur_f1 = val_rec["overall"].get("f1")
                cur_heb = val_rec["hebrew"].get("f1")
                cur_marg = (val_rec.get("marginalia") or {}).get("f1")
                cur_marg_loss = (val_rec.get("marginalia") or {}).get("val_loss")
                cur_bleed = (val_rec.get("bleed") or {}).get("f1")
                cur_bleed_fp = (val_rec.get("bleed") or {}).get("neg_fp_lines")
                cur_vloss = val_rec.get("val_loss")
                cur_tau = val_rec["overall"].get("kendall_tau")
                improved = False
                if args.train_mask_only:
                    if cur_miou is not None and float(cur_miou) > best_mask_iou + 0.002:
                        improved = True
                    if cur_mloss is not None and float(cur_mloss) < best_mask_loss - 0.003:
                        improved = True
                    if cur_miou is not None and float(cur_miou) > best_mask_iou:
                        best_mask_iou = float(cur_miou)
                        model.save_pretrained(ckpt_dir, filename="best_mask.safetensors")
                    if cur_mloss is not None and float(cur_mloss) < best_mask_loss:
                        best_mask_loss = float(cur_mloss)
                    print(
                        f"[ORLI-FT] MASK VAL step {step:4d} | mask_loss={cur_mloss} (best={best_mask_loss:.4f}) | "
                        f"IoU={cur_miou} (best={best_mask_iou:.4f}) | F1={im_m.get('mask_f1')} | "
                        f"Bleed IoU={im_m.get('bleed_mask_iou')} negFPR={im_m.get('bleed_neg_fpr')} | "
                        f"PureNegFPR={im_m.get('pure_neg_fpr')} ({val_rec['eval_sec']}s)",
                        flush=True,
                    )
                else:
                    layout_f1 = val_rec["layout"].get("f1")
                    if layout_f1 is not None and (best_layout_f1 is None or layout_f1 > best_layout_f1):
                        best_layout_f1 = layout_f1
                        improved = True
                        model.save_pretrained(ckpt_dir, filename="best_layout.safetensors")
                    if cur_miou is not None and float(cur_miou) > best_mask_iou:
                        best_mask_iou = float(cur_miou)
                        model.save_pretrained(ckpt_dir, filename="best_mask.safetensors")
                    if cur_mloss is not None and float(cur_mloss) < best_mask_loss:
                        best_mask_loss = float(cur_mloss)
                    if cur_f1 is not None and float(cur_f1) > best_val_f1 + 1e-3:
                        improved = True
                    if cur_f1 is not None and float(cur_f1) > best_val_f1:
                        best_val_f1 = float(cur_f1)
                        model.save_pretrained(ckpt_dir, filename="best.safetensors")
                    if cur_heb is not None and float(cur_heb) > best_hebrew_f1 + 1e-3:
                        improved = True
                    if cur_heb is not None and float(cur_heb) > best_hebrew_f1:
                        best_hebrew_f1 = float(cur_heb)
                        model.save_pretrained(ckpt_dir, filename="best_hebrew.safetensors")
                    if cur_marg is not None and float(cur_marg) > best_marg_f1 + 1e-3:
                        improved = True
                    if cur_marg is not None and float(cur_marg) > best_marg_f1:
                        best_marg_f1 = float(cur_marg)
                        model.save_pretrained(ckpt_dir, filename="best_marginalia.safetensors")
                    if cur_bleed is not None and float(cur_bleed) > best_bleed_f1 + 1e-3:
                        improved = True
                    if cur_bleed is not None and float(cur_bleed) > best_bleed_f1:
                        best_bleed_f1 = float(cur_bleed)
                        model.save_pretrained(ckpt_dir, filename="best_bleed.safetensors")
                    if cur_vloss is not None and float(cur_vloss) < best_val_loss - 0.005:
                        improved = True
                        best_val_loss = float(cur_vloss)
                    if cur_tau is not None and float(cur_tau) > best_tau + 0.005:
                        improved = True
                        best_tau = float(cur_tau)
                    m_info = f" | Mask IoU={cur_miou} (best={best_mask_iou:.4f})" if enable_ink_mask else ""
                    print(
                        f"[ORLI-FT] VAL step {step:4d} | val_loss={val_rec['val_loss']:.4f} | "
                        f"Overall F1={cur_f1} (best={best_val_f1:.4f}) | Hebrew F1={cur_heb} (best={best_hebrew_f1:.4f}) | "
                        f"Other F1={val_rec['other'].get('f1')} | Layout F1={layout_f1} | Marg F1={cur_marg} (best={best_marg_f1:.4f}, loss={cur_marg_loss}) | "
                        f"Bleed F1={cur_bleed} (best={best_bleed_f1:.4f}, negFP={cur_bleed_fp}){m_info} | "
                        f"tau={cur_tau} | EOS={val_rec['overall'].get('eos_rate')} ({val_rec['eval_sec']}s)",
                        flush=True,
                    )

                if step >= args.min_steps:
                    if improved:
                        evals_no_improve = 0
                    else:
                        evals_no_improve += 1

                if args.early_stop_patience > 0 and step >= args.min_steps and evals_no_improve >= args.early_stop_patience:
                    converged = True
                    print(
                        f"[ORLI-FT] Early stopping: converged at step {step} "
                        f"({evals_no_improve} evals without improvement).",
                        flush=True,
                    )
                    _write_status("running", step, samples_seen, ema_step_ms, cur_lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)
                    break

            _write_status("running", step, samples_seen, ema_step_ms, cur_lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)

        final_state = "stopped" if (stop_requested and not converged) else "completed"
        _write_status(final_state, step, samples_seen, ema_step_ms, args.lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)
        print(f"[ORLI-FT] Finished ({final_state}) at step {step}. Artifacts: {run_dir}", flush=True)
        return 0
    except Exception as exc:
        _write_status("failed", step, samples_seen, ema_step_ms, args.lr, best_val_f1, best_hebrew_f1, latest_train, latest_val)
        print(f"[ORLI-FT] FAILED at step {step}: {exc!r}", flush=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
