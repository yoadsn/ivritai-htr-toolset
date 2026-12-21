"""Evaluate an Orient Heb checkpoint on the frozen 45×4 = 180 human-verified donated gate.

Reports Fused vs. Glance-only vs. Detail-only accuracy, per-class recall, confusion matrix,
failure cases, and median latency (ms/page). Treat this benchmark strictly as a frozen
zero-shot / regression gate — do NOT tune thresholds or temperature on it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from orient_heb.data import DEFAULT_DONATED_MANIFEST, iter_verified_donated_eval
from orient_heb.model import CW_DEGREES, OrientHebModel, pick_device


def evaluate_donated_gate(
    checkpoint: str | Path,
    *,
    manifest_path: str | Path = DEFAULT_DONATED_MANIFEST,
    donated_dir: str | Path | None = None,
    device: str = "auto",
    precision: str = "bf16",
    tta_mode: str = "auto",
    detail_max_side: int = 1536,
) -> dict[str, Any]:
    dev = pick_device(device)
    model = OrientHebModel.from_pretrained(checkpoint, device=dev)
    model.eval()

    if precision == "bf16" and dev.type == "cuda" and torch.cuda.is_bf16_supported():
        eval_dtype = torch.bfloat16
    elif precision == "bf16" and dev.type == "mps":
        eval_dtype = torch.bfloat16
    else:
        eval_dtype = torch.float32

    cases = iter_verified_donated_eval(manifest_path, donated_dir=donated_dir)
    if not cases:
        raise RuntimeError("No donated evaluation cases loaded")

    # Warmup once
    model.predict_pil(cases[0]["image"], detail_max_side=detail_max_side, tta_mode=tta_mode, eval_dtype=eval_dtype)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    conf_mat = [[0] * 4 for _ in range(4)]
    fused_ok = 0
    glance_ok = 0
    detail_ok = 0
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    for c in cases:
        t0 = time.perf_counter()
        pred = model.predict_pil(
            c["image"],
            detail_max_side=detail_max_side,
            tta_mode=tta_mode,
            eval_dtype=eval_dtype,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        y = int(c["label"])
        pf = int(pred["class_idx"])
        pg = int(np.argmax([pred["glance_probs"][str(d)] for d in CW_DEGREES]))
        pd = int(np.argmax([pred["detail_probs"][str(d)] for d in CW_DEGREES]))

        conf_mat[y][pf] += 1
        if pf == y:
            fused_ok += 1
        else:
            failures.append(
                {
                    "uid": c["uid"],
                    "target_cw_deg": c["target_cw_deg"],
                    "pred_cw_deg": pred["rot_cw_deg"],
                    "confidence": pred["confidence"],
                    "ink_fraction": pred["ink_fraction"],
                    "tta_used": pred["tta_used"],
                    "probs": pred["probs"],
                    "glance_probs": pred["glance_probs"],
                    "detail_probs": pred["detail_probs"],
                }
            )
        if pg == y:
            glance_ok += 1
        if pd == y:
            detail_ok += 1

    n = len(cases)
    per_deg_recall = {
        str(CW_DEGREES[i]): round(conf_mat[i][i] / max(1, sum(conf_mat[i])), 4) for i in range(4)
    }
    return {
        "checkpoint": str(checkpoint),
        "device": str(dev),
        "eval_dtype": str(eval_dtype).replace("torch.", ""),
        "tta_mode": tta_mode,
        "total_cases": n,
        "fused_acc": round(fused_ok / n, 4),
        "glance_acc": round(glance_ok / n, 4),
        "detail_acc": round(detail_ok / n, 4),
        "fused_correct": fused_ok,
        "glance_correct": glance_ok,
        "detail_correct": detail_ok,
        "per_deg_recall": per_deg_recall,
        "confusion_matrix_cw_0_90_180_270": conf_mat,
        "latency_ms_median": round(float(np.median(latencies_ms)), 1),
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 1),
        "n_failures": len(failures),
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate Orient Heb on frozen 180-sample donated gate")
    p.add_argument("checkpoint", help="Path to saved OrientHebModel directory or model.safetensors")
    p.add_argument("--manifest", default=str(DEFAULT_DONATED_MANIFEST))
    p.add_argument("--donated-dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--tta-mode", default="auto", choices=["off", "auto", "detail", "full"])
    p.add_argument("--detail-max-side", type=int, default=1536)
    p.add_argument("--out", default="", help="Optional JSON path to save full evaluation report")
    args = p.parse_args(argv)

    res = evaluate_donated_gate(
        args.checkpoint,
        manifest_path=args.manifest,
        donated_dir=args.donated_dir,
        device=args.device,
        precision=args.precision,
        tta_mode=args.tta_mode,
        detail_max_side=args.detail_max_side,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    summary = {k: v for k, v in res.items() if k != "failures"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
