"""One Cloud Run L4 GPU task for Orient Heb training. /mnt/orli is a writable GCS FUSE mount."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import torch

from document_synth.synth import _hebrew_font_catalog, _system_font_catalog

MOUNT = Path("/mnt/orli")
RUN_ID = os.environ["ORIENT_RUN_ID"]
STEPS = int(os.environ.get("ORIENT_STEPS", "1500"))
RUN_DIR = MOUNT / "orient_heb_runs" / RUN_ID


def _env(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else default


def run() -> None:
    if not MOUNT.is_dir():
        raise RuntimeError("Cloud Storage volume /mnt/orli is not mounted")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device; refusing CPU fallback")
    gpu = torch.cuda.get_device_name(0)
    if "L4" not in gpu:
        raise RuntimeError(f"Expected NVIDIA L4, found {gpu}")

    fonts = _system_font_catalog()
    heb_hand, heb_all = _hebrew_font_catalog()
    if not heb_hand:
        raise RuntimeError("Bundled Hebrew handwriting fonts are missing")

    print(
        json.dumps(
            {
                "gpu": gpu,
                "cuda": torch.version.cuda,
                "torch": torch.__version__,
                "cpu_count": os.cpu_count(),
                "hebrew_hand_fonts": len(heb_hand),
                "hebrew_all_fonts": len(heb_all),
                "font_counts": {k: len(v) for k, v in fonts.items()},
                "run_id": RUN_ID,
                "steps": STEPS,
            }
        ),
        flush=True,
    )

    status_path = RUN_DIR / "status.json"
    if status_path.exists():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
            if st.get("state") == "completed" and int(st.get("step", 0)) >= STEPS:
                print(f"Already completed: {RUN_ID}", flush=True)
                return
        except (OSError, ValueError):
            pass

    argv = [
        "--run-dir", str(RUN_DIR),
        "--device", "cuda",
        "--precision", _env("ORIENT_PRECISION", "bf16"),
        "--pretrained",
        "--backbone", _env("ORIENT_BACKBONE", "convnextv2_atto"),
        "--detail-backbone", _env("ORIENT_DETAIL_BACKBONE", "convnextv2_nano"),
        "--glance-size", _env("ORIENT_GLANCE_SIZE", "768"),
        "--detail-size", _env("ORIENT_DETAIL_SIZE", "1280"),
        "--crop-size", _env("ORIENT_CROP_SIZE", "192"),
        "--batch-size", _env("ORIENT_BATCH_SIZE", "4"),
        "--grad-accum", _env("ORIENT_GRAD_ACCUM", "2"),
        "--num-workers", _env("ORIENT_NUM_WORKERS", "4"),
        "--steps", str(STEPS),
        "--warmup-steps", _env("ORIENT_WARMUP_STEPS", "80"),
        "--lr", _env("ORIENT_LR", "3e-4"),
        "--backbone-lr-mult", _env("ORIENT_BACKBONE_LR_MULT", "0.4"),
        "--drop-glance-prob", _env("ORIENT_DROP_GLANCE_PROB", "0.45"),
        "--drop-detail-prob", _env("ORIENT_DROP_DETAIL_PROB", "0.10"),
        "--drop-margin-prob", _env("ORIENT_DROP_MARGIN_PROB", "0.35"),
        "--lambda-glance", _env("ORIENT_LAMBDA_GLANCE", "0.35"),
        "--lambda-detail", _env("ORIENT_LAMBDA_DETAIL", "0.55"),
        "--lambda-scale", _env("ORIENT_LAMBDA_SCALE", "0.60"),
        "--lambda-char", _env("ORIENT_LAMBDA_CHAR", "0.40"),
        "--hebrew-hand-ratio", _env("ORIENT_HEBREW_HAND_RATIO", "0.86"),
        "--pure-neg-ratio", _env("ORIENT_PURE_NEG_RATIO", "0.02"),
        "--heavy-bleed-ratio", _env("ORIENT_HEAVY_BLEED_RATIO", "0.25"),
        "--faint-ink-ratio", _env("ORIENT_FAINT_INK_RATIO", "0.14"),
        "--val-pages", _env("ORIENT_VAL_PAGES", "64"),
        "--snap-probes", _env("ORIENT_SNAP_PROBES", "6"),
        "--log-every", _env("ORIENT_LOG_EVERY", "20"),
        "--val-every", _env("ORIENT_VAL_EVERY", "100"),
        "--seed", _env("ORIENT_SEED", "42"),
    ]
    if _env("ORIENT_PAIRED_4ROT", "1") in ("0", "false", "False"):
        argv.append("--no-paired-4rot")
    else:
        argv.append("--paired-4rot")

    monitor_dir = MOUNT / "orient_heb_monitor"
    if monitor_dir.is_dir() and any(monitor_dir.glob("*.jpg")):
        argv.extend(["--monitor-donated-dir", str(monitor_dir)])

    latest_ckpt = RUN_DIR / "checkpoints" / "latest"
    if (latest_ckpt / "model.safetensors").is_file():
        argv.extend(["--resume", str(latest_ckpt)])

    from orient_heb.train import main

    started = time.monotonic()
    rc = main(argv)
    print(f"Orient Heb L4 training wall time: {time.monotonic() - started:.1f}s (rc={rc})", flush=True)
    if rc != 0:
        raise RuntimeError(f"orient_heb.train returned non-zero exit code {rc}")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Orient Heb Cloud Run task failed: {exc!r}", file=sys.stderr, flush=True)
        raise
