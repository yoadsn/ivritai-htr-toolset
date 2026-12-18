"""One Cloud Run L4 GPU task for ORLI training. /mnt/orli is a writable Cloud Storage FUSE mount."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import torch

from document_synth.synth import _exotic_font_catalog, _hebrew_font_catalog, _system_font_catalog
from entrypoint_config import orli_args

MOUNT = Path("/mnt/orli")
RUN_ID = os.environ["ORLI_RUN_ID"]
STEPS = int(os.environ.get("ORLI_STEPS", "1500"))
RUN_DIR = MOUNT / "runs" / RUN_ID


def run() -> None:
    if not MOUNT.is_dir():
        raise RuntimeError("Cloud Storage volume /mnt/orli is not mounted")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device; refusing CPU fallback")
    gpu = torch.cuda.get_device_name(0)
    if "L4" not in gpu:
        raise RuntimeError(f"Expected NVIDIA L4, found {gpu}")

    fonts = _system_font_catalog()
    if not _hebrew_font_catalog()[0] or not fonts["latin_hand"] or not _exotic_font_catalog():
        raise RuntimeError("Bundled training fonts are missing")
    if not list(Path("/app/data").glob("1241-P*.wptt")):
        raise RuntimeError("CASIA training trajectories are missing")

    print(
        json.dumps(
            {
                "gpu": gpu,
                "cuda": torch.version.cuda,
                "torch": torch.__version__,
                "cpu_count": os.cpu_count(),
                "font_counts": {k: len(v) for k, v in fonts.items()},
                "run_id": RUN_ID,
                "steps": STEPS,
                "encoder_input_mode": os.environ.get("ORLI_ENCODER_INPUT_MODE", "rlum9ch"),
                "mask_stem_mode": os.environ.get("ORLI_MASK_STEM_MODE", "rlum_ms"),
            }
        ),
        flush=True,
    )

    status_path = RUN_DIR / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("state") == "completed" and int(status.get("step", 0)) >= STEPS:
                print(f"Already completed: {RUN_ID}", flush=True)
                return
        except (OSError, ValueError):
            pass

    checkpoint_dir = RUN_DIR / "checkpoints"
    resume = checkpoint_dir.is_dir() and (
        any(checkpoint_dir.glob("step_*.safetensors")) or (checkpoint_dir / "latest.safetensors").exists()
    )
    argv = orli_args(RUN_ID, STEPS, MOUNT, resume)

    from orli_ft.train import main

    started = time.monotonic()
    rc = main(argv)
    print(f"Worker training wall time: {time.monotonic() - started:.1f}s (rc={rc})", flush=True)
    if rc != 0:
        raise RuntimeError(f"orli_ft.train returned non-zero exit code {rc}")

    final = json.loads(status_path.read_text(encoding="utf-8"))
    if final.get("state") != "completed" or int(final.get("step", 0)) != STEPS:
        raise RuntimeError(f"Run incomplete: {final.get('state')} at step {final.get('step')}/{STEPS}")
    if not (checkpoint_dir / f"step_{STEPS:06d}.safetensors").is_file():
        raise RuntimeError(f"Final durable checkpoint missing: step_{STEPS:06d}.safetensors")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"ORLI Cloud Run task failed: {exc!r}", file=sys.stderr, flush=True)
        raise
