"""One Cloud Run GPU task. /mnt/inksep is a writable Cloud Storage FUSE mount."""
import json
import os
from pathlib import Path
import sys
import time

import torch

from document_synth.synth import _exotic_font_catalog, _hebrew_font_catalog, _system_font_catalog
from entrypoint_config import stage1_args, stage2_args

MOUNT = Path("/mnt/inksep")
RUN_ID = os.environ["INKSEP_RUN_ID"]
STEPS = int(os.environ.get("INKSEP_STEPS", "400"))
RUN_DIR = MOUNT / "runs" / RUN_ID


def run():
    stage = os.environ.get("INKSEP_STAGE", "stage2")
    if stage not in ("stage1", "stage2"):
        raise ValueError(f"Unknown INKSEP_STAGE: {stage}")
    if not MOUNT.is_dir():
        raise RuntimeError("Cloud Storage volume /mnt/inksep is not mounted")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device; refusing CPU fallback")
    gpu = torch.cuda.get_device_name(0)
    if "L4" not in gpu:
        raise RuntimeError(f"Expected L4, found {gpu}")
    fonts = _system_font_catalog()
    if not _hebrew_font_catalog()[0] or not fonts["latin_hand"] or not _exotic_font_catalog():
        raise RuntimeError("Bundled training fonts are missing")
    if not list(Path("/app/data").glob("1241-P*.wptt")):
        raise RuntimeError("CASIA training trajectories are missing")
    stage1 = Path("/app/ink_sep/runs/20261209_stage1_v1_ink_region_convnext/checkpoints/best.pt")
    if stage == "stage2" and not stage1.is_file():
        raise RuntimeError("Stage 1 best.pt missing from image")
    print(json.dumps({
        "gpu": gpu, "cuda": torch.version.cuda, "torch": torch.__version__,
        "cpu_count": os.cpu_count(), "font_counts": {k: len(v) for k, v in fonts.items()},
        "run_id": RUN_ID, "steps": STEPS, "stage": stage,
    }), flush=True)

    status_path = RUN_DIR / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text())
            if status.get("state") == "completed" and int(status.get("step", 0)) >= STEPS:
                print(f"Already completed: {RUN_ID}", flush=True)
                return
        except (OSError, ValueError):
            pass
    checkpoint_dir = RUN_DIR / "checkpoints"
    resume = checkpoint_dir.is_dir() and (
        any(checkpoint_dir.glob("step_*.pt")) or (checkpoint_dir / "latest.pt").exists()
    )
    if stage == "stage1":
        from ink_sep.train_stage1 import main
        argv = stage1_args(RUN_ID, STEPS, MOUNT, resume)
    else:
        from ink_sep.train import main
        argv = stage2_args(RUN_ID, STEPS, MOUNT, stage1, resume)
    started = time.monotonic()
    main(argv)
    print(f"Worker training wall time: {time.monotonic() - started:.1f}s", flush=True)
    final = json.loads(status_path.read_text())
    if final.get("state") != "completed" or int(final["step"]) != STEPS:
        raise RuntimeError(f"Run incomplete: {final['state']} at step {final['step']}")
    if not (checkpoint_dir / f"step_{STEPS:06d}.pt").is_file():
        raise RuntimeError("Final durable checkpoint missing")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Cloud Run task failed: {exc!r}", file=sys.stderr, flush=True)
        raise
