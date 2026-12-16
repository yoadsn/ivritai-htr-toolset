"""Pure argument construction for the Cloud Run training entrypoint."""
import os
from pathlib import Path
import re

CHECKPOINT_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}/checkpoints/(?:best|latest|step_[0-9]{6})\.pt\Z")
OVERRIDES = {
    "SEED": ("--seed", int, "111"),
    "LR": ("--lr", float, "0.0006"),
    "MIN_LR": ("--min-lr", float, "0.00002"),
    "WARMUP_STEPS": ("--warmup-steps", int, "80"),
    "CLDICE_START": ("--cldice-start", int, "250"),
    "CLDICE_RAMP": ("--cldice-ramp", int, "250"),
    "VAL_EVERY": ("--val-every", int, "50"),
    "SNAPSHOT_EVERY": ("--snapshot-every", int, "100"),
    "FULL_PAGE_PROB": ("--full-page-prob", float, "0.6"),
    "ROTATION_PROB": ("--rotation-prob", float, "0.5"),
}
STAGE1_OVERRIDES = {
    "SEED": ("--seed", int, "111"),
    "LR": ("--lr", float, "0.00035"),
    "MIN_LR": ("--min-lr", float, "0.000015"),
    "WARMUP_STEPS": ("--warmup-steps", int, "30"),
    "VAL_EVERY": ("--val-every", int, "50"),
    "SNAPSHOT_EVERY": ("--snapshot-every", int, "100"),
    "PAGE_LOSS_WEIGHT": ("--page-loss-weight", float, "0.5"),
    "BATCH_SIZE": ("--batch-size", int, "2"),
    "GRAD_ACCUM": ("--grad-accum", int, "4"),
}


def checkpoint_path(ref: str, mount: Path) -> Path:
    if not CHECKPOINT_REF.fullmatch(ref):
        raise ValueError("Checkpoint must be RUN_ID/checkpoints/{best|latest|step_NNNNNN}.pt")
    path = mount / "runs" / ref
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def stage1_args(run_id: str, steps: int, mount: Path, resume: bool,
                env: dict[str, str] | None = None) -> list[str]:
    env = os.environ if env is None else env
    argv = [
        "--run-id", run_id, "--run-name", "cloudrun-stage1",
        "--runs-dir", str(mount / "runs"), "--device", "cuda", "--steps", str(steps),
        "--num-workers", "4", "--fpn-dim", "128", "--backbone-lr-mult", "0.15",
        "--freeze-backbone-steps", "30", "--eval-max-side", "640",
    ]
    for key, (flag, converter, default) in STAGE1_OVERRIDES.items():
        argv.extend([flag, str(converter(env.get(f"INKSEP_{key}", default)))])
    if resume:
        argv.extend(["--resume", str(mount / "runs" / run_id)])
    return argv


def stage2_args(run_id: str, steps: int, mount: Path, stage1_default: Path, resume: bool,
                env: dict[str, str] | None = None) -> list[str]:
    env = os.environ if env is None else env
    argv = [
        "--run-id", run_id, "--run-name", "cloudrun-stage2", "--runs-dir", str(mount / "runs"),
        "--device", "cuda", "--steps", str(steps), "--size", "384",
        "--batch-size", "2", "--grad-accum", "4", "--num-workers", "4",
        "--local-only", "--conv-padding-mode", "reflect", "--texture-split", "off",
        "--exotic-split", "train", "--page-3d", "auto",
    ]
    for key, (flag, converter, default) in OVERRIDES.items():
        raw = env.get(f"INKSEP_{key}", default)
        argv.extend([flag, str(converter(raw))])
    stage1 = checkpoint_path(env["INKSEP_STAGE1_CKPT"], mount) if env.get("INKSEP_STAGE1_CKPT") else stage1_default
    argv.extend(["--stage1-ckpt", str(stage1)])
    if resume:
        argv.extend(["--resume", str(mount / "runs" / run_id)])
    elif env.get("INKSEP_INIT_WEIGHTS"):
        argv.extend(["--init-weights", str(checkpoint_path(env["INKSEP_INIT_WEIGHTS"], mount))])
    return argv
