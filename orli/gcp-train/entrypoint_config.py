"""Pure argument construction for the ORLI Cloud Run L4 training entrypoint."""
from __future__ import annotations

import os
from pathlib import Path
import re

WEIGHTS_REF = re.compile(
    r"(?:pretrained/[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.safetensors"
    r"|[A-Za-z0-9][A-Za-z0-9_-]{0,79}/checkpoints/"
    r"(?:best|best_mask|best_layout|best_hebrew|best_bleed|best_marginalia|latest|step_[0-9]{6})\.safetensors)\Z"
)

DEFAULT_PRETRAINED_REF = "pretrained/orli_base.safetensors"

# Default ORLI v4.1 (Option B) hyperparameters for NVIDIA L4 Cloud Run training.
ORLI_DEFAULTS: dict[str, tuple[str, type, str]] = {
    "IMAGE_SIZE": ("--image-size", str, "1920x1440"),
    "PRECISION": ("--precision", str, "bf16"),
    "BATCH_SIZE": ("--batch-size", int, "1"),
    "GRAD_ACCUM": ("--grad-accum", int, "4"),
    "NUM_WORKERS": ("--num-workers", int, "4"),
    "LR": ("--lr", float, "0.00003"),
    "MIN_LR_RATIO": ("--min-lr-ratio", float, "0.15"),
    "WARMUP_STEPS": ("--warmup-steps", int, "30"),
    "REG_LR_MULT": ("--reg-lr-mult", float, "2.5"),
    "ENCODER_LR_MULT": ("--encoder-lr-mult", float, "0.25"),
    "STEM_EXTRA_LR_MULT": ("--stem-extra-lr-mult", float, "3.0"),
    "MASK_LR_MULT": ("--mask-lr-mult", float, "10.0"),
    "ENCODER_INPUT_MODE": ("--encoder-input-mode", str, "rlum9ch"),
    "MASK_STEM_MODE": ("--mask-stem-mode", str, "rlum_ms"),
    "ENCODER_FREEZE": ("--encoder-freeze", str, "deep"),
    "MASK_LOSS_WEIGHT": ("--mask-loss-weight", float, "0.5"),
    "MASK_LOSS_WARMUP_STEPS": ("--mask-loss-warmup-steps", int, "50"),
    "HEBREW_RATIO": ("--hebrew-ratio", float, "0.70"),
    "LAYOUT_RATIO": ("--layout-ratio", float, "0.20"),
    "PURE_NEG_RATIO": ("--pure-neg-ratio", float, "0.02"),
    "MARGINALIA_RATIO": ("--marginalia-ratio", float, "0.12"),
    "HEAVY_BLEED_RATIO": ("--heavy-bleed-ratio", float, "0.18"),
    "FAINT_INK_RATIO": ("--faint-ink-ratio", float, "0.18"),
    "SHADOW_AUG_RATIO": ("--shadow-aug-ratio", float, "0.25"),
    "EVAL_EVERY": ("--eval-every", int, "100"),
    "MAX_VAL_LINES": ("--max-val-lines", int, "96"),
    "SEED": ("--seed", int, "42"),
}

ORLI_BOOL_DEFAULTS: dict[str, tuple[str, str, bool]] = {
    "ENABLE_INK_MASK": ("--enable-ink-mask", "--no-enable-ink-mask", True),
    "DETACH_MASK_NECK": ("--detach-mask-neck", "--no-detach-mask-neck", True),
    "TRAIN_MASK_ONLY": ("--train-mask-only", "--no-train-mask-only", False),
    "GRAD_CHECKPOINT": ("--grad-checkpoint", "--no-grad-checkpoint", True),
}


def parse_bool(raw: str | bool | None, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def weights_path(ref: str, mount: Path) -> Path:
    if not WEIGHTS_REF.fullmatch(ref):
        raise ValueError(
            "Weights ref must be pretrained/<name>.safetensors or "
            "RUN_ID/checkpoints/{best|best_mask|best_layout|best_hebrew|best_bleed|best_marginalia|latest|step_NNNNNN}.safetensors"
        )
    rel = Path(ref) if ref.startswith("pretrained/") else (Path("runs") / ref)
    path = mount / rel
    if not path.is_file():
        raise FileNotFoundError(f"Weights not found on GCS mount: {path}")
    return path


def orli_args(
    run_id: str,
    steps: int,
    mount: Path,
    resume: bool,
    env: dict[str, str] | None = None,
) -> list[str]:
    env = os.environ if env is None else env
    init_ref = env.get("ORLI_INIT_WEIGHTS") or DEFAULT_PRETRAINED_REF
    pretrained = weights_path(init_ref, mount)

    argv = [
        "--run-name", run_id,
        "--runs-dir", str(mount / "runs"),
        "--pretrained", str(pretrained),
        "--device", "cuda",
        "--steps", str(int(steps)),
        "--early-stop-patience", "0",
    ]
    for key, (flag, converter, default) in ORLI_DEFAULTS.items():
        raw = env.get(f"ORLI_{key}", default)
        argv.extend([flag, str(converter(raw))])
    for key, (pos_flag, neg_flag, default) in ORLI_BOOL_DEFAULTS.items():
        val = parse_bool(env.get(f"ORLI_{key}"), default)
        argv.append(pos_flag if val else neg_flag)

    probe_ref = env.get("ORLI_LAYOUT_PROBE", "probes/w_n3.jpeg")
    if probe_ref:
        probe_path = mount / probe_ref
        if probe_path.is_file():
            argv.extend(["--layout-probe", str(probe_path)])

    if resume:
        argv.extend(["--resume", str(mount / "runs" / run_id)])
    return argv
