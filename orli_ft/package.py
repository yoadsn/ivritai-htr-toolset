"""Package an ORLI checkpoint into a self-contained L4/CUDA inference artifact.

Creates a portable artifact directory containing:
  - ``model.safetensors``        Clean weights (bf16 or fp32) with embedded ``orli_config``
  - ``config.json``              Model architecture config
  - ``manifest.json``            Artifact metadata, SHA256 digest, schema versions, L4 runtime defaults
  - ``requirements-infer.txt``   Minimal inference-only dependencies (zero Kraken / Lightning / ink_sep)
  - ``Dockerfile.infer``         Ready-to-build NVIDIA CUDA L4 inference server image
  - ``Dockerfile.infer.dockerignore`` Minimal Docker context for inference

Example:
  .venv/bin/python -m orli_ft.package \
    --checkpoint orli_ft/runs/orli-v6-calibrated-1500/checkpoints/best.safetensors \
    --out dist/orli-v6-cutout \
    --dtype bf16
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from typing import Any

from safetensors.torch import save_file as save_safetensors
import torch

from orli_ft.model import OrliModel
from orli_ft.pipeline import SCHEMA_ALIGNED, SCHEMA_CUTOUTS

DEFAULT_BEST_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "runs"
    / "orli-v6-calibrated-1500"
    / "checkpoints"
    / "best.safetensors"
)

REQUIREMENTS_INFER = """# Minimal inference-only dependencies for orli_ft (NVIDIA L4/CUDA, MPS, CPU)
# Zero Kraken, zero PyTorch Lightning, zero ink_sep dependencies.
torch>=2.4.0
timm==1.0.32
safetensors==0.5.3
numpy==2.1.3
scipy==1.14.1
pillow==11.1.0
"""

DOCKERFILE_INFER = """# Standalone ORLI v6 Align + Line Cutouts inference server for NVIDIA L4 (Ada Lovelace, CUDA 12.x)
# Build from the repository root after packaging the artifact:
#   docker build --platform linux/amd64 -f <artifact_dir>/Dockerfile.infer -t orli-htr-server:latest .
# Run on an NVIDIA L4 GPU (or Cloud Run L4 service):
#   docker run --gpus all -p 8080:8080 -e ORLI_API_KEY=<secret> orli-htr-server:latest

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    ORLI_ARTIFACT_PATH=/app/artifact \\
    ORLI_DEVICE=cuda \\
    ORLI_PRECISION=bf16 \\
    ORLI_HOST=0.0.0.0 \\
    PORT=8080 \\
    ORLI_MAX_BODY_BYTES=33554432

WORKDIR /app

# Install minimal inference dependencies matching the verified L4 CUDA runtime
RUN pip install --no-cache-dir \\
    numpy==2.1.3 \\
    scipy==1.14.1 \\
    pillow==11.1.0 \\
    timm==1.0.32 \\
    safetensors==0.5.3

ARG SOURCE_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="${SOURCE_GIT_SHA}"

# Copy only the standalone inference modules (no training data, no ink_sep, no Kraken)
COPY orli_ft/__init__.py /app/orli_ft/__init__.py
COPY orli_ft/model.py /app/orli_ft/model.py
COPY orli_ft/seam_polygon.py /app/orli_ft/seam_polygon.py
COPY orli_ft/pipeline.py /app/orli_ft/pipeline.py
COPY orli_ft/server.py /app/orli_ft/server.py
COPY orli_ft/core /app/orli_ft/core
COPY orient_heb/__init__.py /app/orient_heb/__init__.py
COPY orient_heb/model.py /app/orient_heb/model.py
COPY LICENSE THIRD_PARTY_NOTICES.md /app/
COPY LICENSES /app/LICENSES

# Copy the packaged model artifact directory
ARG ARTIFACT_DIR=__ARTIFACT_DIR__
COPY ${ARTIFACT_DIR} /app/artifact

EXPOSE 8080

CMD ["python", "-m", "orli_ft.server", "--artifact", "/app/artifact", "--device", "cuda", "--precision", "bf16", "--warmup"]
"""

DOCKERIGNORE_INFER = """# Generated inference-only context: never send training assets or donated images.
**
!orli_ft/
!orli_ft/__init__.py
!orli_ft/model.py
!orli_ft/seam_polygon.py
!orli_ft/pipeline.py
!orli_ft/server.py
!orli_ft/core/
!orli_ft/core/**
!orient_heb/
!orient_heb/__init__.py
!orient_heb/model.py
!LICENSE
!THIRD_PARTY_NOTICES.md
!LICENSES/
!LICENSES/**
__ARTIFACT_RULES__
**/__pycache__/**
**/*.pyc
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonicalize_safetensors_header(path: Path) -> None:
    """Sort JSON header keys for stable bytes across safetensors save processes.

    safetensors stores tensor offsets relative to the data section, so the
    header can be rewritten without changing any tensor bytes or offsets.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with path.open("rb") as source:
            header_len = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(header_len))
            canonical = json.dumps(
                header, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            canonical += b" " * (-len(canonical) % 8)
            with tmp.open("wb") as dest:
                dest.write(struct.pack("<Q", len(canonical)))
                dest.write(canonical)
                shutil.copyfileobj(source, dest, length=1024 * 1024)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _extract_run_provenance(ckpt_path: Path) -> dict[str, Any]:
    """Collect run provenance & checkpoint-matched metrics from ``status.json`` / ``metrics.jsonl``."""
    provenance: dict[str, Any] = {"source_checkpoint": str(ckpt_path)}
    run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == "checkpoints" else ckpt_path.parent
    status_file = run_dir / "status.json"
    st: dict[str, Any] = {}
    if status_file.is_file():
        try:
            st = json.loads(status_file.read_text(encoding="utf-8"))
            provenance["run_name"] = st.get("run_name") or run_dir.name
        except Exception:
            st = {}

    metrics_file = run_dir / "metrics.jsonl"
    val_rows: list[dict[str, Any]] = []
    if metrics_file.is_file():
        try:
            for line in metrics_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("type") == "val":
                    val_rows.append(rec)
        except Exception:
            val_rows = []

    matched: dict[str, Any] | None = None
    name = ckpt_path.name
    if val_rows:
        if name == "best.safetensors":
            matched = max(val_rows, key=lambda r: float((r.get("overall") or {}).get("f1", -1.0)))
        elif name == "best_mask.safetensors":
            mask_rows = [r for r in val_rows if isinstance(r.get("ink_mask"), dict)]
            if mask_rows:
                matched = max(mask_rows, key=lambda r: float((r.get("ink_mask") or {}).get("mask_iou", -1.0)))
        elif name == "best_hebrew.safetensors":
            matched = max(val_rows, key=lambda r: float((r.get("hebrew") or {}).get("f1", -1.0)))
        elif name == "best_layout.safetensors":
            matched = max(val_rows, key=lambda r: float((r.get("layout") or {}).get("f1", -1.0)))
        elif name == "latest.safetensors":
            matched = val_rows[-1]

    if matched is not None:
        provenance["checkpoint_step"] = int(matched.get("step", 0))
        summary_metrics: dict[str, Any] = {}
        for k in ("overall", "hebrew", "other", "layout", "marginalia", "bleed", "pure_neg"):
            v = matched.get(k)
            if isinstance(v, dict):
                summary_metrics[k] = {
                    mk: mv
                    for mk, mv in v.items()
                    if mk in ("f1", "precision", "recall", "kendall_tau", "eos_rate", "neg_fp_lines", "fp_lines")
                }
        if isinstance(matched.get("ink_mask"), dict):
            summary_metrics["ink_mask"] = dict(matched["ink_mask"])
        provenance["checkpoint_metrics"] = summary_metrics
    elif st:
        provenance["checkpoint_step"] = st.get("best_mask_step") or st.get("best_step") or st.get("step")
        provenance["checkpoint_metrics"] = st.get("best_mask_metrics") or st.get("best_metrics") or {}

    return provenance


def package_artifact(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    artifact_id: str = "orli-hebrew-v6-cutout",
    version: str = "6.0.0",
    dtype: str = "bf16",
    image_size: tuple[int, int] = (1920, 1440),
    orient_checkpoint: str | Path | None = None,
    orient_artifact_id: str | None = None,
    orient_tta_mode: str = "auto",
) -> dict[str, Any]:
    """Export a clean, self-contained inference artifact directory from a trained checkpoint."""
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load model cleanly on CPU and strip any runtime buffers / KV caches
    model = OrliModel.from_pretrained(ckpt_path, image_size=image_size, device="cpu")
    model.eval()
    model.delete_caches()

    target_dtype = torch.bfloat16 if dtype.lower() in ("bf16", "bfloat16") else torch.float32
    state = {
        k: (
            v.detach().to(device="cpu", dtype=target_dtype).contiguous()
            if v.is_floating_point()
            else v.detach().to(device="cpu").contiguous()
        )
        for k, v in model.state_dict().items()
    }

    weights_path = out / "model.safetensors"
    save_safetensors(
        state,
        str(weights_path),
        metadata={
            "orli_config": json.dumps(model.config.to_dict()),
            "artifact_id": artifact_id,
            "artifact_version": version,
            "weight_dtype": dtype.lower(),
        },
    )
    _canonicalize_safetensors_header(weights_path)

    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(model.config.to_dict(), indent=2), encoding="utf-8")

    provenance = _extract_run_provenance(ckpt_path)

    total_params = sum(p.numel() for p in model.parameters())
    mask_params = sum(p.numel() for p in model.nn["ink_mask_head"].parameters()) if model.enable_ink_mask else 0
    stem0 = getattr(model.nn["encoder"], "stem_0", None)
    rlum_extra_params = (
        sum(p.numel() for p in stem0.extra_conv.parameters())
        if (stem0 is not None and hasattr(stem0, "extra_conv"))
        else 0
    )

    orient_manifest: dict[str, Any] | None = None
    if orient_checkpoint is not None and str(orient_checkpoint).strip():
        from orient_heb.model import OrientHebModel

        o_ckpt = Path(orient_checkpoint)
        if not o_ckpt.exists():
            raise FileNotFoundError(f"Orient Heb checkpoint not found: {o_ckpt}")
        o_model = OrientHebModel.from_pretrained(o_ckpt, device="cpu")
        o_model.eval()
        o_out = out / "orient_heb"
        o_out.mkdir(parents=True, exist_ok=True)
        o_state = {
            k: (
                v.detach().to(device="cpu", dtype=target_dtype).contiguous()
                if v.is_floating_point()
                else v.detach().to(device="cpu").contiguous()
            )
            for k, v in o_model.state_dict().items()
        }
        o_id = orient_artifact_id
        if not o_id:
            p_res = o_ckpt.resolve()
            if p_res.is_file():
                p_res = p_res.parent
            o_id = f"{p_res.parent.parent.name}/{p_res.name}" if p_res.parent.name == "checkpoints" else p_res.name
        o_weights = o_out / "model.safetensors"
        save_safetensors(
            o_state,
            str(o_weights),
            metadata={
                "orient_heb_config": json.dumps(o_model.config.to_dict()),
                "artifact_id": str(o_id),
                "weight_dtype": dtype.lower(),
            },
        )
        _canonicalize_safetensors_header(o_weights)
        (o_out / "config.json").write_text(json.dumps(o_model.config.to_dict(), indent=2), encoding="utf-8")
        orient_manifest = {
            "artifact_id": str(o_id),
            "weights_file": "orient_heb/model.safetensors",
            "weights_sha256": _sha256_file(o_weights),
            "weights_size_mb": round(o_weights.stat().st_size / (1024 * 1024), 2),
            "weight_dtype": "bfloat16" if target_dtype == torch.bfloat16 else "float32",
            "tta_mode": str(orient_tta_mode),
            "total_params": int(sum(p.numel() for p in o_model.parameters())),
            "backbone_name": str(o_model.config.backbone_name),
            "detail_backbone_name": str(o_model.config.detail_backbone_name),
            "source_checkpoint": str(o_ckpt),
        }

    manifest: dict[str, Any] = {
        "artifact_id": artifact_id,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "weights_file": "model.safetensors",
        "weights_sha256": _sha256_file(weights_path),
        "weights_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 2),
        "weight_dtype": "bfloat16" if target_dtype == torch.bfloat16 else "float32",
        "enable_ink_mask": bool(model.enable_ink_mask),
        "encoder_input_mode": str(model.config.encoder_input_mode),
        "mask_stem_mode": str(model.config.mask_stem_mode),
        "total_params": int(total_params),
        "rlum_extra_params": int(rlum_extra_params),
        "mask_head_params": int(mask_params),
        "image_size": list(image_size),
        "recommended_runtime": {
            "gpu": "NVIDIA L4 (24 GB, Ada Lovelace)",
            "device": "cuda",
            "precision": "bf16",
            "max_lines": 64,
        },
        "supported_pipelines": {
            "align": {
                "endpoint": "POST /v1/align",
                "input": "image + sample-page/1.0 target labels JSON",
                "output_schema": SCHEMA_ALIGNED,
            },
            "cutouts": {
                "endpoint": "POST /v1/cutouts",
                "input": "unlabeled image (no page/areas/labels)",
                "output_schema": SCHEMA_CUTOUTS,
            },
        },
        "provenance": provenance,
    }
    if orient_manifest is not None:
        manifest["orient_heb"] = orient_manifest
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "requirements-infer.txt").write_text(REQUIREMENTS_INFER, encoding="utf-8")

    try:
        rel_art = str(out.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        rel_art = str(out)
    (out / "Dockerfile.infer").write_text(DOCKERFILE_INFER.replace("__ARTIFACT_DIR__", rel_art), encoding="utf-8")
    # Dockerfile-specific ignore takes precedence over the repository's GCP
    # training context. Admit every ancestor of the artifact, but nothing else.
    parents = Path(rel_art).parts
    artifact_rules = "\n".join(
        [f"!{'/'.join(parents[:index])}/" for index in range(1, len(parents) + 1)]
        + [f"!{rel_art}/**"]
    )
    (out / "Dockerfile.infer.dockerignore").write_text(
        DOCKERIGNORE_INFER.replace("__ARTIFACT_RULES__", artifact_rules) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Package ORLI checkpoint into a portable L4/CUDA inference artifact")
    p.add_argument("--checkpoint", default=str(DEFAULT_BEST_CHECKPOINT), help="Source .safetensors checkpoint")
    p.add_argument("--out", default="dist/orli-v6-cutout", help="Output artifact directory")
    p.add_argument("--artifact-id", default="orli-hebrew-v6-cutout")
    p.add_argument("--version", default="6.0.0")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="Saved tensor dtype (bf16 halves disk/cold-start size)")
    p.add_argument("--orient-checkpoint", default="", help="Optional OrientHebModel checkpoint dir/.safetensors to bundle under <out>/orient_heb/")
    p.add_argument("--orient-artifact-id", default="", help="Optional OrientHebModel artifact identifier")
    p.add_argument("--orient-tta", default="auto", choices=["off", "auto", "detail", "full"], help="Default OrientHebModel TTA mode")
    args = p.parse_args(argv)

    manifest = package_artifact(
        args.checkpoint,
        args.out,
        artifact_id=args.artifact_id,
        version=args.version,
        dtype=args.dtype,
        orient_checkpoint=args.orient_checkpoint or None,
        orient_artifact_id=args.orient_artifact_id or None,
        orient_tta_mode=args.orient_tta,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
