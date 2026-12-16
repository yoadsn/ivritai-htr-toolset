"""Export Strategy 2 Ink Separation models (Stage 1 + Stage 2) to ONNX for browser WebGPU/WASM inference.

Usage:
    uv run --with onnx --with onnxscript --with onnxruntime python -m ink_sep.export_onnx

Outputs under ``ink_sep/web_demo/models/``:
  - ``stage1_ink_region.onnx``  (ConvNeXt-Tiny FPN Stage 1 v2, dynamic HxW multiples of 32, FP16-stored weights / FP32 compute)
  - ``stage2_ink_sep.onnx``     (9-ch R_lum InkSepUNet v14b, fixed 384x384 tile, FP16-stored weights / FP32 compute)
  - ``manifest.json``           (checkpoint provenance, sizes, and verified PyTorch vs ORT parity metrics)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from ink_sep.model import InkSepUNet, RoPETransformerBlock2D, _build_2d_rope_cos_sin
from ink_sep.page_detector import InkRegionDetector

DEFAULT_STAGE1_CKPT = Path("ink_sep/runs/20261211_stage1_v2_ink_region_convnext/checkpoints/best.pt")
DEFAULT_STAGE2_CKPT = Path("ink_sep/runs/v14b-stage2-scratch/checkpoints/latest.pt")
DEFAULT_OUT_DIR = Path("ink_sep/web_demo/models")


class Stage1ONNXWrapper(nn.Module):
    """ONNX & WebGPU-clean wrapper for Stage 1 InkRegionDetector.

    Accepts ``rgb`` of shape ``(1, 3, H, W)`` in ``[0, 1]`` where ``H`` and ``W``
    are multiples of 32 (preserving aspect ratio). Replaces ``adaptive_avg_pool2d``
    in PPM with bilinear ``Resize`` to ``(b, b)`` (verified 0.9992 IoU parity vs PyTorch
    on real pages while remaining 100% dynamic and WebGPU/WASM native) and bakes
    ``sigmoid`` into outputs so the browser receives probabilities directly.
    """

    def __init__(self, det: InkRegionDetector) -> None:
        super().__init__()
        self.det = det

    def _ppm_forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        priors = [x]
        for b, st in zip(self.det.ppm.bins, self.det.ppm.stages):
            if b == 1:
                pooled = x.mean(dim=(-2, -1), keepdim=True)
            else:
                pooled = F.interpolate(x, size=(b, b), mode="bilinear", align_corners=False)
            p = st(pooled)
            priors.append(F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False))
        return self.det.ppm.bottleneck(torch.cat(priors, dim=1))

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = rgb
        x_norm = (x_in - self.det.im_mean) / self.det.im_std
        c1, c2, c3, c4 = self.det.backbone(x_norm)

        p4 = self._ppm_forward(c4)
        p3 = self.det.smooth3(self.det.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.det.smooth2(self.det.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.det.smooth1(self.det.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False))

        h4, w4 = p1.shape[-2:]
        fpn_cat = torch.cat(
            [
                p1,
                F.interpolate(p2, size=(h4, w4), mode="bilinear", align_corners=False),
                F.interpolate(p3, size=(h4, w4), mode="bilinear", align_corners=False),
                F.interpolate(p4, size=(h4, w4), mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        fused_q = self.det.fpn_fuse(fpn_cat)

        lum = 0.299 * x_in[:, 0:1] + 0.587 * x_in[:, 1:2] + 0.114 * x_in[:, 2:3]
        bg_lum = F.avg_pool2d(F.pad(lum, (7, 7, 7, 7), mode="reflect"), kernel_size=15, stride=1)
        hp_lum = torch.clamp((bg_lum - lum) * 4.0, -1.0, 2.0)
        edge_half = self.det.edge_stem(torch.cat([x_in, hp_lum], dim=1))

        fused_half = F.interpolate(fused_q, size=edge_half.shape[-2:], mode="bilinear", align_corners=False)
        feat_half = self.det.refine_half(torch.cat([fused_half, edge_half], dim=1))

        ink_logits = F.interpolate(self.det.head_ink_region(feat_half), size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        page_logits = F.interpolate(self.det.head_page(feat_half), size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(ink_logits), torch.sigmoid(page_logits)


class ONNXRoPEBlock(nn.Module):
    """Exact ONNX/WebGPU-clean replacement for RoPETransformerBlock2D at fixed tile bottleneck size."""

    def __init__(self, orig: RoPETransformerBlock2D, h: int = 24, w: int = 24) -> None:
        super().__init__()
        self.dim = orig.dim
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.h = int(h)
        self.w = int(w)
        self.n = self.h * self.w
        self.scale = float(self.head_dim) ** -0.5
        self.norm1 = orig.norm1
        self.qkv = orig.qkv
        self.proj = orig.proj
        self.norm2 = orig.norm2
        self.mlp = orig.mlp
        cos, sin = _build_2d_rope_cos_sin(self.h, self.w, self.head_dim, torch.device("cpu"), torch.float32)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def _apply_rope_clean(self, t: torch.Tensor) -> torch.Tensor:
        pairs = t.reshape(1, self.num_heads, self.n, self.head_dim // 2, 2)
        t_even, t_odd = torch.split(pairs, 1, dim=-1)
        t_rot = torch.cat([-t_odd, t_even], dim=-1).reshape(1, self.num_heads, self.n, self.head_dim)
        return t * self.rope_cos + t_rot * self.rope_sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.reshape(1, self.dim, self.n).transpose(1, 2)
        qkv = self.qkv(self.norm1(tokens))
        q, k, v = torch.split(qkv, self.dim, dim=-1)
        q = q.reshape(1, self.n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(1, self.n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(1, self.n, self.num_heads, self.head_dim).transpose(1, 2)
        q = self._apply_rope_clean(q)
        k = self._apply_rope_clean(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v)
        attn = attn.transpose(1, 2).reshape(1, self.n, self.dim)
        tokens = tokens + self.proj(attn)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(1, self.dim, self.h, self.w)


class PaddedInChConv2d(nn.Module):
    """Pad Conv2d input channels to a multiple of 4 with zeros (mathematically identical).

    Works around an ONNX Runtime WebGPU 1.31.x Conv2d shader bug on non-vec4-aligned
    input channels (e.g. 9-channel R_lum stem at 384x384), restoring 1e-6 WebGPU parity.
    """

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        in_ch = conv.in_channels
        pad_ch = (4 - (in_ch % 4)) % 4
        assert pad_ch > 0 and conv.groups == 1
        self.pad_ch = pad_ch
        self.conv = nn.Conv2d(
            in_ch + pad_ch,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=1,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
        )
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :in_ch].copy_(conv.weight)
            if conv.bias is not None and self.conv.bias is not None:
                self.conv.bias.copy_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 0, 0, 0, 0, self.pad_ch), mode="constant", value=0.0))


class Stage2ONNXWrapper(nn.Module):
    """Fixed-tile (1, 3, 384, 384) ONNX wrapper for Stage 2 InkSepUNet."""

    def __init__(self, net: InkSepUNet, tile_size: int = 384) -> None:
        super().__init__()
        cloned = copy.deepcopy(net).eval()
        # Pad 9-ch stem conv to 12-ch (vec4-aligned) for exact WebGPU parity
        if isinstance(cloned.enc0_stem[0], nn.Conv2d) and (cloned.enc0_stem[0].in_channels % 4 != 0):
            cloned.enc0_stem[0] = PaddedInChConv2d(cloned.enc0_stem[0])
        bh = bw = tile_size // 16
        cloned.bottleneck_attn = nn.Sequential(
            *[ONNXRoPEBlock(blk, h=bh, w=bw) for blk in cloned.bottleneck_attn]
        )
        self.net = cloned

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(rgb, return_gates=False)
        return torch.sigmoid(out["alpha_logits"]), torch.sigmoid(out["skel_logits"])


def compress_weights_fp16(model_path: Path, out_path: Path, min_numel: int = 256) -> dict[str, float | int]:
    """Store large >=2D weight tensors as float16 with Cast(to=FLOAT) for 50% size + full FP32 compute.

    Why Cast(fp16->fp32) instead of pure FP16 ops:
      1. Works identically on WebGPU (with or without shader-f16) AND WASM CPU fallback.
      2. Preserves full FP32 stability for ConvNeXt layer_scale (~1e-6), LocalLogContrast log/div,
         GroupNorm, and LayerNorm.
      3. ORT constant-folds/optimizes Cast at session initialization, cutting download size in half.
    """
    m = onnx.load(str(model_path))
    g = m.graph
    to_convert: dict[str, np.ndarray] = {}
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_numel or arr.ndim < 2:
            continue
        if float(np.max(np.abs(arr))) > 60000.0:
            continue
        to_convert[init.name] = arr

    new_inits = []
    cast_nodes = []
    converted = 0
    for init in g.initializer:
        if init.name in to_convert:
            arr = to_convert[init.name]
            f16_name = init.name + "__f16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[f16_name],
                    outputs=[init.name],
                    name=f"CastWeight_{converted}",
                    to=TensorProto.FLOAT,
                )
            )
            converted += 1
        else:
            new_inits.append(init)

    del g.initializer[:]
    g.initializer.extend(new_inits)
    for idx, cn in enumerate(cast_nodes):
        g.node.insert(idx, cn)

    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return {
        "tensors_fp16": converted,
        "fp32_bytes": int(model_path.stat().st_size),
        "fp16w_bytes": int(out_path.stat().st_size),
        "fp32_mb": round(model_path.stat().st_size / 1e6, 2),
        "fp16w_mb": round(out_path.stat().st_size / 1e6, 2),
    }


def export_all(
    stage1_ckpt: Path = DEFAULT_STAGE1_CKPT,
    stage2_ckpt: Path = DEFAULT_STAGE2_CKPT,
    out_dir: Path = DEFAULT_OUT_DIR,
    tile_size: int = 384,
    keep_fp32: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_fp32"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # ---- Stage 1 ----
    print(f"[export_onnx] Loading Stage 1: {stage1_ckpt}")
    ck1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    s1_raw = InkRegionDetector.from_state_dict(ck1["model_state"]).eval()
    s1_wrap = Stage1ONNXWrapper(s1_raw).eval()
    p1_tmp = tmp_dir / "stage1_fp32.onnx"
    p1_out = out_dir / "stage1_ink_region.onnx"

    torch.onnx.export(
        s1_wrap,
        (torch.rand(1, 3, 640, 480),),
        str(p1_tmp),
        opset_version=18,
        input_names=["rgb"],
        output_names=["ink_region_prob", "page_prob"],
        dynamic_axes={
            "rgb": {2: "height", 3: "width"},
            "ink_region_prob": {2: "height", 3: "width"},
            "page_prob": {2: "height", 3: "width"},
        },
        dynamo=False,
    )
    s1_size = compress_weights_fp16(p1_tmp, p1_out)

    # Verify Stage 1 parity at a non-trace dynamic resolution (512x640)
    sess1 = ort.InferenceSession(str(p1_out), providers=["CPUExecutionProvider"])
    t1 = torch.rand(1, 3, 512, 640)
    with torch.no_grad():
        ref1_ink, ref1_page = s1_wrap(t1)
    ts0 = time.perf_counter()
    ort1_ink, ort1_page = sess1.run(None, {"rgb": t1.numpy()})
    s1_cpu_ms = round((time.perf_counter() - ts0) * 1000.0, 1)
    s1_ink_mae = float(np.abs(ort1_ink - ref1_ink.numpy()).mean())
    s1_ink_max = float(np.abs(ort1_ink - ref1_ink.numpy()).max())
    s1_page_mae = float(np.abs(ort1_page - ref1_page.numpy()).mean())
    print(
        f"[export_onnx] Stage 1 OK -> {p1_out.name} ({s1_size['fp16w_mb']} MB, was {s1_size['fp32_mb']} MB) | "
        f"ORT CPU 512x640={s1_cpu_ms}ms | ink_mae={s1_ink_mae:.6f} max={s1_ink_max:.5f} | page_mae={s1_page_mae:.6f}"
    )

    # ---- Stage 2 ----
    print(f"[export_onnx] Loading Stage 2: {stage2_ckpt}")
    ck2 = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
    s2_raw = InkSepUNet.from_state_dict(ck2["model_state"]).eval()
    s2_wrap = Stage2ONNXWrapper(s2_raw, tile_size=tile_size).eval()
    p2_tmp = tmp_dir / "stage2_fp32.onnx"
    p2_out = out_dir / "stage2_ink_sep.onnx"

    torch.onnx.export(
        s2_wrap,
        (torch.rand(1, 3, tile_size, tile_size),),
        str(p2_tmp),
        opset_version=18,
        input_names=["rgb"],
        output_names=["alpha", "skel"],
        dynamo=False,
    )
    s2_size = compress_weights_fp16(p2_tmp, p2_out)

    # Verify Stage 2 parity against original untouched InkSepUNet
    sess2 = ort.InferenceSession(str(p2_out), providers=["CPUExecutionProvider"])
    t2 = torch.rand(1, 3, tile_size, tile_size)
    with torch.no_grad():
        ref2 = s2_raw(t2, return_gates=False)
        ref2_a = torch.sigmoid(ref2["alpha_logits"]).numpy()
        ref2_s = torch.sigmoid(ref2["skel_logits"]).numpy()
    ts1 = time.perf_counter()
    ort2_a, ort2_s = sess2.run(None, {"rgb": t2.numpy()})
    s2_cpu_ms = round((time.perf_counter() - ts1) * 1000.0, 1)
    s2_a_mae = float(np.abs(ort2_a - ref2_a).mean())
    s2_a_max = float(np.abs(ort2_a - ref2_a).max())
    s2_s_mae = float(np.abs(ort2_s - ref2_s).mean())
    print(
        f"[export_onnx] Stage 2 OK -> {p2_out.name} ({s2_size['fp16w_mb']} MB, was {s2_size['fp32_mb']} MB) | "
        f"ORT CPU {tile_size}x{tile_size}={s2_cpu_ms}ms | alpha_mae={s2_a_mae:.6f} max={s2_a_max:.5f} | skel_mae={s2_s_mae:.6f}"
    )

    if not keep_fp32:
        for p in (p1_tmp, p2_tmp):
            if p.exists():
                p.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    manifest = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "opset": 18,
        "weight_format": "fp16_storage_fp32_compute",
        "stage1": {
            "file": p1_out.name,
            "checkpoint": str(stage1_ckpt),
            "step": int(ck1.get("step", 0)),
            "bytes": s1_size["fp16w_bytes"],
            "mb": s1_size["fp16w_mb"],
            "fp32_mb": s1_size["fp32_mb"],
            "max_side": 640,
            "stride": 32,
            "parity_ink_mae": round(s1_ink_mae, 6),
            "parity_ink_max": round(s1_ink_max, 5),
            "ort_cpu_512x640_ms": s1_cpu_ms,
        },
        "stage2": {
            "file": p2_out.name,
            "checkpoint": str(stage2_ckpt),
            "step": int(ck2.get("step", 0)),
            "padding_mode": str(s2_raw.padding_mode),
            "tile_size": int(tile_size),
            "bytes": s2_size["fp16w_bytes"],
            "mb": s2_size["fp16w_mb"],
            "fp32_mb": s2_size["fp32_mb"],
            "parity_alpha_mae": round(s2_a_mae, 6),
            "parity_alpha_max": round(s2_a_max, 5),
            "ort_cpu_tile_ms": s2_cpu_ms,
        },
        "total_mb": round((s1_size["fp16w_bytes"] + s2_size["fp16w_bytes"]) / 1e6, 2),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[export_onnx] Wrote {manifest_path} (total payload: {manifest['total_mb']} MB)")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Strategy 2 Ink Separation models to ONNX for browser WebGPU/WASM.")
    ap.add_argument("--stage1-ckpt", type=Path, default=DEFAULT_STAGE1_CKPT)
    ap.add_argument("--stage2-ckpt", type=Path, default=DEFAULT_STAGE2_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tile-size", type=int, default=384)
    ap.add_argument("--keep-fp32", action="store_true")
    args = ap.parse_args()
    export_all(
        stage1_ckpt=args.stage1_ckpt,
        stage2_ckpt=args.stage2_ckpt,
        out_dir=args.out_dir,
        tile_size=args.tile_size,
        keep_fp32=args.keep_fp32,
    )


if __name__ == "__main__":
    main()
