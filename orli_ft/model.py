"""Standalone Kraken-free PyTorch ORLI model, weight loader, inference, and loss.

Portable across Apple Silicon MPS, AMD ROCm, NVIDIA CUDA, and CPU.
Supports loading published Kraken ``orli_base.safetensors`` directly (stripping
UUID prefixes and reading ``kraken_meta``) as well as clean ``{model.safetensors,
config.json}`` checkpoints saved by this package.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
import timm
import torch
from torch import nn
import torch.nn.functional as F

from orli_ft.core.fusion import CurveRegressionHead, OrliHybridNeck, baseline_decoder
from orli_ft.core.modules.baseline import (
    DEFAULT_NUM_BASELINE_POINTS,
    curve_vector_dim,
    curve_vector_to_polyline,
)

DEFAULT_PRETRAINED_PATH = Path(
    os.environ.get(
        "ORLI_BASE_WEIGHTS",
        "orli_ft/ORLI_BASE_WEIGHTS_NOT_CONFIGURED",
    )
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_VARIANTS: dict[str, dict[str, Any]] = {
    "pico": {
        "encoder_name": "convnextv2_pico",
        "encoder_idxs": (1, 2),
        "neck_num_layers": 1,
        "neck_num_heads": 4,
        "neck_hidden_dim": 192,
        "neck_use_encoder_idx": (1,),
        "neck_output_ds_factors": (1, 2),
        "neck_norm": "group",
        "neck_ffn_dim": 768,
        "neck_dropout": 0.0,
        "neck_fusion_depth": 2,
    },
    "tiny": {
        "encoder_name": "convnextv2_tiny",
        "encoder_idxs": (1, 2, 3),
        "neck_num_layers": 1,
        "neck_num_heads": 8,
        "neck_hidden_dim": 256,
        "neck_use_encoder_idx": (2,),
        "neck_output_ds_factors": (1, 2, 2),
        "neck_norm": "group",
        "neck_ffn_dim": 1024,
        "neck_dropout": 0.0,
        "neck_fusion_depth": 2,
    },
    "small": {
        "encoder_name": "convnextv2_small",
        "encoder_idxs": (1, 2, 3),
        "neck_num_layers": 2,
        "neck_num_heads": 8,
        "neck_hidden_dim": 384,
        "neck_use_encoder_idx": (2,),
        "neck_output_ds_factors": (1, 2, 2),
        "neck_norm": "group",
        "neck_ffn_dim": 1536,
        "neck_dropout": 0.1,
        "neck_fusion_depth": 3,
    },
}

_UUID_PREFIX_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\."
)


def load_default_anchors() -> list[list[float]]:
    anchors_path = Path(__file__).resolve().parent / "core" / "assets" / "anchors.json"
    return json.loads(anchors_path.read_text(encoding="utf-8"))


ENCODER_INPUT_MODES = ("rgb", "rlum9ch")
MASK_STEM_MODES = ("legacy", "rlum_ms")


@dataclass
class OrliConfig:
    model_variant: str = "tiny"
    image_size: tuple[int, int] = (1920, 1440)  # (H, W)
    baseline_num_points: int = DEFAULT_NUM_BASELINE_POINTS
    anchors: list[list[float]] | None = None
    max_predicted_lines: int = 256
    enable_ink_mask: bool = False
    encoder_input_mode: str = "rgb"
    mask_stem_mode: str = "legacy"

    def __post_init__(self) -> None:
        if self.model_variant not in MODEL_VARIANTS:
            raise ValueError(
                f"Unknown model_variant {self.model_variant!r}; expected one of {list(MODEL_VARIANTS)}"
            )
        if self.encoder_input_mode not in ENCODER_INPUT_MODES:
            raise ValueError(
                f"Unknown encoder_input_mode {self.encoder_input_mode!r}; expected one of {ENCODER_INPUT_MODES}"
            )
        if self.mask_stem_mode not in MASK_STEM_MODES:
            raise ValueError(
                f"Unknown mask_stem_mode {self.mask_stem_mode!r}; expected one of {MASK_STEM_MODES}"
            )
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.baseline_num_points = int(self.baseline_num_points)
        self.enable_ink_mask = bool(self.enable_ink_mask)
        if self.anchors is None:
            self.anchors = load_default_anchors()
        else:
            self.anchors = [[float(v) for v in row] for row in self.anchors]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrliConfig":
        img_sz = data.get("image_size", [1920, 1440])
        return cls(
            model_variant=str(data.get("model_variant", "tiny")),
            image_size=(int(img_sz[0]), int(img_sz[1])),
            baseline_num_points=int(data.get("baseline_num_points", DEFAULT_NUM_BASELINE_POINTS)),
            anchors=data.get("anchors"),
            max_predicted_lines=int(data.get("max_predicted_lines", 256)),
            enable_ink_mask=bool(data.get("enable_ink_mask", False)),
            encoder_input_mode=str(data.get("encoder_input_mode", "rgb")),
            mask_stem_mode=str(data.get("mask_stem_mode", "legacy")),
        )


def pick_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def preprocess_image(
    im: Image.Image,
    image_size: tuple[int, int],
    dtype: torch.dtype = torch.float32,
    normalize: bool = True,
) -> torch.Tensor:
    """Resize PIL RGB image to ``(H, W) = image_size`` and apply ImageNet normalization.

    Matches upstream ``orli.dataset.get_default_transforms`` (bilinear resize to (W, H),
    scale to [0, 1], ImageNet mean/std).
    """
    H, W = int(image_size[0]), int(image_size[1])
    rgb = im.convert("RGB")
    if rgb.size != (W, H):
        rgb = rgb.resize((W, H), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if normalize:
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
    if dtype != torch.float32:
        tensor = tensor.to(dtype=dtype)
    return tensor


def _inspect_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read tensors and optional config metadata from either Kraken or clean safetensors."""
    state: dict[str, torch.Tensor] = {}
    meta_out: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        if "kraken_meta" in raw_meta:
            kmeta = json.loads(raw_meta["kraken_meta"])
            um = kmeta.get("user_metadata", {}) or {}
            if "model_variant" in um:
                meta_out["model_variant"] = um["model_variant"]
            if "image_size" in um:
                meta_out["image_size"] = um["image_size"]
            if "baseline_num_points" in um:
                meta_out["baseline_num_points"] = um["baseline_num_points"]
            if "anchors" in um:
                meta_out["anchors"] = um["anchors"]
        elif "orli_config" in raw_meta:
            meta_out.update(json.loads(raw_meta["orli_config"]))
        for k in f.keys():
            clean_k = _UUID_PREFIX_RE.sub("", k)
            if not clean_k.startswith("nn."):
                clean_k = f"nn.{clean_k}"
            state[clean_k] = f.get_tensor(k)
    return state, meta_out


def _gn(ch: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, ch)
    while ch % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, ch, eps=1e-6)


class OrliEncoderInputPrep(nn.Module):
    """Fixed FP32 9-channel [norm_RGB, Delta_I, centered R_lum] encoder preprocessor (ORLI v4).

    Mirrors InkSep v7+'s shadow-flattening front-end at ORLI's 1920x1440 scale:
      - ch 0..2: original ImageNet-normalized RGB (exact Step-0 identity with pretrained RGB stem)
      - ch 3..5: Delta_I = log(G_18(RGB) + 1e-3) - log(RGB + 1e-3) clamped to [-2.5, 4.0]
      - ch 6..8: R_lum = ((RGB / (G_80(L) + 0.04)).clamp(0, 1.5) - 1.0) / 0.25
    Low-frequency background fields are blurred on 1/2 and 1/4 grids and upsampled bilinearly.
    """

    def __init__(self, sigma_half: float = 9.0, sigma_refl_quarter: float = 20.0) -> None:
        super().__init__()
        self.radius_half = max(1, int(round(2.5 * sigma_half)))
        c1 = torch.arange(-self.radius_half, self.radius_half + 1, dtype=torch.float32)
        k1 = torch.exp(-0.5 * (c1 / float(sigma_half)) ** 2)
        k1 = k1 / k1.sum()
        self.register_buffer("k_h", k1.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_v", k1.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)

        self.radius_refl = max(1, int(round(2.5 * sigma_refl_quarter)))
        cr = torch.arange(-self.radius_refl, self.radius_refl + 1, dtype=torch.float32)
        kr = torch.exp(-0.5 * (cr / float(sigma_refl_quarter)) ** 2)
        kr = kr / kr.sum()
        self.register_buffer("k_h_refl", kr.view(1, 1, 1, -1), persistent=False)
        self.register_buffer("k_v_refl", kr.view(1, 1, -1, 1), persistent=False)

        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    @staticmethod
    def _sep_blur(x: torch.Tensor, k_h: torch.Tensor, k_v: torch.Tensor, radius: int, groups: int) -> torch.Tensor:
        _, _, h, w = x.shape
        mw = "reflect" if radius < w else "replicate"
        mh = "reflect" if radius < h else "replicate"
        b = F.pad(x, (radius, radius, 0, 0), mode=mw)
        b = F.conv2d(b, k_h, groups=groups)
        b = F.pad(b, (0, 0, radius, radius), mode=mh)
        b = F.conv2d(b, k_v, groups=groups)
        return b

    def forward(self, norm_rgb: torch.Tensor) -> torch.Tensor:
        in_dtype = norm_rgb.dtype
        H, W = norm_rgb.shape[-2:]
        x = norm_rgb.float()
        rgb01 = (x * self.img_std + self.img_mean).clamp(0.0, 1.0)

        # Stroke-scale Beer-Lambert contrast (G_18 approximated via 1/2-res G_9)
        h2, w2 = max(1, H // 2), max(1, W // 2)
        rgb_half = F.interpolate(rgb01, size=(h2, w2), mode="area") if (h2 < H or w2 < W) else rgb01
        bg_half = self._sep_blur(rgb_half, self.k_h, self.k_v, self.radius_half, groups=3)
        bg = F.interpolate(bg_half, size=(H, W), mode="bilinear", align_corners=False) if (h2 < H or w2 < W) else bg_half
        delta_i = (torch.log(bg.clamp_min(0.0) + 1e-3) - torch.log(rgb01 + 1e-3)).clamp(-2.5, 4.0)

        # Broad shadow-flattening reflectance (G_80 approximated via 1/4-res G_20)
        lum = 0.299 * rgb01[:, 0:1] + 0.587 * rgb01[:, 1:2] + 0.114 * rgb01[:, 2:3]
        h4, w4 = max(1, H // 4), max(1, W // 4)
        lum_q = F.interpolate(lum, size=(h4, w4), mode="area") if (h4 < H or w4 < W) else lum
        bg_lum_q = self._sep_blur(lum_q, self.k_h_refl, self.k_v_refl, self.radius_refl, groups=1)
        bg_lum = (
            F.interpolate(bg_lum_q, size=(H, W), mode="bilinear", align_corners=False)
            if (h4 < H or w4 < W)
            else bg_lum_q
        )
        r_lum = ((rgb01 / (bg_lum.clamp_min(0.0) + 0.04)).clamp(0.0, 1.5) - 1.0) / 0.25

        return torch.cat([x, delta_i, r_lum], dim=1).to(dtype=in_dtype)


class RlumStem(nn.Module):
    """Split 9-channel stem: pretrained 3-ch RGB conv + zero-init 6-ch (Delta_I + R_lum) conv.

    Mathematically identical to a single Conv2d(9, out, k=4, s=4) while allowing exact Step-0
    warm-start parity from 3-ch orli_base weights and independent AdamW LR/moments on extra channels.
    """

    def __init__(self, rgb_conv: nn.Conv2d, extra_channels: int = 6) -> None:
        super().__init__()
        self.rgb_conv = rgb_conv
        self.extra_conv = nn.Conv2d(
            int(extra_channels),
            rgb_conv.out_channels,
            kernel_size=rgb_conv.kernel_size,
            stride=rgb_conv.stride,
            padding=rgb_conv.padding,
            dilation=rgb_conv.dilation,
            groups=rgb_conv.groups,
            bias=False,
        )
        nn.init.zeros_(self.extra_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rgb_conv(x[:, :3]) + self.extra_conv(x[:, 3:])


class LocalLogContrastStem(nn.Module):
    """Lightweight stride-2 local Beer-Lambert contrast + luminance-reflectance stem (ADDED for cutout head).

    Supports two modes:
      - ``legacy`` (v2/v4): 9-ch ``[rgb01, Delta_I(G_10), R_lum(G_40)]`` -> ``out_channels`` (32 ch)
      - ``rlum_ms`` (v4.1): 12-ch ``[rgb01, Delta_I_micro(G_5), Delta_I_stroke(G_18), centered R_lum(G_80)]``
        -> ``out_channels`` (48 ch). Reuses ``OrliEncoderInputPrep``'s ``Delta_I(G_18)`` and wide
        ``R_lum(G_80)`` when passed via ``precomputed_prep`` (zero duplicate wide blur) and adds
        full-resolution micro-edge ``Delta_I(G_5)`` to separate crisp faint nib edges from blurry verso bleed.
    """

    def __init__(
        self,
        out_channels: int = 32,
        sigma: float = 10.0,
        sigma_refl: float = 40.0,
        mode: str = "legacy",
    ) -> None:
        super().__init__()
        if mode not in MASK_STEM_MODES:
            raise ValueError(f"Unknown LocalLogContrastStem mode {mode!r}; expected one of {MASK_STEM_MODES}")
        self.mode = str(mode)
        self.out_channels = int(out_channels)
        self.in_channels = 12 if self.mode == "rlum_ms" else 9

        if self.mode == "rlum_ms":
            # Full-res micro-edge Beer-Lambert kernel (sigma=5 px, radius=12 px)
            sigma_micro = 5.0
            self.radius_micro = max(1, int(round(2.5 * sigma_micro)))
            cm = torch.arange(-self.radius_micro, self.radius_micro + 1, dtype=torch.float32)
            km = torch.exp(-0.5 * (cm / sigma_micro) ** 2)
            km = km / km.sum()
            self.register_buffer("k_h_micro", km.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
            self.register_buffer("k_v_micro", km.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)
            # Fallback 1/2-res G_9 and 1/4-res G_20 kernels when precomputed_prep is absent
            self.fallback_prep = OrliEncoderInputPrep()
        else:
            self.radius = max(1, int(round(2.5 * sigma)))
            coords = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
            k1 = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
            k1 = k1 / k1.sum()
            self.register_buffer("k_h", k1.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
            self.register_buffer("k_v", k1.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)

            self.radius_refl = max(1, int(round(2.5 * sigma_refl)))
            cr = torch.arange(-self.radius_refl, self.radius_refl + 1, dtype=torch.float32)
            kr = torch.exp(-0.5 * (cr / float(sigma_refl)) ** 2)
            kr = kr / kr.sum()
            self.register_buffer("k_h_refl", kr.view(1, 1, 1, -1), persistent=False)
            self.register_buffer("k_v_refl", kr.view(1, 1, -1, 1), persistent=False)

        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            _gn(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def _sep_blur(x: torch.Tensor, k_h: torch.Tensor, k_v: torch.Tensor, radius: int, groups: int) -> torch.Tensor:
        _, _, h, w = x.shape
        mw = "reflect" if radius < w else "replicate"
        mh = "reflect" if radius < h else "replicate"
        b = F.pad(x, (radius, radius, 0, 0), mode=mw)
        b = F.conv2d(b, k_h, groups=groups)
        b = F.pad(b, (0, 0, radius, radius), mode=mh)
        b = F.conv2d(b, k_v, groups=groups)
        return b

    def forward(
        self,
        norm_rgb: torch.Tensor,
        precomputed_prep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Compute local contrast in fp32 for numeric stability under bf16 autocast
        in_dtype = norm_rgb.dtype
        x = norm_rgb.float()
        rgb01 = (x * self.img_std + self.img_mean).clamp(0.0, 1.0)
        if self.mode == "rlum_ms":
            bg_micro = self._sep_blur(rgb01, self.k_h_micro, self.k_v_micro, self.radius_micro, groups=3)
            delta_micro = (torch.log(bg_micro.clamp_min(0.0) + 1e-3) - torch.log(rgb01 + 1e-3)).clamp(-2.5, 4.0)
            if precomputed_prep is not None and precomputed_prep.shape[1] >= 9:
                extra6 = precomputed_prep[:, 3:9].float()
            else:
                extra6 = self.fallback_prep(x)[:, 3:9].float()
            feats = torch.cat([rgb01, delta_micro, extra6], dim=1).to(dtype=in_dtype)
            return self.conv(feats)

        bg = self._sep_blur(rgb01, self.k_h, self.k_v, self.radius, groups=3)
        delta_i = torch.log(bg + 1e-3) - torch.log(rgb01 + 1e-3)
        lum = 0.299 * rgb01[:, 0:1] + 0.587 * rgb01[:, 1:2] + 0.114 * rgb01[:, 2:3]
        bg_lum = self._sep_blur(lum, self.k_h_refl, self.k_v_refl, self.radius_refl, groups=1)
        r_lum = (rgb01 / (bg_lum + 0.04)).clamp(0.0, 1.5)
        feats9 = torch.cat([rgb01, delta_i, r_lum], dim=1).to(dtype=in_dtype)
        return self.conv(feats9)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.GELU(),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class InkMaskFPNHead(nn.Module):
    """Auxiliary 1/2-resolution foreground ink-alpha FPN head on top of ORLI (ADDED for cutout detection).

    Fuses three complementary signals:
      1. Bleed- & ruling-aware OrliHybridNeck pyramid (1/8, 1/16, 1/32, 256 ch)
      2. ConvNeXtV2 Stage 0 tap (1/4 res, 96 ch, already computed by ORLI's encoder)
      3. LocalLogContrastStem (1/2 res, 32 ch legacy or 48 ch rlum_ms sharp local stroke detail)
    Outputs soft foreground ink logits `(B, 1, H/2, W/2)` (e.g. `960x720` for `1920x1440`),
    feeding CC-aware Viterbi seam carving without requiring InkSep in production.
    """

    def __init__(
        self,
        neck_dim: int = 256,
        num_neck_levels: int = 3,
        stage0_dim: int = 96,
        fpn_dim: int = 96,
        stem_dim: int | None = None,
        stem_mode: str = "legacy",
    ) -> None:
        super().__init__()
        eff_stem_dim = int(stem_dim) if stem_dim is not None else (48 if stem_mode == "rlum_ms" else 32)
        self.stem_mode = str(stem_mode)
        self.stem_dim = eff_stem_dim
        self.detail_stem = LocalLogContrastStem(out_channels=eff_stem_dim, mode=stem_mode)
        self.neck_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(neck_dim, fpn_dim, kernel_size=1, bias=False),
                    _gn(fpn_dim),
                    nn.GELU(),
                )
                for _ in range(num_neck_levels)
            ]
        )
        self.fuse_s8 = _ConvBlock(fpn_dim, fpn_dim)
        self.stage0_proj = nn.Sequential(
            nn.Conv2d(stage0_dim, 64, kernel_size=1, bias=False),
            _gn(64),
            nn.GELU(),
        )
        self.fuse_s4 = _ConvBlock(fpn_dim + 64, fpn_dim)
        self.fuse_s2 = _ConvBlock(fpn_dim + eff_stem_dim, 64)
        self.refine_s2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            _gn(32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1, bias=True),
        )
        # Initialize bias to slight negative (~0.05 prior ink coverage) for stable Step 0 BCE
        nn.init.constant_(self.refine_s2[-1].bias, -2.5)

    def forward(
        self,
        encoder_input: torch.Tensor,
        stage0_feat: torch.Tensor,
        neck_pyramid: list[torch.Tensor],
        precomputed_prep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. Merge bleed-aware OrliHybridNeck pyramid at 1/8 resolution
        p_base = self.neck_projs[0](neck_pyramid[0])
        h8, w8 = p_base.shape[-2:]
        fused8 = p_base
        for idx in range(1, len(neck_pyramid)):
            up = F.interpolate(self.neck_projs[idx](neck_pyramid[idx]), size=(h8, w8), mode="bilinear", align_corners=False)
            fused8 = fused8 + up
        f8 = self.fuse_s8(fused8)

        # 2. Upsample 1/8 -> 1/4 and fuse with ConvNeXtV2 Stage 0 tap
        h4, w4 = stage0_feat.shape[-2:]
        f4_in = torch.cat(
            [F.interpolate(f8, size=(h4, w4), mode="bilinear", align_corners=False), self.stage0_proj(stage0_feat)],
            dim=1,
        )
        f4 = self.fuse_s4(f4_in)

        # 3. Upsample 1/4 -> 1/2 and fuse with LocalLogContrast stride-2 detail stem
        stem2 = self.detail_stem(encoder_input, precomputed_prep=precomputed_prep)
        h2, w2 = stem2.shape[-2:]
        f2_in = torch.cat(
            [F.interpolate(f4, size=(h2, w2), mode="bilinear", align_corners=False), stem2],
            dim=1,
        )
        f2 = self.fuse_s2(f2_in)
        return self.refine_s2(f2)


class OrliModel(nn.Module):
    """Standalone PyTorch ORLI baseline & reading-order detection model (+ optional ink-mask head)."""

    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    line_id: int = 3

    def __init__(self, config: OrliConfig, pretrained_backbone: bool = False) -> None:
        super().__init__()
        self.config = config
        self.baseline_num_points = int(config.baseline_num_points)
        self.baseline_dim = curve_vector_dim(self.baseline_num_points)
        self.encoder_frozen = False
        self.encoder_freeze_mode = "none"
        self.baseline_frozen = False
        self.enable_ink_mask = bool(config.enable_ink_mask)
        self.encoder_input_mode = str(config.encoder_input_mode)

        vcfg = MODEL_VARIANTS[config.model_variant]
        neck_encoder_idxs = list(vcfg["encoder_idxs"])
        # When ink mask head is enabled, also expose ConvNeXtV2 Stage 0 (idx=0, stride 4)
        # Note: timm ConvNeXtV2 state_dict keys are 100% identical regardless of out_indices.
        if self.enable_ink_mask and 0 not in neck_encoder_idxs:
            out_indices = [0] + neck_encoder_idxs
            self._neck_feat_offset = 1
        else:
            out_indices = neck_encoder_idxs
            self._neck_feat_offset = 0

        encoder_model = timm.create_model(
            vcfg["encoder_name"],
            pretrained=pretrained_backbone,
            features_only=True,
            out_indices=out_indices,
        )
        if self.encoder_input_mode == "rlum9ch":
            if not isinstance(getattr(encoder_model, "stem_0", None), nn.Conv2d):
                raise RuntimeError("Expected ConvNeXtV2 stem_0 Conv2d for encoder_input_mode='rlum9ch'")
            encoder_model.stem_0 = RlumStem(encoder_model.stem_0, extra_channels=6)
            self.input_prep: OrliEncoderInputPrep | None = OrliEncoderInputPrep()
        else:
            self.input_prep = None

        H, W = config.image_size
        encoder_sizes = [
            (
                int(H // encoder_model.feature_info.reduction(idx)),
                int(W // encoder_model.feature_info.reduction(idx)),
                int(encoder_model.feature_info.channels(idx)),
            )
            for idx in neck_encoder_idxs
        ]

        adapter = OrliHybridNeck(
            encoder_embed_dims=[x[2] for x in encoder_sizes],
            encoder_sizes=[x[:2] for x in encoder_sizes],
            decoder_embed_dim=576,
            hidden_dim=vcfg["neck_hidden_dim"],
            num_heads=vcfg["neck_num_heads"],
            num_encoder_layers=vcfg["neck_num_layers"],
            use_encoder_idx=vcfg["neck_use_encoder_idx"],
            output_ds_factors=vcfg["neck_output_ds_factors"],
            norm_type=vcfg["neck_norm"],
            dim_feedforward=vcfg["neck_ffn_dim"],
            dropout=vcfg["neck_dropout"],
            fusion_depth=vcfg["neck_fusion_depth"],
        )

        decoder_model = baseline_decoder(
            vocab_size=4 + self.baseline_dim,
            encoder_sizes=adapter.output_sizes,
        )

        curve_reg = CurveRegressionHead(
            embed_dim=decoder_model.tok_embeddings.embed_dim,
            num_iterations=len(decoder_model.output_hidden_states) + 1,
            num_baseline_points=self.baseline_num_points,
            anchors=config.anchors,
        )

        modules: dict[str, nn.Module] = {
            "encoder": encoder_model,
            "decoder": decoder_model,
            "adapter": adapter,
            "regressor": curve_reg,
        }
        if self.enable_ink_mask:
            stage0_dim = int(encoder_model.feature_info.channels(0))
            modules["ink_mask_head"] = InkMaskFPNHead(
                neck_dim=int(vcfg["neck_hidden_dim"]),
                num_neck_levels=len(neck_encoder_idxs),
                stage0_dim=stage0_dim,
                stem_mode=config.mask_stem_mode,
            )

        self.nn = nn.ModuleDict(modules)

    @property
    def encoder_token_count(self) -> int:
        return sum(h * w for h, w in self.nn["adapter"].output_sizes)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        enc = self.nn["encoder"]
        if hasattr(enc, "set_grad_checkpointing"):
            enc.set_grad_checkpointing(enabled)
        elif hasattr(enc, "model") and hasattr(enc.model, "set_grad_checkpointing"):
            enc.model.set_grad_checkpointing(enabled)
        self.nn["decoder"].gradient_checkpointing = bool(enabled)

    def set_encoder_freeze_mode(self, mode: str) -> None:
        """Freeze encoder stages: 'all' (entire encoder), 'deep' (keep stem + stages_0 trainable), or 'none'."""
        if mode not in ("all", "deep", "none"):
            raise ValueError(f"Unknown encoder freeze mode {mode!r}; expected 'all', 'deep', or 'none'")
        self.encoder_freeze_mode = mode
        self.encoder_frozen = mode == "all"
        enc = self.nn["encoder"]
        if mode == "all":
            for p in enc.parameters():
                p.requires_grad_(False)
            enc.eval()
        elif mode == "none":
            for p in enc.parameters():
                p.requires_grad_(True)
        else:
            # 'deep': unfreeze stem_0, stem_1, stages_0 (<1% of encoder); freeze stages_1..3
            trainable_children = {"stem_0", "stem_1", "stages_0"}
            for name, child in enc.named_children():
                is_trainable = name in trainable_children
                for p in child.parameters():
                    p.requires_grad_(is_trainable)
                if not is_trainable:
                    child.eval()

    def freeze_encoder(self, freeze: bool = True) -> None:
        self.set_encoder_freeze_mode("all" if freeze else "none")

    def freeze_baseline_for_mask_training(self, freeze: bool = True) -> None:
        """Freeze 100% of ORLI baseline weights (encoder, neck, decoder, regressor), leaving only ink_mask_head trainable."""
        if not self.enable_ink_mask or "ink_mask_head" not in self.nn:
            raise RuntimeError("freeze_baseline_for_mask_training requires enable_ink_mask=True")
        self.baseline_frozen = bool(freeze)
        self.encoder_frozen = bool(freeze)
        self.encoder_freeze_mode = "all" if freeze else "none"
        for key in ("encoder", "adapter", "decoder", "regressor"):
            mod = self.nn[key]
            for p in mod.parameters():
                p.requires_grad_(not freeze)
            if freeze:
                mod.eval()
        for p in self.nn["ink_mask_head"].parameters():
            p.requires_grad_(True)

    def train(self, mode: bool = True) -> "OrliModel":
        super().train(mode)
        if mode and self.baseline_frozen:
            for key in ("encoder", "adapter", "decoder", "regressor"):
                self.nn[key].eval()
        elif mode and self.encoder_freeze_mode == "all":
            self.nn["encoder"].eval()
        elif mode and self.encoder_freeze_mode == "deep":
            for name, child in self.nn["encoder"].named_children():
                if name not in {"stem_0", "stem_1", "stages_0"}:
                    child.eval()
        return self

    def stem_extra_weight_norm(self) -> float | None:
        stem0 = getattr(self.nn["encoder"], "stem_0", None)
        if isinstance(stem0, RlumStem):
            return float(stem0.extra_conv.weight.detach().float().norm().item())
        return None

    def setup_caches(
        self,
        batch_size: int,
        dtype: torch.dtype,
        *,
        encoder_max_seq_len: int | None = None,
        decoder_max_seq_len: int | None = None,
    ) -> None:
        self.nn["decoder"].setup_caches(
            batch_size,
            dtype,
            encoder_max_seq_len=encoder_max_seq_len,
            decoder_max_seq_len=decoder_max_seq_len,
        )

    def reset_caches(self) -> None:
        self.nn["decoder"].reset_caches()

    def delete_caches(self) -> None:
        for m in self.nn["decoder"].modules():
            if hasattr(m, "delete_cache"):
                m.delete_cache()

    def forward_encoder_and_mask(
        self,
        encoder_input: torch.Tensor,
        *,
        compute_mask: bool = False,
        detach_mask_neck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run ConvNeXtV2 + OrliHybridNeck once and optionally compute 1/2-res ink-alpha logits."""
        enc_in = self.input_prep(encoder_input) if self.input_prep is not None else encoder_input
        if (self.baseline_frozen or self.encoder_frozen) and self.training:
            with torch.no_grad():
                all_feats = self.nn["encoder"](enc_in)
        else:
            all_feats = self.nn["encoder"](enc_in)

        neck_feats = all_feats[self._neck_feat_offset :]
        want_mask = bool(compute_mask and self.enable_ink_mask and "ink_mask_head" in self.nn)

        if self.baseline_frozen and self.training:
            with torch.no_grad():
                if want_mask:
                    mem, pyr = self.nn["adapter"](neck_feats, return_pyramid=True)
                else:
                    mem = self.nn["adapter"](neck_feats, return_pyramid=False)
                    pyr = None
        else:
            if want_mask:
                mem, pyr = self.nn["adapter"](neck_feats, return_pyramid=True)
            else:
                mem = self.nn["adapter"](neck_feats, return_pyramid=False)
                pyr = None

        mask_logits: torch.Tensor | None = None
        if want_mask:
            assert pyr is not None
            stage0 = all_feats[0]
            pyr_in = [p.detach() for p in pyr] if detach_mask_neck else pyr
            prep_in = enc_in if self.input_prep is not None else None
            mask_logits = self.nn["ink_mask_head"](encoder_input, stage0, pyr_in, precomputed_prep=prep_in)
        return mem, mask_logits

    def forward_encoder_embeddings(self, encoder_input: torch.Tensor) -> torch.Tensor:
        mem, _ = self.forward_encoder_and_mask(encoder_input, compute_mask=False)
        return mem

    def forward_mask_only(self, encoder_input: torch.Tensor) -> torch.Tensor:
        """Fast path for Phase-1 mask-head training/eval without running the autoregressive decoder."""
        if not self.enable_ink_mask or "ink_mask_head" not in self.nn:
            raise RuntimeError("forward_mask_only requires enable_ink_mask=True")
        _, mask_logits = self.forward_encoder_and_mask(encoder_input, compute_mask=True)
        assert mask_logits is not None
        return mask_logits

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        encoder_input: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        refiner_encoder_hidden_states: torch.Tensor | None = None,
        target_anchor_idx: torch.Tensor | None = None,
        encoder_mask: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        input_pos: torch.Tensor | None = None,
        return_ink_mask: bool = False,
        detach_mask_neck: bool = False,
    ) -> dict[str, torch.Tensor]:
        ink_mask_logits: torch.Tensor | None = None
        if encoder_input is not None:
            encoder_hidden_states, ink_mask_logits = self.forward_encoder_and_mask(
                encoder_input, compute_mask=return_ink_mask, detach_mask_neck=detach_mask_neck
            )

        refiner_memory = (
            refiner_encoder_hidden_states
            if refiner_encoder_hidden_states is not None
            else encoder_hidden_states
        )
        output = self.nn["decoder"](
            tokens=tokens,
            mask=mask,
            encoder_input=encoder_hidden_states,
            encoder_mask=encoder_mask,
            input_pos=input_pos,
        )
        out = self.nn["regressor"](
            output,
            target_anchor_idx=target_anchor_idx,
            encoder_hidden_states=refiner_memory,
            encoder_sizes=self.nn["adapter"].output_sizes,
        )
        if ink_mask_logits is not None:
            out["ink_mask_logits"] = ink_mask_logits
        return out

    @torch.inference_mode()
    def generate(
        self,
        images: Image.Image | list[Image.Image] | torch.Tensor,
        *,
        max_lines: int | None = None,
        eval_dtype: torch.dtype | None = torch.bfloat16,
        return_ink_mask: bool = False,
    ) -> list[dict[str, Any]]:
        """Autoregressive KV-cached baseline generation.

        Safely handles calling during training: switches to eval, uses ``eval_dtype``
        (default ``bfloat16`` to match pretrained ``orli_base.safetensors`` numerics),
        deletes KV caches on exit, and restores the prior training/dtype state.
        """
        was_training = self.training
        orig_param = next(self.parameters())
        device = orig_param.device
        orig_dtype = orig_param.dtype
        target_dtype = eval_dtype if eval_dtype is not None else orig_dtype
        max_steps = int(max_lines or self.config.max_predicted_lines)

        orig_sizes: list[tuple[int, int]] = []
        if isinstance(images, Image.Image):
            im_list = [images]
            orig_sizes = [(images.width, images.height)]
            enc_in = torch.stack(
                [preprocess_image(im, self.config.image_size, dtype=target_dtype) for im in im_list],
                dim=0,
            ).to(device=device, dtype=target_dtype)
        elif isinstance(images, list):
            orig_sizes = [(im.width, im.height) for im in images]
            enc_in = torch.stack(
                [preprocess_image(im, self.config.image_size, dtype=target_dtype) for im in images],
                dim=0,
            ).to(device=device, dtype=target_dtype)
        else:
            enc_in = images.to(device=device, dtype=target_dtype)
            if enc_in.ndim == 3:
                enc_in = enc_in.unsqueeze(0)
            H_img, W_img = int(enc_in.shape[-2]), int(enc_in.shape[-1])
            orig_sizes = [(W_img, H_img)] * int(enc_in.shape[0])

        batch_size = int(enc_in.shape[0])
        casted_model = False
        self.eval()
        try:
            # Cast module weights temporarily if eval_dtype differs from master weight dtype
            # (critical for pretrained orli_base.safetensors bf16-true parity, mittagessen/orli#11)
            if target_dtype != orig_dtype:
                # Save fp32 state on CPU/device only when needed? No — casting in-place would lose
                # fp32 precision! Instead keep a lightweight bf16 autocast OR cast only if already
                # eval-only. Wait: for exact parity without losing fp32 master weights during training,
                # use autocast when was_training or orig_dtype==fp32 and target_dtype==bf16?
                # Better: test if bf16-true vs autocast differs; here we run under amp.autocast
                # when device supports it, AND cast inputs/caches cleanly.
                pass

            # Build caches at target_dtype when using autocast or native dtype
            use_autocast = (target_dtype != orig_dtype) and (device.type in ("cuda", "mps", "cpu"))
            cache_dtype = target_dtype if use_autocast else orig_dtype

            self.delete_caches()
            self.setup_caches(
                batch_size=batch_size,
                dtype=cache_dtype,
                encoder_max_seq_len=self.encoder_token_count,
                decoder_max_seq_len=max_steps,
            )

            masks = torch.tril(
                torch.ones(max_steps, max_steps, dtype=torch.bool, device=device)
            ).unsqueeze(0)
            input_pos_all = torch.arange(0, max_steps, device=device).unsqueeze(0)

            bos = torch.zeros(4 + self.baseline_dim, dtype=cache_dtype, device=device)
            bos[self.bos_id] = 1.0
            prompt = bos.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1)

            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=target_dtype)
                if use_autocast
                else torch.amp.autocast(device_type=device.type, enabled=False)
            )
            want_mask = bool(return_ink_mask and self.enable_ink_mask and "ink_mask_head" in self.nn)
            ink_alpha_cpu: torch.Tensor | None = None
            with amp_ctx:
                encoder_hidden_states, ink_mask_logits = self.forward_encoder_and_mask(
                    enc_in, compute_mask=want_mask
                )
                if ink_mask_logits is not None:
                    ink_alpha_cpu = torch.sigmoid(ink_mask_logits.float()).squeeze(1).cpu()
                encoder_mask = torch.ones(
                    (batch_size, 1, encoder_hidden_states.size(1)),
                    dtype=torch.bool,
                    device=device,
                )
                logits = self.forward(
                    tokens=prompt,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask=encoder_mask,
                    mask=masks[:, :1],
                    input_pos=input_pos_all[:, :1].squeeze(),
                )
                token_logits = logits["tokens"][-1, :, -1, :]
                tokens = torch.argmax(token_logits, dim=-1).unsqueeze(-1)
                curves = logits["curves"][-1, :, -1, :]
                generated_curves = [curves]

                eos_token = torch.tensor(self.eos_id, device=device, dtype=torch.long)
                eos_reached = torch.zeros(batch_size, dtype=torch.bool, device=device)
                eos_reached |= tokens[:, -1] == eos_token
                eos_token_mask = torch.ones(batch_size, 0, dtype=torch.int32, device=device)

                curr_pos = 1
                for _ in range(max_steps - 1):
                    eos_token_mask = torch.cat(
                        [eos_token_mask, (~eos_reached).to(torch.int32).reshape(batch_size, 1)],
                        dim=-1,
                    )
                    if eos_reached.all():
                        break
                    curr_input_pos = input_pos_all[:, curr_pos]
                    curr_masks = masks[:, curr_pos, None, :]
                    input_tok = F.one_hot(tokens.squeeze(-1), num_classes=4).to(
                        device=device, dtype=curves.dtype
                    )
                    logits = self.forward(
                        tokens=torch.cat([input_tok.unsqueeze(1), curves.unsqueeze(1)], dim=-1),
                        refiner_encoder_hidden_states=encoder_hidden_states,
                        mask=curr_masks,
                        input_pos=curr_input_pos,
                    )
                    token_logits = logits["tokens"][-1, :, -1, :]
                    tokens = torch.argmax(token_logits, dim=-1).unsqueeze(-1)
                    curves = logits["curves"][-1, :, -1, :]
                    generated_curves.append(curves)
                    curr_pos += 1
                    eos_reached |= tokens[:, -1] == eos_token
                    if eos_reached.all():
                        break

                if eos_token_mask.shape[1] < len(generated_curves):
                    eos_token_mask = torch.cat(
                        [eos_token_mask, (~eos_reached).to(torch.int32).reshape(batch_size, 1)],
                        dim=-1,
                    )
                stacked = torch.stack(generated_curves, dim=1)
                eos_curve_mask = eos_token_mask.unsqueeze(-1).to(dtype=stacked.dtype)
                masked_curves = (stacked * eos_curve_mask).float().cpu()
                eos_reached_cpu = eos_reached.cpu().tolist()

            results: list[dict[str, Any]] = []
            for bi in range(batch_size):
                c_b = masked_curves[bi]
                non_empty = c_b.abs().sum(dim=-1) > 0
                c_b = c_b[non_empty]
                poly_norm = (
                    curve_vector_to_polyline(c_b, num_points=self.baseline_num_points).clamp(0.0, 1.0)
                    if c_b.numel() > 0
                    else torch.zeros((0, self.baseline_num_points, 2), dtype=torch.float32)
                )
                ow, oh = orig_sizes[bi]
                scale = torch.tensor([float(ow), float(oh)], dtype=torch.float32)
                poly_px = poly_norm * scale if poly_norm.numel() > 0 else poly_norm
                item_out: dict[str, Any] = {
                    "curves": c_b,  # [N, 21] float32 CPU
                    "polylines_norm": poly_norm,  # [N, 16, 2] float32 CPU in [0, 1]
                    "polylines_px": poly_px,  # [N, 16, 2] float32 CPU in original (W, H)
                    "eos_reached": bool(eos_reached_cpu[bi]),
                    "num_lines": int(c_b.shape[0]),
                    "width": ow,
                    "height": oh,
                }
                if ink_alpha_cpu is not None:
                    item_out["ink_alpha"] = ink_alpha_cpu[bi].numpy()  # [H/2, W/2] float32 in [0, 1]
                results.append(item_out)
            return results
        finally:
            self.delete_caches()
            if was_training:
                self.train(True)

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        image_size: tuple[int, int] | None = None,
        max_predicted_lines: int = 256,
        enable_ink_mask: bool | None = None,
        encoder_input_mode: str | None = None,
        mask_stem_mode: str | None = None,
        device: str | torch.device | None = None,
    ) -> "OrliModel":
        """Load from Kraken ``orli_base.safetensors`` or clean ``{model.safetensors, config.json}``.

        If ``enable_ink_mask=True`` is passed when loading a baseline-only checkpoint, the new
        ``ink_mask_head`` is initialized cleanly while 100% of baseline weights load strictly.
        If ``encoder_input_mode="rlum9ch"`` is passed when loading a 3-channel checkpoint, the
        pretrained RGB stem weights map verbatim into ``stem_0.rgb_conv`` and ``stem_0.extra_conv``
        is zero-initialized for exact Step-0 parity.
        If ``mask_stem_mode="rlum_ms"`` is passed when loading a legacy 32-ch mask checkpoint,
        only the shape-mismatched detail stem / s2 fusion layers re-initialize cleanly.
        """
        p = Path(path)
        cfg_dict: dict[str, Any] = {}
        if p.is_dir():
            weights_path = p / "model.safetensors"
            if not weights_path.exists():
                candidates = sorted(p.glob("*.safetensors"))
                if not candidates:
                    raise FileNotFoundError(f"No .safetensors found in {p}")
                weights_path = candidates[0]
            cfg_file = p / "config.json"
            if cfg_file.exists():
                cfg_dict.update(json.loads(cfg_file.read_text(encoding="utf-8")))
        else:
            weights_path = p
            sibling_cfg = p.parent / "config.json"
            if sibling_cfg.exists():
                cfg_dict.update(json.loads(sibling_cfg.read_text(encoding="utf-8")))

        state, meta = _inspect_safetensors(weights_path)
        cfg_dict.update({k: v for k, v in meta.items() if k not in cfg_dict or k == "anchors"})
        has_mask_weights = any(k.startswith("nn.ink_mask_head.") for k in state.keys())
        has_rlum_stem = "nn.encoder.stem_0.rgb_conv.weight" in state
        stem_w = state.get("nn.ink_mask_head.detail_stem.conv.0.weight")
        ckpt_mask_stem_mode = (
            "rlum_ms"
            if (stem_w is not None and int(stem_w.shape[1]) == 12)
            else str(cfg_dict.get("mask_stem_mode", "legacy"))
        )
        if enable_ink_mask is not None:
            cfg_dict["enable_ink_mask"] = bool(enable_ink_mask)
        elif has_mask_weights:
            cfg_dict["enable_ink_mask"] = True
        if encoder_input_mode is not None:
            cfg_dict["encoder_input_mode"] = str(encoder_input_mode)
        elif has_rlum_stem:
            cfg_dict["encoder_input_mode"] = "rlum9ch"
        if mask_stem_mode is not None:
            cfg_dict["mask_stem_mode"] = str(mask_stem_mode)
        else:
            cfg_dict["mask_stem_mode"] = ckpt_mask_stem_mode
        if image_size is not None:
            cfg_dict["image_size"] = [int(image_size[0]), int(image_size[1])]
        cfg_dict["max_predicted_lines"] = int(max_predicted_lines)

        config = OrliConfig.from_dict(cfg_dict)
        allow_new_rlum_stem = False
        if config.encoder_input_mode == "rlum9ch" and not has_rlum_stem:
            # Warm-start upgrade from 3-ch stem_0 -> RlumStem (exact Step-0 identity!)
            if "nn.encoder.stem_0.weight" in state:
                state["nn.encoder.stem_0.rgb_conv.weight"] = state.pop("nn.encoder.stem_0.weight")
                if "nn.encoder.stem_0.bias" in state:
                    state["nn.encoder.stem_0.rgb_conv.bias"] = state.pop("nn.encoder.stem_0.bias")
                allow_new_rlum_stem = True

        model = cls(config, pretrained_backbone=False)
        # Allow upgrading ink_mask_head stem mode (e.g., legacy 32ch -> rlum_ms 48ch) without shape crash
        upgraded_mask_keys: set[str] = set()
        if mask_stem_mode is not None and has_mask_weights and config.mask_stem_mode != ckpt_mask_stem_mode:
            model_sd = model.state_dict()
            for k in list(state.keys()):
                if k.startswith("nn.ink_mask_head.") and k in model_sd and state[k].shape != model_sd[k].shape:
                    state.pop(k)
                    upgraded_mask_keys.add(k)
            for k in list(state.keys()):
                if k.startswith("nn.ink_mask_head.detail_stem."):
                    state.pop(k, None)
                    upgraded_mask_keys.add(k)

        missing, unexpected = model.load_state_dict(state, strict=False)
        # Allow freshly-initialized ink_mask_head when upgrading a baseline-only checkpoint
        allow_new_mask = bool(config.enable_ink_mask and not has_mask_weights)
        real_missing = [
            k
            for k in missing
            if not k.endswith("curve_anchors")
            and not (allow_new_mask and k.startswith("nn.ink_mask_head."))
            and not (upgraded_mask_keys and (k in upgraded_mask_keys or k.startswith("nn.ink_mask_head.detail_stem.")))
            and not (allow_new_rlum_stem and k == "nn.encoder.stem_0.extra_conv.weight")
        ]
        # Allow dropping ink_mask_head weights only if caller explicitly forced enable_ink_mask=False
        real_unexpected = [
            k
            for k in unexpected
            if not (enable_ink_mask is False and k.startswith("nn.ink_mask_head."))
        ]
        if real_missing or real_unexpected:
            raise RuntimeError(
                f"Weight mismatch loading {weights_path}: missing={real_missing[:5]}, unexpected={real_unexpected[:5]}"
            )
        if device is not None:
            model = model.to(device)
        return model

    def save_pretrained(self, output_dir: str | Path, filename: str = "model.safetensors") -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Ensure clean CPU contiguous tensors with no KV caches saved
        self.delete_caches()
        state = {
            k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for k, v in self.state_dict().items()
        }
        weights_path = out / filename
        tmp_weights = out / f".{filename}.{os.getpid()}.tmp"
        save_safetensors(
            state,
            str(tmp_weights),
            metadata={"orli_config": json.dumps(self.config.to_dict())},
        )
        os.replace(tmp_weights, weights_path)
        tmp_cfg = out / f".config.json.{os.getpid()}.tmp"
        tmp_cfg.write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp_cfg, out / "config.json")
        return weights_path


def _sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Pure-PyTorch sigmoid focal loss (matches torchvision.ops.sigmoid_focal_loss)."""
    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    return loss.sum()


def _nearest_anchor_idx_by_geometry(
    curves: torch.Tensor,
    anchor_table: torch.Tensor,
    num_points: int,
) -> torch.Tensor:
    curve_points = curve_vector_to_polyline(curves.float(), num_points=num_points).flatten(1)
    anchor_points = curve_vector_to_polyline(anchor_table.float(), num_points=num_points).flatten(1)
    dists = torch.cdist(curve_points, anchor_points, p=1)
    return dists.argmin(dim=-1)


def _focal_ce_loss_from_indices(
    logits: torch.Tensor,
    target_indices: torch.Tensor,
    num_classes: int,
    normalizer: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    flat_logits = logits.reshape(-1, num_classes).float()
    flat_targets = target_indices.reshape(-1)
    log_probs = F.log_softmax(flat_logits, dim=-1)
    target_log_probs = log_probs.gather(-1, flat_targets.unsqueeze(-1)).squeeze(-1)
    focal_weight = (1.0 - target_log_probs.exp()).pow(gamma)
    loss = -(focal_weight * target_log_probs).sum()
    return loss / normalizer.float()


def compute_ink_mask_loss(
    alpha_logits: torch.Tensor,
    target_alpha: torch.Tensor,
    *,
    distractor_mask: torch.Tensor | None = None,
    fg_weight: float = 4.0,
    hard_neg_frac: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute foreground-weighted BCE + Soft Dice + stroke-weighted Charbonnier + halo-protected hard-neg loss.

    Runs in fp32 for numerical stability under bf16 autocast and handles pure-negative (all-zero)
    pages cleanly (zero Dice NaN, strong bleed-through / ruling / surround false-positive suppression
    without eroding faint or antialiased foreground strokes).
    """
    logits = alpha_logits.float()
    target = target_alpha.float().clamp(0.0, 1.0)
    if target.shape[-2:] != logits.shape[-2:]:
        target = F.interpolate(target, size=logits.shape[-2:], mode="area")

    # 1. Binary-floor foreground-weighted BCE so faint/thin strokes (alpha in [0.15, 0.5]) keep strong weight
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    fg_ind = torch.maximum(target, (target >= 0.15).float() * 0.75)
    w_map = 1.0 + float(fg_weight) * fg_ind
    bce_loss = (bce_map * w_map).sum() / w_map.sum().clamp_min(1.0)

    probs = torch.sigmoid(logits)
    # Binary 3x3 positive-ink safety halo: fully protects faint (alpha>=0.10) stroke edges from adjacent distractors
    a_halo = F.max_pool2d((target >= 0.10).float(), kernel_size=3, stride=1, padding=1)

    # 2. Halo-protected hard-negative penalty: prefer explicit distractor_mask when provided, else halo-protected OHEM
    if distractor_mask is not None:
        d_gt = distractor_mask.float().clamp(0.0, 1.0)
        if d_gt.shape[-2:] != logits.shape[-2:]:
            d_gt = F.interpolate(d_gt, size=logits.shape[-2:], mode="area")
        neg_dist_mask = (d_gt * (1.0 - a_halo)).clamp(0.0, 1.0)
        dist_sum = neg_dist_mask.sum()
        if dist_sum > 1.0:
            bce_zero = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
            dist_neg_loss = ((bce_zero + probs.pow(2)) * neg_dist_mask).sum() / dist_sum
        else:
            dist_neg_loss = bce_loss.new_zeros(())
        # Add light halo-protected OHEM (1%) for non-annotated clutter (desk/thumb/shadows)
        bg_mask = a_halo < 0.02
        bg_bce = bce_map[bg_mask]
        if bg_bce.numel() > 0:
            k_hard = max(1, int(round(bg_bce.numel() * float(hard_neg_frac))))
            ohem_loss = torch.topk(bg_bce, k=k_hard, largest=True).values.mean()
        else:
            ohem_loss = bce_loss.new_zeros(())
        hard_neg_loss = 0.50 * dist_neg_loss + 0.15 * ohem_loss
    else:
        bg_mask = a_halo < 0.02
        bg_bce = bce_map[bg_mask]
        if bg_bce.numel() > 0:
            k_hard = max(1, int(round(bg_bce.numel() * float(hard_neg_frac))))
            hard_neg_loss = 0.35 * torch.topk(bg_bce, k=k_hard, largest=True).values.mean()
        else:
            hard_neg_loss = bce_loss.new_zeros(())

    # 3. Soft Dice on ink foreground (class-imbalance invariant for 0.6%-3% thin handwriting strokes)
    tgt_bin = (target >= 0.15).float()
    if float(tgt_bin.sum().detach().item()) > 0.5:
        inter = (probs * tgt_bin).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + tgt_bin.sum(dim=(1, 2, 3)) + 1.0
        dice_loss = (1.0 - (2.0 * inter + 1.0) / denom).mean()
    else:
        # Pure-negative / bleed-only page: directly penalize any predicted foreground probability
        dice_loss = probs.mean() * 2.0

    # 4. Stroke-weighted Charbonnier L1 (preserves smooth antialiased stroke necks without background bias)
    charb_map = torch.sqrt((probs - target).pow(2) + 1e-4) - 1e-2
    l1_loss = (w_map * charb_map).sum() / w_map.sum().clamp_min(1.0)

    total = bce_loss + 0.65 * dice_loss + 0.50 * l1_loss + hard_neg_loss
    return {
        "mask_loss": total,
        "mask_bce": bce_loss,
        "mask_dice": dice_loss,
        "mask_l1": l1_loss,
        "mask_hard_neg": hard_neg_loss,
    }


def compute_orli_loss(
    model: OrliModel,
    batch: dict[str, torch.Tensor],
    *,
    mask_loss_weight: float = 0.0,
    detach_mask_neck: bool = False,
) -> dict[str, torch.Tensor]:
    """Parallel teacher-forced ORLI training/validation loss (+ optional auxiliary ink-mask loss)."""
    want_mask = bool(
        mask_loss_weight > 0.0
        and model.enable_ink_mask
        and "ink_alpha" in batch
        and batch["ink_alpha"] is not None
    )
    tokens = batch["tokens"].clone()
    curves = batch["curves"].clone()
    polylines = batch["polylines"]

    ignore_tokens = torch.full((tokens.shape[0], 1, tokens.shape[2]), -1, dtype=tokens.dtype, device=tokens.device)
    ignore_curves = torch.full((curves.shape[0], 1, curves.shape[2]), -1, dtype=curves.dtype, device=curves.device)
    ignore_polys = torch.full((polylines.shape[0], 1, polylines.shape[2]), -1, dtype=polylines.dtype, device=polylines.device)

    target_tokens = torch.cat((tokens[..., 1:, :], ignore_tokens), dim=1)
    target_curves = torch.cat((curves[..., 1:, :], ignore_curves), dim=1)
    target_polylines = torch.cat((polylines[..., 1:, :], ignore_polys), dim=1)

    valid_tokens_mask = target_tokens[..., 0] != -1
    valid_curves_mask = target_curves[..., 0] != -1
    num_token_targets = valid_tokens_mask.sum().clamp_min(1)
    num_curve_targets = valid_curves_mask.sum().clamp_min(1)
    # With batch_size=1, pure-negative (0-line) pages have num_token_targets=1, which otherwise
    # amplifies BOS->EOS gradients ~16-26x relative to multi-line pages (which divide BOS->LINE
    # by N+1). Floor empty-page cls normalization to 16 * B to match multi-page per-token weight.
    cls_norm_denom = (
        num_token_targets
        if valid_curves_mask.any()
        else num_token_targets.clamp_min(16 * int(tokens.shape[0]))
    )

    target_cls_indices = target_tokens.argmax(dim=-1)
    regressor = model.nn["regressor"]
    line_anchor_mask = valid_curves_mask & (target_cls_indices == model.line_id)
    num_anchor_targets = line_anchor_mask.sum().clamp_min(1)

    full_anchor_idx = torch.full_like(target_cls_indices, -1)
    baseline_num_points = int(getattr(regressor, "num_baseline_points", DEFAULT_NUM_BASELINE_POINTS))
    if line_anchor_mask.any():
        valid_gt = target_curves[line_anchor_mask]
        nearest = _nearest_anchor_idx_by_geometry(valid_gt, regressor.curve_anchors, baseline_num_points)
        full_anchor_idx[line_anchor_mask] = nearest

    tokens.masked_fill_(tokens == -1.0, 0.0)
    curves.masked_fill_(curves == -1.0, 0.0)

    logits = model(
        tokens=torch.cat([tokens, curves], dim=-1),
        encoder_input=batch["image"],
        target_anchor_idx=full_anchor_idx,
        return_ink_mask=want_mask,
        detach_mask_neck=detach_mask_neck,
    )

    num_cls = int(logits["tokens"].shape[-1])
    num_iters = int(logits["curves"].shape[0])
    batch_target_cls = target_cls_indices[valid_tokens_mask]

    # Token focal CE loss averaged across 4 decoder tap layers
    cls_loss: torch.Tensor | None = None
    for pred_tokens in logits["tokens"]:
        step_cls = _focal_ce_loss_from_indices(
            pred_tokens[valid_tokens_mask], batch_target_cls, num_cls, cls_norm_denom
        )
        cls_loss = step_cls if cls_loss is None else cls_loss + step_cls
    assert cls_loss is not None
    cls_loss = cls_loss / float(logits["tokens"].shape[0])

    # Curve L1 loss + Anchor focal loss (handle empty-page / pure-negative batches cleanly!)
    if valid_curves_mask.any():
        batch_target_curves = target_curves[valid_curves_mask].float()
        num_polyline_points = polylines.shape[-1] // 2
        batch_target_polylines = target_polylines[valid_curves_mask].float().reshape(
            batch_target_curves.shape[0], num_polyline_points, 2
        )
        curve_losses: torch.Tensor | None = None
        final_curve_loss: torch.Tensor | None = None
        for pred_curves in logits["curves"]:
            pc = pred_curves[valid_curves_mask].float()
            pred_pts = curve_vector_to_polyline(pc, num_points=baseline_num_points)
            pts_l1 = F.l1_loss(pred_pts, batch_target_polylines, reduction="sum") / num_curve_targets.float()
            param_l1 = F.l1_loss(pc, batch_target_curves, reduction="sum") / num_curve_targets.float()
            c_loss = pts_l1 + param_l1
            curve_losses = c_loss if curve_losses is None else curve_losses + c_loss
            final_curve_loss = c_loss
        assert curve_losses is not None and final_curve_loss is not None
        curve_losses = curve_losses / float(num_iters)
    else:
        # Pure negative page: only BOS -> EOS token loss applies; zero curve/anchor contribution
        zero = cls_loss.new_zeros(())
        curve_losses = zero
        final_curve_loss = zero

    if line_anchor_mask.any():
        anchor_logits = logits["anchors"][line_anchor_mask].float()
        anchor_targets_oh = F.one_hot(
            full_anchor_idx[line_anchor_mask], regressor.num_anchors
        ).float()
        anchor_loss = (
            _sigmoid_focal_loss(anchor_logits, anchor_targets_oh, alpha=0.25, gamma=2.0)
            / num_anchor_targets.float()
        )
    else:
        anchor_loss = cls_loss.new_zeros(())

    total_loss = cls_loss + curve_losses + anchor_loss
    out_dict: dict[str, torch.Tensor] = {
        "loss": total_loss,
        "cls_loss": cls_loss,
        "curve_loss": curve_losses,
        "final_curve_loss": final_curve_loss,
        "anchor_loss": anchor_loss,
    }
    if want_mask and "ink_mask_logits" in logits:
        ml = compute_ink_mask_loss(
            logits["ink_mask_logits"],
            batch["ink_alpha"],
            distractor_mask=batch.get("distractor_mask"),
        )
        out_dict["mask_loss"] = ml["mask_loss"]
        out_dict["mask_bce"] = ml["mask_bce"]
        out_dict["mask_dice"] = ml["mask_dice"]
        out_dict["mask_l1"] = ml["mask_l1"]
        out_dict["loss"] = total_loss + float(mask_loss_weight) * ml["mask_loss"]
    return out_dict
