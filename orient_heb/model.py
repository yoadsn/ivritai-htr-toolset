"""Standalone PyTorch implementation of Orient Heb (Dual-Stream 4-Way Hebrew Orientation).

Zero dependencies on ``ink_sep``, ``orli_ft``, ``document_synth``, or ``workbench``.
Portable across NVIDIA CUDA (L4/A100 bf16), Apple Silicon MPS, and CPU.

Rotation convention (explicit everywhere):
  - Class index ``c in {0, 1, 2, 3}`` corresponds to ``rot_cw_deg = c * 90`` in
    ``{0, 90, 180, 270}``: the **clockwise** rotation applied to the input image
    to make Hebrew text upright (matching CSS ``rotate(Xdeg)``).
  - Equivalent PIL counter-clockwise angle is ``pil_ccw_deg = (360 - rot_cw_deg) % 360``.
  - For 4-way equivariant TTA: if we rotate the input clockwise by ``k * 90°``,
    the true clockwise correction shifts to ``(c - k) % 4`` (NOT ``(c + k) % 4``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
import timm
import torch
from torch import nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CW_DEGREES = (0, 90, 180, 270)
# 27 Hebrew letters (including all 5 final forms ך ם ן ף ץ) + 10 digits = 37 classes
HEBREW_CHAR_VOCAB: str = "אבגדהוזחטיךכלםמןנסעףפץצקרשת0123456789"
DEFAULT_CHAR_THRESHOLD: float = 0.45


def pick_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cw_deg_to_class(cw_deg: int) -> int:
    deg = int(cw_deg) % 360
    if deg not in CW_DEGREES:
        raise ValueError(f"Expected clockwise degree in {CW_DEGREES}, got {cw_deg!r}")
    return deg // 90


def cw_to_pil_ccw(cw_deg: int) -> int:
    """Convert clockwise correction degrees to PIL counter-clockwise transpose degrees."""
    return (360 - (int(cw_deg) % 360)) % 360


def apply_cw_rotation_pil(im: Image.Image, cw_deg: int) -> Image.Image:
    """Rotate a PIL image clockwise by ``cw_deg`` in {0, 90, 180, 270}."""
    r = int(cw_deg) % 360
    if r == 90:
        return im.transpose(Image.Transpose.ROTATE_270)
    if r == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if r == 270:
        return im.transpose(Image.Transpose.ROTATE_90)
    return im


def apply_cw_rotation_tensor(x: torch.Tensor, k_cw: int) -> torch.Tensor:
    """Rotate a tensor ``(..., H, W)`` clockwise by ``k_cw * 90`` degrees.

    In PyTorch ``torch.rot90(..., k=+1, dims=(-2, -1))`` rotates counter-clockwise,
    so ``k=-k_cw`` rotates clockwise by ``k_cw * 90°`` (matching ``apply_cw_rotation_pil``).
    """
    k = int(k_cw) % 4
    if k == 0:
        return x
    return torch.rot90(x, k=-k, dims=(-2, -1)).contiguous()


def letterbox_square_pil(
    im: Image.Image,
    side: int,
    fill_rgb: tuple[int, int, int] = (232, 230, 225),
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Resize preserving aspect ratio and center on a square ``side x side`` canvas.

    Returns ``(square_rgb_pil, content_box_norm)`` where ``content_box_norm = (x0, y0, x1, y1)``
    in ``[0, 1]^4`` locates the active image area inside the square canvas.
    """
    rgb = im.convert("RGB")
    ow, oh = rgb.size
    s = int(side)
    scale = float(s) / float(max(ow, oh, 1))
    nw = max(1, min(s, int(round(ow * scale))))
    nh = max(1, min(s, int(round(oh * scale))))
    # Keep letterbox margins exactly symmetric under 90°/180°/270° rotation when side is even
    if s % 2 == 0:
        nw = max(2, min(s, (nw // 2) * 2))
        nh = max(2, min(s, (nh // 2) * 2))
    resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR) if (nw, nh) != (ow, oh) else rgb
    canvas = Image.new("RGB", (s, s), fill_rgb)
    ox = (s - nw) // 2
    oy = (s - nh) // 2
    canvas.paste(resized, (ox, oy))
    box = (ox / float(s), oy / float(s), (ox + nw) / float(s), (oy + nh) / float(s))
    return canvas, box


def pil_to_rgb01_tensor(im: Image.Image, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if dtype != torch.float32:
        t = t.to(dtype=dtype)
    return t


def _gn(ch: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, ch)
    while ch % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, ch, eps=1e-6)


def _safe_downsample(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Area downsample on CUDA/CPU or divisible MPS shapes; bilinear fallback on non-divisible MPS."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    oh, ow = int(size[0]), int(size[1])
    if (h, w) == (oh, ow):
        return x
    if x.device.type == "mps" and ((h % oh != 0) or (w % ow != 0)):
        return F.interpolate(x, size=(oh, ow), mode="bilinear", align_corners=False)
    return F.interpolate(x, size=(oh, ow), mode="area")


@dataclass
class OrientHebConfig:
    glance_size: int = 768
    crop_size: int = 192
    num_interior_crops: int = 6
    num_edge_crops: int = 4
    num_fallback_crops: int = 2
    backbone_name: str = "convnextv2_atto"
    detail_backbone_name: str = "convnextv2_nano"
    use_detail_s3: bool = True
    use_char_aux: bool = True
    scale_group_dropout: bool = True
    margin_grid_size: int = 128
    roi_grid_size: int = 8
    glance_dim: int = 256
    margin_dim: int = 128
    detail_dim: int = 256
    fusion_dim: int = 256
    drop_glance_prob: float = 0.45
    drop_detail_prob: float = 0.10
    drop_margin_prob: float = 0.35
    balanced_fusion: bool = True
    detail_only_orient: bool = True
    multiscale_crops: bool = True
    train_random_crop_prob: float = 0.12
    blank_ink_threshold: float = 0.0015
    tta_conf_threshold: float = 0.95
    temperature: float = 1.0

    @property
    def num_crops(self) -> int:
        if self.multiscale_crops:
            return 12  # 2 Macro + 4 Medium + 5 Fine + 1 Full-Page Fallback
        return int(self.num_interior_crops + self.num_edge_crops + self.num_fallback_crops)

    def __post_init__(self) -> None:
        self.glance_size = max(256, (int(self.glance_size) // 32) * 32)
        self.crop_size = max(96, (int(self.crop_size) // 32) * 32)
        self.num_interior_crops = max(1, int(self.num_interior_crops))
        self.num_edge_crops = max(0, int(self.num_edge_crops))
        self.num_fallback_crops = max(0, int(self.num_fallback_crops))
        self.margin_grid_size = max(32, int(self.margin_grid_size))
        self.roi_grid_size = max(4, int(self.roi_grid_size))
        self.temperature = max(0.05, float(self.temperature))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrientHebConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        # Preserve v1/v2/v3 checkpoint loading when newer architecture flags were absent
        if "balanced_fusion" not in filtered:
            filtered["balanced_fusion"] = False
        if "detail_only_orient" not in filtered:
            filtered["detail_only_orient"] = False
        if "multiscale_crops" not in filtered:
            filtered["multiscale_crops"] = False
        if "detail_backbone_name" not in filtered:
            filtered["detail_backbone_name"] = filtered.get("backbone_name", "convnextv2_atto")
        if "use_detail_s3" not in filtered:
            filtered["use_detail_s3"] = False
        if "use_char_aux" not in filtered:
            filtered["use_char_aux"] = False
        if "scale_group_dropout" not in filtered:
            filtered["scale_group_dropout"] = False
        return cls(**filtered)


class IsotropicRlumPrep(nn.Module):
    """Fixed FP32 9-channel [norm_RGB, ΔI, centered R_lum] preprocessor.

    Uses strictly isotropic Gaussian blur kernels so ``prep(rot_k(x)) == rot_k(prep(x))``
    (exact 90° rotation equivariance) while flattening shadows and highlighting ink strokes.
    """

    def __init__(self, sigma_half: float = 6.0, sigma_refl_quarter: float = 14.0) -> None:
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

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        in_dtype = rgb01.dtype
        H, W = rgb01.shape[-2:]
        x = rgb01.float().clamp(0.0, 1.0)
        norm_rgb = (x - self.img_mean) / self.img_std

        h2, w2 = max(1, H // 2), max(1, W // 2)
        x_half = _safe_downsample(x, (h2, w2)) if (h2 < H or w2 < W) else x
        bg_half = self._sep_blur(x_half, self.k_h, self.k_v, self.radius_half, groups=3)
        bg = F.interpolate(bg_half, size=(H, W), mode="bilinear", align_corners=False) if (h2 < H or w2 < W) else bg_half
        delta_i = (torch.log(bg.clamp_min(0.0) + 1e-3) - torch.log(x + 1e-3)).clamp(-2.5, 4.0)

        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        h4, w4 = max(1, H // 4), max(1, W // 4)
        lum_q = _safe_downsample(lum, (h4, w4)) if (h4 < H or w4 < W) else lum
        bg_lum_q = self._sep_blur(lum_q, self.k_h_refl, self.k_v_refl, self.radius_refl, groups=1)
        bg_lum = (
            F.interpolate(bg_lum_q, size=(H, W), mode="bilinear", align_corners=False)
            if (h4 < H or w4 < W)
            else bg_lum_q
        )
        r_lum = ((x / (bg_lum.clamp_min(0.0) + 0.04)).clamp(0.0, 1.5) - 1.0) / 0.25

        return torch.cat([norm_rgb, delta_i, r_lum], dim=1).to(dtype=in_dtype)


class CropDeltaIPrep(nn.Module):
    """Fast isotropic micro-edge preprocessor for batched native-res crops.

    Outputs 6 channels ``[norm_RGB (3), ΔI_micro (3)]`` so pretrained ConvNeXt ``rgb_conv``
    receives exact ImageNet-normalized RGB from Step 0 while the gated extra stem receives
    crisp micro-edge Beer-Lambert stroke contrast ``ΔI(σ=4)``.
    """

    def __init__(self, sigma: float = 4.0) -> None:
        super().__init__()
        self.radius = max(1, int(round(2.5 * sigma)))
        c = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (c / float(sigma)) ** 2)
        k = k / k.sum()
        self.register_buffer("k_h", k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_v", k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        in_dtype = rgb01.dtype
        x = rgb01.float().clamp(0.0, 1.0)
        norm_rgb = (x - self.img_mean) / self.img_std
        _, _, h, w = x.shape
        mw = "reflect" if self.radius < w else "replicate"
        mh = "reflect" if self.radius < h else "replicate"
        bg = F.conv2d(F.pad(x, (self.radius, self.radius, 0, 0), mode=mw), self.k_h, groups=3)
        bg = F.conv2d(F.pad(bg, (0, 0, self.radius, self.radius), mode=mh), self.k_v, groups=3)
        delta_i = (torch.log(bg.clamp_min(0.0) + 1e-3) - torch.log(x + 1e-3)).clamp(-2.5, 4.0)
        return torch.cat([norm_rgb, delta_i], dim=1).to(dtype=in_dtype)


class GatedExtraChannelStem(nn.Module):
    """Split ConvNeXt stem: pretrained 3-ch RGB conv + small non-zero gated extra-channel conv.

    Uses small non-zero initialization (0.05 * std of ``rgb_conv``) plus a learnable
    per-output-channel gate initialized to 0.25 so channels 3..N (ΔI, R_lum, or α_ink)
    receive immediate healthy gradients without destabilizing pretrained RGB features.
    """

    def __init__(self, rgb_conv: nn.Conv2d, extra_channels: int, init_scale: float = 0.05, gate_init: float = 0.25) -> None:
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
        with torch.no_grad():
            ref_std = float(rgb_conv.weight.detach().float().std().item())
            std = max(1e-3, ref_std * float(init_scale))
            nn.init.normal_(self.extra_conv.weight, mean=0.0, std=std)
        self.extra_gate = nn.Parameter(torch.full((rgb_conv.out_channels, 1, 1, 1), float(gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Single fused conv2d avoids extra kernel launch and Apple MPS backward bugs on sliced 1-ch convs
        w = torch.cat([self.rgb_conv.weight, self.extra_gate * self.extra_conv.weight], dim=1)
        return F.conv2d(
            x,
            w,
            self.rgb_conv.bias,
            stride=self.rgb_conv.stride,
            padding=self.rgb_conv.padding,
            dilation=self.rgb_conv.dilation,
            groups=self.rgb_conv.groups,
        )


class MicroEdgeHalfStem(nn.Module):
    """Lightweight InkSep/ORLI-style stride-2 micro-edge stem preserving crisp 1–2 px strokes.

    ConvNeXt's 4×4 patchify stem blurs thin nib strokes & faint pencil at stride 4.
    This 7-ch ``[rgb01 (3), ΔI_micro(σ=3) (3), high-pass lum (1)]`` stride-2 stem feeds
    crisp 1/2-res stroke detail directly into ``AuxAlphaFPNHead`` (learned from InkSep & ORLI v6).
    """

    def __init__(self, out_channels: int = 32, sigma_micro: float = 3.0) -> None:
        super().__init__()
        self.radius = max(1, int(round(2.5 * sigma_micro)))
        c = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (c / float(sigma_micro)) ** 2)
        k = k / k.sum()
        self.register_buffer("k_h", k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_v", k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)
        self.conv = nn.Sequential(
            nn.Conv2d(7, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            _gn(out_channels),
            nn.GELU(),
        )

    def forward(self, rgb01: torch.Tensor) -> torch.Tensor:
        in_dtype = rgb01.dtype
        x = rgb01.float().clamp(0.0, 1.0)
        _, _, h, w = x.shape
        mw = "reflect" if self.radius < w else "replicate"
        mh = "reflect" if self.radius < h else "replicate"
        bg = F.conv2d(F.pad(x, (self.radius, self.radius, 0, 0), mode=mw), self.k_h, groups=3)
        bg = F.conv2d(F.pad(bg, (0, 0, self.radius, self.radius), mode=mh), self.k_v, groups=3)
        delta_micro = (torch.log(bg.clamp_min(0.0) + 1e-3) - torch.log(x + 1e-3)).clamp(-2.5, 4.0)
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        bg_lum = F.avg_pool2d(F.pad(lum, (5, 5, 5, 5), mode="reflect"), kernel_size=11, stride=1)
        hp_lum = ((bg_lum - lum) * 4.0).clamp(-1.0, 2.0)
        feats7 = torch.cat([x, delta_micro, hp_lum], dim=1).to(dtype=in_dtype)
        return self.conv(feats7)


class AuxAlphaFPNHead(nn.Module):
    """Crisp 1/2-res FPN predicting 4-rotation-valid foreground α_ink logits.

    Fuses ConvNeXtV2 semantic levels (1/16, 1/8, 1/4) with the stride-2 ``MicroEdgeHalfStem``
    so thin 1–2 px strokes and faint pencil nibs stay sharp without bleeding into ruling/desks.
    """

    def __init__(self, dims: tuple[int, int, int] = (40, 80, 160), fpn_dim: int = 64, stem_dim: int = 32) -> None:
        super().__init__()
        self.edge_stem = MicroEdgeHalfStem(out_channels=stem_dim)
        self.p1 = nn.Sequential(nn.Conv2d(dims[0], fpn_dim, 1, bias=False), _gn(fpn_dim), nn.GELU())
        self.p2 = nn.Sequential(nn.Conv2d(dims[1], fpn_dim, 1, bias=False), _gn(fpn_dim), nn.GELU())
        self.p3 = nn.Sequential(nn.Conv2d(dims[2], fpn_dim, 1, bias=False), _gn(fpn_dim), nn.GELU())
        self.fuse2 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), _gn(fpn_dim), nn.GELU()
        )
        self.fuse1 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), _gn(fpn_dim), nn.GELU()
        )
        self.refine_half = nn.Sequential(
            nn.Conv2d(fpn_dim + stem_dim, 48, 3, padding=1, bias=False),
            _gn(48),
            nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            _gn(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1, bias=True),
        )
        nn.init.constant_(self.refine_half[-1].bias, -2.5)

    def forward(self, rgb01: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
        f3 = self.p3(s3)
        f2 = self.fuse2(self.p2(s2) + F.interpolate(f3, size=s2.shape[-2:], mode="bilinear", align_corners=False))
        f1 = self.fuse1(self.p1(s1) + F.interpolate(f2, size=s1.shape[-2:], mode="bilinear", align_corners=False))
        edge2 = self.edge_stem(rgb01)
        f1_up = F.interpolate(f1, size=edge2.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine_half(torch.cat([f1_up, edge2], dim=1))


def clean_ink_mask(alpha: torch.Tensor, thresh: float = 0.30) -> torch.Tensor:
    """Zero background sigmoid haze and remove isolated 1-px speckles without eroding thin strokes.

    Unlike 3×3 morphological erosion (which erases 1–2 px thin strokes), requiring >= 2 active
    pixels in a 3×3 neighborhood preserves continuous 1-px strokes while eliminating isolated specks
    and zeroing out soft background probability haze (< ``thresh``).
    """
    a = ((alpha.float() - float(thresh)).clamp_min(0.0)) / max(1e-4, 1.0 - float(thresh))
    active = (a > 0.0).float()
    # Keep pixel if it has at least 1 active 8-neighbor (>= 2/9 in 3x3 window)
    connected = (F.avg_pool2d(active, kernel_size=3, stride=1, padding=1) >= (1.9 / 9.0)).float()
    return a * connected


@torch.no_grad()
def compute_ink_bboxes_norm(
    alpha: torch.Tensor,
    *,
    thresh: float = 0.30,
    q_low: float = 0.02,
    q_high: float = 0.98,
    min_mass: float = 2e-4,
    pad_frac: float = 0.035,
) -> torch.Tensor:
    """Compute noise-robust normalized ink bounding boxes ``[B, 4] = (x0, y0, x1, y1)`` on GPU.

    Uses cumulative ink mass quantiles (2nd–98th percentile) on haze-zeroed, speckle-filtered α_ink
    so background probability haze never stretches the box to [0, 0, 1, 1] and stray specks cannot
    distort margins.
    """
    a = clean_ink_mask(alpha, thresh=thresh)
    B, _, H, W = a.shape
    device = a.device

    row_mass = a.sum(dim=-1).squeeze(1)  # [B, H]
    col_mass = a.sum(dim=-2).squeeze(1)  # [B, W]
    total_mass = row_mass.sum(dim=-1)    # [B]
    mean_ink = total_mass / float(H * W)

    row_cdf = row_mass.cumsum(dim=-1) / total_mass.clamp_min(1e-6).unsqueeze(-1)
    col_cdf = col_mass.cumsum(dim=-1) / total_mass.clamp_min(1e-6).unsqueeze(-1)

    y0_idx = (row_cdf < q_low).sum(dim=-1).clamp(0, H - 1)
    y1_idx = (row_cdf < q_high).sum(dim=-1).clamp(0, H - 1)
    x0_idx = (col_cdf < q_low).sum(dim=-1).clamp(0, W - 1)
    x1_idx = (col_cdf < q_high).sum(dim=-1).clamp(0, W - 1)

    x0 = (x0_idx.float() / float(max(W - 1, 1)) - pad_frac).clamp(0.0, 0.92)
    x1 = (x1_idx.float() / float(max(W - 1, 1)) + pad_frac).clamp(0.08, 1.0)
    y0 = (y0_idx.float() / float(max(H - 1, 1)) - pad_frac).clamp(0.0, 0.92)
    y1 = (y1_idx.float() / float(max(H - 1, 1)) + pad_frac).clamp(0.08, 1.0)

    # Ensure minimum sensible box span and safe fallback to full frame on blank pages
    too_small = ((x1 - x0) < 0.08) | ((y1 - y0) < 0.08) | (mean_ink < min_mass)
    x0 = torch.where(too_small, torch.zeros_like(x0), x0)
    y0 = torch.where(too_small, torch.zeros_like(y0), y0)
    x1 = torch.where(too_small, torch.ones_like(x1), x1)
    y1 = torch.where(too_small, torch.ones_like(y1), y1)
    return torch.stack([x0, y0, x1, y1], dim=-1).to(device=device)


def _crop_and_resize_grid_sample(
    feat: torch.Tensor,
    boxes_norm: torch.Tensor,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Vectorized GPU RoI-crop via ``F.grid_sample`` for one box per batch item.

    ``feat``: ``[B, C, H, W]``, ``boxes_norm``: ``[B, 4] = (x0, y0, x1, y1)`` in ``[0, 1]``.
    """
    B = feat.shape[0]
    device = feat.device
    ys = torch.linspace(0.0, 1.0, out_h, device=device, dtype=torch.float32)
    xs = torch.linspace(0.0, 1.0, out_w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [out_h, out_w]

    x0, y0, x1, y1 = boxes_norm.float().unbind(dim=-1)
    ux = x0[:, None, None] + (x1 - x0)[:, None, None] * gx[None, :, :]
    uy = y0[:, None, None] + (y1 - y0)[:, None, None] * gy[None, :, :]
    grid = torch.stack([ux * 2.0 - 1.0, uy * 2.0 - 1.0], dim=-1).to(dtype=feat.dtype)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class DirectionalMarginEncoder(nn.Module):
    """Noise-robust 1D row/col margin & axis encoder on detached, opened α_ink.

    Computes 4 smooth statistics per row/column inside the ink bounding box:
      - mean ink density
      - max ink density
      - soft 5th-percentile ink coordinate (robust leading edge)
      - soft 95th-percentile ink coordinate (robust trailing edge)
    """

    def __init__(self, grid_size: int = 128, out_dim: int = 128) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        half_dim = max(32, int(out_dim) // 2)
        self.row_net = self._make_1d_net(4, half_dim)
        self.col_net = self._make_1d_net(4, half_dim)
        self.proj = nn.Sequential(
            nn.Linear(half_dim * 2, int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.GELU(),
        )

    @staticmethod
    def _make_1d_net(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, stride=2, padding=2, bias=False),
            _gn(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            _gn(64),
            nn.GELU(),
            nn.Conv1d(64, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_ch),
            nn.GELU(),
            # Keep 4 ordered positional bins (NOT GAP!) to preserve top-vs-bottom / left-vs-right
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(1),
            nn.Linear(out_ch * 4, out_ch),
            nn.LayerNorm(out_ch),
            nn.GELU(),
        )

    @staticmethod
    def _axis_profile(grid: torch.Tensor) -> torch.Tensor:
        """Compute ``[B, 4, L]`` profile along the last-but-one axis (averaging/quantiling last axis)."""
        # grid: [B, L, M] in [0, 1]
        B, L, M = grid.shape
        mean_v = grid.mean(dim=-1)
        max_v = grid.amax(dim=-1)
        mass = grid.sum(dim=-1)  # [B, L]
        active = (mass > 0.25).float()
        cdf = grid.cumsum(dim=-1) / mass.clamp_min(1e-5).unsqueeze(-1)
        # Soft 5th and 95th percentile coordinates in [0, 1] (immune to 1-px noise specks)
        q05 = torch.sigmoid(24.0 * (0.05 - cdf)).mean(dim=-1) * active + 0.5 * (1.0 - active)
        q95 = torch.sigmoid(24.0 * (0.95 - cdf)).mean(dim=-1) * active + 0.5 * (1.0 - active)
        return torch.stack([mean_v, max_v, q05, q95], dim=1)

    def forward(self, alpha_prob: torch.Tensor, boxes_norm: torch.Tensor) -> torch.Tensor:
        # Strictly detached haze-zeroed, speckle-filtered auxiliary feature map (preserves thin strokes!)
        with torch.no_grad():
            a_clean = clean_ink_mask(alpha_prob.detach(), thresh=0.30)
            canon = _crop_and_resize_grid_sample(a_clean, boxes_norm, self.grid_size, self.grid_size).squeeze(1)
            row_prof = self._axis_profile(canon)                  # [B, 4, G] (each row across x)
            col_prof = self._axis_profile(canon.transpose(1, 2))  # [B, 4, G] (each col across y)
        row_prof = row_prof.to(dtype=alpha_prob.dtype)
        col_prof = col_prof.to(dtype=alpha_prob.dtype)
        return self.proj(torch.cat([self.row_net(row_prof), self.col_net(col_prof)], dim=-1))


class InkBBoxSpatialGrid(nn.Module):
    """Ink-gated S3/S4 features + text-block-relative CoordConv pooled into an 8×8 grid."""

    def __init__(self, s3_dim: int = 160, s4_dim: int = 320, grid_size: int = 8, out_dim: int = 256) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.fuse_enc = nn.Sequential(
            nn.Conv2d(s3_dim + s4_dim, 128, kernel_size=1, bias=False),
            _gn(128),
            nn.GELU(),
        )
        # 128 fused features + 1 alpha channel + 2 CoordConv (x_rel, y_rel)
        self.grid_net = nn.Sequential(
            nn.Conv2d(131, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 8 -> 4
            _gn(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 4 -> 2
            _gn(128),
            nn.GELU(),
            nn.Flatten(1),  # 128 * 2 * 2 = 512 (for grid_size=8)
            nn.Linear(128 * ((self.grid_size // 4) ** 2), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.GELU(),
        )
        coords = torch.linspace(-1.0, 1.0, self.grid_size, dtype=torch.float32)
        cy, cx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([cx, cy], dim=0).unsqueeze(0), persistent=False)

    def forward(
        self,
        s3: torch.Tensor,
        s4: torch.Tensor,
        alpha_prob: torch.Tensor,
        boxes_norm: torch.Tensor,
    ) -> torch.Tensor:
        s4_up = F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse_enc(torch.cat([s3, s4_up], dim=1))
        a_s3 = _safe_downsample(alpha_prob.detach(), (s3.shape[-2], s3.shape[-1]))
        # Soft ink gating (0.15 floor preserves subtle context if α_ink is faint)
        gated = fused * (0.15 + 0.85 * a_s3)
        roi_feat = _crop_and_resize_grid_sample(gated, boxes_norm, self.grid_size, self.grid_size)
        roi_alpha = _crop_and_resize_grid_sample(a_s3, boxes_norm, self.grid_size, self.grid_size)
        coords = self.coord_grid.expand(roi_feat.shape[0], -1, -1, -1).to(dtype=roi_feat.dtype)
        return self.grid_net(torch.cat([roi_feat, roi_alpha, coords], dim=1))


class GpuInkGuidedCropSampler(nn.Module):
    """Pure-GPU ink-guided crop sampler with boundary targeting + full-page fallback.

    Zero CPU<->GPU round-trips. For each image in batch ``B``, selects ``K = K_int + K_edge + K_fb``
    square crop boxes:
      - ``K_int`` (6): highest foreground α_ink energy peaks (vectorized GPU greedy NMS).
      - ``K_edge`` (4): highest ink energy strips along Left, Right, Top, Bottom edges of the ink bbox
        (explicitly capturing Hebrew bullets/numbering and end-of-line punctuation).
      - ``K_fb`` (2): deterministic strided page-level fallback boxes (plus optional random crop mixing
        during training) so Detail never collapses even if α_ink misses faint pencil strokes.
    Extracts all ``B * K`` crops in a single batched ``F.grid_sample`` on GPU.
    """

    def __init__(
        self,
        crop_size: int = 192,
        num_interior: int = 6,
        num_edge: int = 4,
        num_fallback: int = 2,
        train_random_crop_prob: float = 0.15,
        multiscale: bool = False,
    ) -> None:
        super().__init__()
        self.crop_size = int(crop_size)
        self.num_interior = int(num_interior)
        self.num_edge = int(num_edge)
        self.num_fallback = int(num_fallback)
        self.train_random_crop_prob = float(train_random_crop_prob)
        self.multiscale = bool(multiscale)
        self.delta_prep = CropDeltaIPrep(sigma=5.0)

        lin = torch.linspace(-1.0, 1.0, self.crop_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("base_gx", gx.view(1, 1, self.crop_size, self.crop_size), persistent=False)
        self.register_buffer("base_gy", gy.view(1, 1, self.crop_size, self.crop_size), persistent=False)

    @property
    def num_crops(self) -> int:
        if self.multiscale:
            return 12
        return self.num_interior + self.num_edge + self.num_fallback

    @torch.no_grad()
    def select_crop_centers_and_radii(
        self,
        alpha_prob: torch.Tensor,
        boxes_norm: torch.Tensor,
        *,
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(centers_xy [B, K, 2], radii [B, K])`` in normalized ``[0, 1]`` square coords."""
        B, _, H, W = alpha_prob.shape
        device = alpha_prob.device
        a = clean_ink_mask(alpha_prob.detach(), thresh=0.30)
        # Work on a compact 48x48 energy grid for sub-millisecond GPU selection
        G = 48
        a_g = _safe_downsample(a, (G, G))  # [B, 1, G, G]
        ys_g = torch.linspace(0.5 / G, 1.0 - 0.5 / G, G, device=device)
        xs_g = torch.linspace(0.5 / G, 1.0 - 0.5 / G, G, device=device)
        yy_g, xx_g = torch.meshgrid(ys_g, xs_g, indexing="ij")  # [G, G]

        if self.multiscale:
            # Multi-scale human-like pyramid (K = 12, 100% 90°-rotation-equivariant):
            #   [0..1]   2 Macro crops (tight whole-ink + zoomed-out context, even beyond [0,1])
            #   [2..5]   4 Medium crops (multi-word / 2–4 line blocks via 9x9 pooled energy + NMS)
            #   [6..10]  5 Fine crops (crisp high-res glyph peaks via 5x5 pooled energy + NMS)
            #   [11]     1 Full-page center fallback (guarantees coverage if α_ink misses faint pencil)
            x0, y0, x1, y1 = boxes_norm.float().unbind(dim=-1)
            mx = 0.5 * (x0 + x1)
            my = 0.5 * (y0 + y1)
            span_x = (x1 - x0).clamp(0.10, 1.0)
            span_y = (y1 - y0).clamp(0.10, 1.0)
            max_span = torch.maximum(span_x, span_y)
            min_span = torch.minimum(span_x, span_y)

            r_mac1 = (0.56 * max_span).clamp(0.18, 0.50)
            r_mac2 = (0.80 * max_span).clamp(0.30, 0.60)
            r_med = (0.30 * max_span).clamp(0.15, 0.28)
            r_fine = (0.15 * min_span).clamp(0.065, 0.115)
            if training:
                r_mac1 = (r_mac1 * torch.empty_like(r_mac1).uniform_(0.90, 1.12)).clamp(0.16, 0.54)
                r_mac2 = (r_mac2 * torch.empty_like(r_mac2).uniform_(0.92, 1.12)).clamp(0.28, 0.64)
                r_med = (r_med * torch.empty_like(r_med).uniform_(0.88, 1.14)).clamp(0.13, 0.31)
                r_fine = (r_fine * torch.empty_like(r_fine).uniform_(0.85, 1.18)).clamp(0.06, 0.13)

            centers: list[torch.Tensor] = []
            radii: list[torch.Tensor] = []

            # 1. 2 Macro views centered on the ink bounding box
            c_mac = torch.stack([mx, my], dim=-1)
            if training:
                jit1 = torch.empty_like(c_mac).uniform_(-0.03, 0.03) * max_span.unsqueeze(-1)
                jit2 = torch.empty_like(c_mac).uniform_(-0.03, 0.03) * max_span.unsqueeze(-1)
                centers.append(c_mac + jit1)
                centers.append(c_mac + jit2)
            else:
                centers.append(c_mac)
                centers.append(c_mac)
            radii.append(r_mac1)
            radii.append(r_mac2)

            # 2. 4 Medium multi-word views via wider 9x9 energy map + NMS
            energy_med = F.avg_pool2d(a_g, kernel_size=9, stride=1, padding=4).squeeze(1)
            work_m = energy_med.clone()
            nms_m2 = 0.16 ** 2
            for _ in range(4):
                flat_idx = work_m.view(B, -1).argmax(dim=-1)
                cx = ((flat_idx % G).float() + 0.5) / float(G)
                cy = ((flat_idx // G).float() + 0.5) / float(G)
                centers.append(torch.stack([cx, cy], dim=-1))
                radii.append(r_med)
                dist2 = (xx_g[None, :, :] - cx[:, None, None]) ** 2 + (yy_g[None, :, :] - cy[:, None, None]) ** 2
                work_m = work_m.masked_fill(dist2 < nms_m2, -1.0)

            # 3. 5 Fine high-res glyph views via crisp 5x5 energy map + NMS
            energy_fine = F.avg_pool2d(a_g, kernel_size=5, stride=1, padding=2).squeeze(1)
            work_f = energy_fine.clone()
            nms_f2 = 0.10 ** 2
            for _ in range(5):
                flat_idx = work_f.view(B, -1).argmax(dim=-1)
                cx = ((flat_idx % G).float() + 0.5) / float(G)
                cy = ((flat_idx // G).float() + 0.5) / float(G)
                centers.append(torch.stack([cx, cy], dim=-1))
                radii.append(r_fine)
                dist2 = (xx_g[None, :, :] - cx[:, None, None]) ** 2 + (yy_g[None, :, :] - cy[:, None, None]) ** 2
                work_f = work_f.masked_fill(dist2 < nms_f2, -1.0)

            # 4. 1 Full-page rotation-invariant center fallback
            centers.append(torch.full((B, 2), 0.5, device=device, dtype=torch.float32))
            radii.append(torch.full((B,), 0.49, device=device, dtype=torch.float32))

            centers_t = torch.stack(centers, dim=1)  # [B, 12, 2]
            radii_t = torch.stack(radii, dim=1)      # [B, 12]

            if training and self.train_random_crop_prob > 0.0:
                # Only randomize Medium/Fine crops (indices 2..10); keep Macro + FB anchors intact
                rand_mask = torch.zeros((B, 12), device=device, dtype=torch.bool)
                rand_mask[:, 2:11] = torch.rand((B, 9), device=device) < self.train_random_crop_prob
                rand_xy = torch.empty((B, 12, 2), device=device).uniform_(0.16, 0.84)
                centers_t = torch.where(rand_mask.unsqueeze(-1), rand_xy, centers_t)

            # Safe clamping: stays inside [0, 1] when r <= 0.5; smoothly centers at 0.5 when r > 0.5 (zoomed out)
            lo = torch.minimum(radii_t, torch.full_like(radii_t, 0.5))
            hi = torch.maximum(1.0 - radii_t, torch.full_like(radii_t, 0.5))
            cx_c = torch.clamp(centers_t[..., 0], min=lo, max=hi)
            cy_c = torch.clamp(centers_t[..., 1], min=lo, max=hi)
            return torch.stack([cx_c, cy_c], dim=-1), radii_t

        energy = F.avg_pool2d(a_g, kernel_size=5, stride=1, padding=2).squeeze(1)  # [B, G, G]

        # Tighter zoomed square crop half-size in [0.065, 0.115] (~13%..23% of page side -> 2–4 crisp lines!)
        span_x = (boxes_norm[:, 2] - boxes_norm[:, 0]).clamp(0.15, 1.0)
        span_y = (boxes_norm[:, 3] - boxes_norm[:, 1]).clamp(0.15, 1.0)
        base_r = (0.16 * torch.minimum(span_x, span_y)).clamp(0.065, 0.115)  # [B]
        if training:
            jitter = torch.empty_like(base_r).uniform_(0.85, 1.18)
            base_r = (base_r * jitter).clamp(0.06, 0.13)

        centers: list[torch.Tensor] = []
        radii: list[torch.Tensor] = []

        # 1. K_int dense interior peaks with vectorized GPU NMS
        work = energy.clone()
        nms_r2 = (0.10 ** 2)
        for _ in range(self.num_interior):
            flat_idx = work.view(B, -1).argmax(dim=-1)
            py = (flat_idx // G).float()
            px = (flat_idx % G).float()
            cx = (px + 0.5) / float(G)
            cy = (py + 0.5) / float(G)
            centers.append(torch.stack([cx, cy], dim=-1))
            radii.append(base_r)
            dist2 = (xx_g[None, :, :] - cx[:, None, None]) ** 2 + (yy_g[None, :, :] - cy[:, None, None]) ** 2
            work = work.masked_fill(dist2 < nms_r2, -1.0)

        # 2. K_edge boundary crops along Left, Right, Top, Bottom edges of the ink bbox
        x0, y0, x1, y1 = boxes_norm.float().unbind(dim=-1)
        band = (0.12 * torch.minimum(span_x, span_y)).clamp(0.05, 0.14)
        edge_masks = [
            # Left edge of ink block
            (xx_g[None] >= (x0 - 0.02)[:, None, None]) & (xx_g[None] <= (x0 + band)[:, None, None])
            & (yy_g[None] >= y0[:, None, None]) & (yy_g[None] <= y1[:, None, None]),
            # Right edge of ink block
            (xx_g[None] >= (x1 - band)[:, None, None]) & (xx_g[None] <= (x1 + 0.02)[:, None, None])
            & (yy_g[None] >= y0[:, None, None]) & (yy_g[None] <= y1[:, None, None]),
            # Top edge of ink block
            (yy_g[None] >= (y0 - 0.02)[:, None, None]) & (yy_g[None] <= (y0 + band)[:, None, None])
            & (xx_g[None] >= x0[:, None, None]) & (xx_g[None] <= x1[:, None, None]),
            # Bottom edge of ink block
            (yy_g[None] >= (y1 - band)[:, None, None]) & (yy_g[None] <= (y1 + 0.02)[:, None, None])
            & (xx_g[None] >= x0[:, None, None]) & (xx_g[None] <= x1[:, None, None]),
        ]
        for e_i in range(self.num_edge):
            mask = edge_masks[e_i % 4]
            masked_e = energy.masked_fill(~mask, -1.0)
            best_v, flat_idx = masked_e.view(B, -1).max(dim=-1)
            py = (flat_idx // G).float()
            px = (flat_idx % G).float()
            cx = (px + 0.5) / float(G)
            cy = (py + 0.5) / float(G)
            # Fallback to geometric edge midpoint if mask had no positive cell
            fallback_xy = [
                torch.stack([x0 + 0.5 * base_r, 0.5 * (y0 + y1)], dim=-1),
                torch.stack([x1 - 0.5 * base_r, 0.5 * (y0 + y1)], dim=-1),
                torch.stack([0.5 * (x0 + x1), y0 + 0.5 * base_r], dim=-1),
                torch.stack([0.5 * (x0 + x1), y1 - 0.5 * base_r], dim=-1),
            ][e_i % 4]
            xy = torch.where((best_v > 0.0)[:, None], torch.stack([cx, cy], dim=-1), fallback_xy)
            centers.append(xy)
            radii.append(base_r)

        # 3. K_fb full-page strided fallback crops (guarantees coverage even when α_ink misses faint ink)
        fb_anchors = [
            (0.35, 0.35),
            (0.65, 0.65),
            (0.65, 0.35),
            (0.35, 0.65),
        ]
        for f_i in range(self.num_fallback):
            fx, fy = fb_anchors[f_i % len(fb_anchors)]
            c_fb = torch.tensor([fx, fy], device=device, dtype=torch.float32).unsqueeze(0).expand(B, 2)
            centers.append(c_fb)
            radii.append(torch.full((B,), 0.115, device=device, dtype=torch.float32))

        centers_t = torch.stack(centers, dim=1)  # [B, K, 2]
        radii_t = torch.stack(radii, dim=1)      # [B, K]

        # During training, randomly replace a small fraction of crops with uniform random crops
        # so Detail stays resilient even under sparse or noisy α_ink maps.
        if training and self.train_random_crop_prob > 0.0:
            K = centers_t.shape[1]
            rand_mask = torch.rand((B, K), device=device) < self.train_random_crop_prob
            rand_xy = torch.empty((B, K, 2), device=device).uniform_(0.16, 0.84)
            centers_t = torch.where(rand_mask.unsqueeze(-1), rand_xy, centers_t)

        # Keep crop windows cleanly inside [0, 1]^2
        cx_c = centers_t[..., 0].clamp(min=radii_t, max=1.0 - radii_t)
        cy_c = centers_t[..., 1].clamp(min=radii_t, max=1.0 - radii_t)
        return torch.stack([cx_c, cy_c], dim=-1), radii_t

    def forward(
        self,
        detail_rgb01: torch.Tensor,
        alpha_prob: torch.Tensor,
        boxes_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract ``[B, K, 4, crop_size, crop_size]`` crops ``[ΔI_RGB, α_ink]`` on GPU.

        ``detail_rgb01``: ``[B, 3, H_hi, W_hi]`` square letterboxed RGB in ``[0, 1]``
        aligned with ``alpha_prob`` ``[B, 1, H4, W4]``.
        Returns ``(crops4, centers_xy, radii)``.
        """
        B = detail_rgb01.shape[0]
        K = self.num_crops
        centers, radii = self.select_crop_centers_and_radii(
            alpha_prob, boxes_norm, training=self.training
        )  # [B, K, 2], [B, K]

        # Build [B, K, C_h, C_w, 2] sampling grid in [-1, 1]
        cx = centers[..., 0].view(B, K, 1, 1)
        cy = centers[..., 1].view(B, K, 1, 1)
        r = radii.view(B, K, 1, 1)
        ux = cx + r * self.base_gx
        uy = cy + r * self.base_gy
        grid = torch.stack([ux * 2.0 - 1.0, uy * 2.0 - 1.0], dim=-1)  # [B, K, Ch, Cw, 2]

        if self.multiscale:
            # Antialiased 3-level GPU mipmap pyramid so Macro & Medium crops never drop thin strokes!
            H_hi, W_hi = detail_rgb01.shape[-2:]
            rgb_l0 = detail_rgb01
            rgb_l1 = _safe_downsample(
                detail_rgb01, (max(self.crop_size, H_hi // 2), max(self.crop_size, W_hi // 2))
            )
            rgb_l2 = _safe_downsample(
                rgb_l1, (max(self.crop_size, H_hi // 4), max(self.crop_size, W_hi // 4))
            )
            alp_l0 = alpha_prob.detach()
            alp_l1 = _safe_downsample(
                alp_l0,
                (max(self.crop_size, alp_l0.shape[-2] // 2), max(self.crop_size, alp_l0.shape[-1] // 2)),
            )

            def _sample_subset(
                src_rgb: torch.Tensor, src_alp: torch.Tensor, idx: list[int]
            ) -> tuple[torch.Tensor, torch.Tensor]:
                g_sub = grid[:, idx]  # [B, M, Ch, Cw, 2]
                M = len(idx)
                g_pack = g_sub.permute(0, 2, 1, 3, 4).reshape(B, self.crop_size, M * self.crop_size, 2)
                r_pack = F.grid_sample(
                    src_rgb, g_pack.to(dtype=src_rgb.dtype), mode="bilinear", padding_mode="border", align_corners=False
                )
                a_pack = F.grid_sample(
                    src_alp, g_pack.to(dtype=src_alp.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
                )
                r_out = r_pack.view(B, 3, self.crop_size, M, self.crop_size).permute(0, 3, 1, 2, 4)
                a_out = a_pack.view(B, 1, self.crop_size, M, self.crop_size).permute(0, 3, 1, 2, 4)
                return r_out, a_out

            # [0, 1] Macro + [11] Full-page FB -> Quarter-res mipmap (antialiased!)
            r_mac, a_mac = _sample_subset(rgb_l2, alp_l1, [0, 1, 11])
            # [2, 3, 4, 5] Medium -> Half-res mipmap
            r_med, a_med = _sample_subset(rgb_l1, alp_l0, [2, 3, 4, 5])
            # [6, 7, 8, 9, 10] Fine -> Native full-res
            r_fin, a_fin = _sample_subset(rgb_l0, alp_l0, [6, 7, 8, 9, 10])

            # Reassemble in exact K=12 order: [MAC1, MAC2, MED1..4, FINE1..5, FB1]
            rgb_crops = torch.cat([r_mac[:, :2], r_med, r_fin, r_mac[:, 2:]], dim=1).reshape(
                B * K, 3, self.crop_size, self.crop_size
            )
            alpha_crops = torch.cat([a_mac[:, :2], a_med, a_fin, a_mac[:, 2:]], dim=1).reshape(
                B * K, 1, self.crop_size, self.crop_size
            )
        else:
            # Legacy v1/v2 single-level batched grid_sample
            grid_packed = grid.permute(0, 2, 1, 3, 4).reshape(B, self.crop_size, K * self.crop_size, 2)
            rgb_packed = F.grid_sample(
                detail_rgb01,
                grid_packed.to(dtype=detail_rgb01.dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # [B, 3, Ch, K*Cw]
            alpha_packed = F.grid_sample(
                alpha_prob.detach(),
                grid_packed.to(dtype=alpha_prob.dtype),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # [B, 1, Ch, K*Cw]

            rgb_crops = (
                rgb_packed.view(B, 3, self.crop_size, K, self.crop_size)
                .permute(0, 3, 1, 2, 4)
                .reshape(B * K, 3, self.crop_size, self.crop_size)
            )
            alpha_crops = (
                alpha_packed.view(B, 1, self.crop_size, K, self.crop_size)
                .permute(0, 3, 1, 2, 4)
                .reshape(B * K, 1, self.crop_size, self.crop_size)
            )

        prep6_crops = self.delta_prep(rgb_crops)  # [B*K, 6, Ch, Cw] = [norm_RGB(3), ΔI_micro(3)]
        crops7 = torch.cat([prep6_crops, alpha_crops.to(dtype=prep6_crops.dtype)], dim=1)
        return crops7.view(B, K, 7, self.crop_size, self.crop_size), centers, radii


class GatedAttentionMIL(nn.Module):
    """Ilse-style gated attention pooling over K detail crop embeddings."""

    def __init__(self, in_dim: int = 320, hidden_dim: int = 128, out_dim: int = 256) -> None:
        super().__init__()
        self.att_v = nn.Linear(in_dim, hidden_dim)
        self.att_u = nn.Linear(in_dim, hidden_dim)
        self.att_w = nn.Linear(hidden_dim, 1)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self, h: torch.Tensor, keep_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, K, D]
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)  # [B, K]
        if keep_mask is not None:
            a = a.masked_fill(~keep_mask.bool(), -1e4)
        w = torch.softmax(a, dim=-1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        return self.proj(pooled), w


class OrientHebModel(nn.Module):
    """Dual-stream 4-way Hebrew orientation model (Glance layout + Detail native script)."""

    def __init__(self, config: OrientHebConfig | None = None, pretrained_backbone: bool = False) -> None:
        super().__init__()
        self.config = config or OrientHebConfig()
        cfg = self.config

        self.rlum_prep = IsotropicRlumPrep()

        # Stream 1: Ink Localizer ConvNeXtV2-Atto (9-ch R_lum stem)
        # In detail_only_orient mode (v3), only stages (0, 1, 2) are needed for α_ink FPN localization.
        glance_indices = (0, 1, 2) if cfg.detail_only_orient else (0, 1, 2, 3)
        self.glance_enc = timm.create_model(
            cfg.backbone_name,
            pretrained=pretrained_backbone,
            features_only=True,
            out_indices=glance_indices,
        )
        if not isinstance(getattr(self.glance_enc, "stem_0", None), nn.Conv2d):
            raise RuntimeError(f"Expected ConvNeXtV2 stem_0 Conv2d on {cfg.backbone_name}")
        self.glance_enc.stem_0 = GatedExtraChannelStem(self.glance_enc.stem_0, extra_channels=6)
        g_dims = tuple(int(self.glance_enc.feature_info.channels(i)) for i in range(len(glance_indices)))

        self.alpha_head = AuxAlphaFPNHead(dims=(g_dims[0], g_dims[1], g_dims[2]), fpn_dim=64)
        if cfg.detail_only_orient:
            self.margin_enc = None
            self.roi_grid = None
            self.glance_head = None
        else:
            self.margin_enc = DirectionalMarginEncoder(grid_size=cfg.margin_grid_size, out_dim=cfg.margin_dim)
            self.roi_grid = InkBBoxSpatialGrid(
                s3_dim=g_dims[2], s4_dim=g_dims[3], grid_size=cfg.roi_grid_size, out_dim=cfg.glance_dim
            )
            self.glance_head = nn.Linear(cfg.margin_dim + cfg.glance_dim, 4)

        # Stream 2: Ink-guided Multi-Scale Crop Pyramid + Detail ConvNeXtV2-Atto (7-ch [norm_RGB, ΔI_micro, α_ink])
        self.crop_sampler = GpuInkGuidedCropSampler(
            crop_size=cfg.crop_size,
            num_interior=cfg.num_interior_crops,
            num_edge=cfg.num_edge_crops,
            num_fallback=cfg.num_fallback_crops,
            train_random_crop_prob=cfg.train_random_crop_prob,
            multiscale=cfg.multiscale_crops,
        )
        detail_indices = (2, 3) if cfg.use_detail_s3 else (3,)
        self.detail_enc = timm.create_model(
            cfg.detail_backbone_name,
            pretrained=pretrained_backbone,
            features_only=True,
            out_indices=detail_indices,
        )
        # 7-ch input: [norm_RGB (3 -> pretrained rgb_conv), ΔI_micro (3) + α_ink (1) -> gated extra_conv]
        self.detail_enc.stem_0 = GatedExtraChannelStem(self.detail_enc.stem_0, extra_channels=4)
        d_chans = [int(c) for c in self.detail_enc.feature_info.channels()]
        d_dim = d_chans[-1]
        d_s3_dim = d_chans[0] if cfg.use_detail_s3 else 0
        # Preserve top/bottom & left/right asymmetry inside each 192x192 crop (bullets & punctuation)
        self.detail_quad_proj = nn.Sequential(
            nn.Conv2d(d_dim, d_dim // 4, kernel_size=1, bias=False),
            _gn(d_dim // 4),
            nn.GELU(),
        )
        crop_emb_dim = d_s3_dim + d_dim * 2
        mil_hidden = 192 if crop_emb_dim >= 1024 else 128
        self.detail_mil = GatedAttentionMIL(in_dim=crop_emb_dim, hidden_dim=mil_hidden, out_dim=cfg.detail_dim)
        self.detail_head = nn.Linear(cfg.detail_dim, 4)

        # Training-only auxiliary Hebrew Character Presence head (37 classes: 27 Hebrew incl. ךםןףץ + 10 digits)
        if cfg.use_char_aux:
            self.char_head: nn.Module | None = nn.Sequential(
                nn.LayerNorm(crop_emb_dim),
                nn.Linear(crop_emb_dim, 256),
                nn.GELU(),
                nn.Linear(256, len(HEBREW_CHAR_VOCAB)),
            )
        else:
            self.char_head = None

        # Optional Dual-Stream Fusion Head (legacy v1/v2; omitted in v3 detail_only_orient mode)
        if cfg.detail_only_orient:
            self.glance_fuse_proj = None
            self.detail_fuse_norm = None
            self.fusion = None
            self.head = None
        else:
            if cfg.balanced_fusion:
                # Equal 50/50 normalized channel budget (256 + 256) so Glance cannot overwhelm Detail
                self.glance_fuse_proj = nn.Sequential(
                    nn.Linear(cfg.margin_dim + cfg.glance_dim, cfg.detail_dim),
                    nn.LayerNorm(cfg.detail_dim),
                    nn.GELU(),
                )
                self.detail_fuse_norm = nn.LayerNorm(cfg.detail_dim)
                fused_in = cfg.detail_dim * 2
                fuse_drop = 0.20
            else:
                self.glance_fuse_proj = None
                self.detail_fuse_norm = None
                fused_in = cfg.margin_dim + cfg.glance_dim + cfg.detail_dim
                fuse_drop = 0.15
            self.fusion = nn.Sequential(
                nn.LayerNorm(fused_in),
                nn.Linear(fused_in, 384),
                nn.GELU(),
                nn.Dropout(fuse_drop),
                nn.Linear(384, cfg.fusion_dim),
                nn.LayerNorm(cfg.fusion_dim),
                nn.GELU(),
            )
            self.head = nn.Linear(cfg.fusion_dim, 4)
        self.register_buffer("temperature", torch.tensor(float(cfg.temperature), dtype=torch.float32))

    def _extract_crop_embeddings(self, crops4: torch.Tensor) -> torch.Tensor:
        """Encode ``crops4 [B, K, 7, Ch, Cw]`` -> ``crop_emb [B, K, C_emb]``."""
        B, K, C, Ch, Cw = crops4.shape
        feats = self.detail_enc(crops4.reshape(B * K, C, Ch, Cw))
        if self.config.use_detail_s3:
            feat_s3, feat_s4 = feats[0], feats[1]
            s3_gap = feat_s3.mean(dim=(-2, -1))
            s4_gap = feat_s4.mean(dim=(-2, -1))
            s4_quad = _safe_downsample(self.detail_quad_proj(feat_s4), (2, 2)).flatten(1)
            return torch.cat([s3_gap, s4_gap, s4_quad], dim=-1).view(B, K, -1)
        feat_s4 = feats[0]
        gap = feat_s4.mean(dim=(-2, -1))
        quad = _safe_downsample(self.detail_quad_proj(feat_s4), (2, 2)).flatten(1)
        return torch.cat([gap, quad], dim=-1).view(B, K, -1)

    def encode_detail_crops(
        self,
        crops4: torch.Tensor,
        *,
        apply_scale_dropout: bool = False,
        return_aux: bool = False,
    ) -> tuple[Any, ...]:
        """Encode ``crops4 [B, K, 7, Ch, Cw]`` -> ``(detail_vec, detail_logits, weights[, aux_dict])``."""
        crop_emb = self._extract_crop_embeddings(crops4)  # [B, K, C_emb]
        B, K, _ = crop_emb.shape

        keep_mask: torch.Tensor | None = None
        if apply_scale_dropout and self.config.scale_group_dropout and self.config.multiscale_crops and K == 12:
            # Randomly drop one scale group per sample during training so MIL cannot collapse onto FINE:
            #   25% drop FINE [6..10], 20% drop MED [2..5], 15% drop MAC+FB [0,1,11], 40% keep all 12.
            keep_mask = torch.ones((B, K), device=crop_emb.device, dtype=torch.bool)
            u = torch.rand(B, device=crop_emb.device)
            drop_fine = u < 0.25
            drop_med = (u >= 0.25) & (u < 0.45)
            drop_mac = (u >= 0.45) & (u < 0.60)
            if drop_fine.any():
                keep_mask[drop_fine, 6:11] = False
            if drop_med.any():
                keep_mask[drop_med, 2:6] = False
            if drop_mac.any():
                keep_mask[drop_mac, 0] = False
                keep_mask[drop_mac, 1] = False
                keep_mask[drop_mac, 11] = False

        detail_vec, crop_weights = self.detail_mil(crop_emb, keep_mask=keep_mask)
        detail_logits = self.detail_head(detail_vec)

        if not return_aux:
            return detail_vec, detail_logits, crop_weights

        aux: dict[str, torch.Tensor] = {}
        if self.config.multiscale_crops and K == 12:
            mac_v, _ = self.detail_mil(crop_emb[:, [0, 1, 11]])
            med_v, _ = self.detail_mil(crop_emb[:, 2:6])
            fin_v, _ = self.detail_mil(crop_emb[:, 6:11])
            aux["mac_logits"] = self.detail_head(mac_v)
            aux["med_logits"] = self.detail_head(med_v)
            aux["fine_logits"] = self.detail_head(fin_v)
        if self.char_head is not None:
            aux["char_logits"] = self.char_head(crop_emb)  # [B, K, 37]
        return detail_vec, detail_logits, crop_weights, aux

    @torch.no_grad()
    def predict_char_probs_on_crops(self, crops4: torch.Tensor) -> torch.Tensor | None:
        """Predict per-crop upright Hebrew+digit character presence probabilities ``[B, K, 37]``."""
        if self.char_head is None:
            return None
        crop_emb = self._extract_crop_embeddings(crops4)
        return torch.sigmoid(self.char_head(crop_emb).float())

    def forward(
        self,
        glance_rgb01: torch.Tensor,
        detail_rgb01: torch.Tensor | None = None,
        *,
        apply_modality_dropout: bool | None = None,
        return_crops: bool = False,
        return_aux: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on square-letterboxed ``glance_rgb01`` (and optional higher-res ``detail_rgb01``)."""
        if detail_rgb01 is None:
            detail_rgb01 = glance_rgb01
        if tuple(glance_rgb01.shape[-2:]) != (self.config.glance_size, self.config.glance_size):
            glance_in = _safe_downsample(glance_rgb01, (self.config.glance_size, self.config.glance_size))
        else:
            glance_in = glance_rgb01

        prep9 = self.rlum_prep(glance_in)
        g_feats = self.glance_enc(prep9)
        s1, s2, s3 = g_feats[0], g_feats[1], g_feats[2]
        alpha_logits = self.alpha_head(glance_in, s1, s2, s3)
        alpha_prob = torch.sigmoid(alpha_logits)
        ink_fraction = clean_ink_mask(alpha_prob.detach(), thresh=0.30).mean(dim=(1, 2, 3))
        boxes_norm = compute_ink_bboxes_norm(alpha_prob)

        do_mod_drop = self.training if apply_modality_dropout is None else bool(apply_modality_dropout)
        want_aux = self.training if return_aux is None else bool(return_aux)

        # Stream 2: Detail (ink-guided multi-scale crops -> Detail CNN -> Gated MIL)
        crops4, crop_centers, crop_radii = self.crop_sampler(detail_rgb01, alpha_prob, boxes_norm)
        if want_aux:
            detail_vec, detail_logits, crop_weights, detail_aux = self.encode_detail_crops(
                crops4, apply_scale_dropout=do_mod_drop, return_aux=True
            )
        else:
            detail_vec, detail_logits, crop_weights = self.encode_detail_crops(
                crops4, apply_scale_dropout=do_mod_drop, return_aux=False
            )
            detail_aux = {}

        if self.config.detail_only_orient:
            # v3: Ink localizer guides Multi-Scale Detail crops; Detail MIL is the sole orientation head
            logits = detail_logits
            glance_logits = detail_logits.detach()
        else:
            # Legacy v1/v2 Dual-Stream Glance + Fusion
            assert self.margin_enc is not None and self.roi_grid is not None and self.glance_head is not None
            assert self.fusion is not None and self.head is not None
            s4 = g_feats[3]
            margin_vec = self.margin_enc(alpha_prob, boxes_norm)
            layout_vec = self.roi_grid(s3, s4, alpha_prob, boxes_norm)
            do_mod_drop = self.training if apply_modality_dropout is None else bool(apply_modality_dropout)
            if do_mod_drop and self.config.drop_margin_prob > 0.0:
                keep_m = (torch.rand(margin_vec.shape[0], device=margin_vec.device) >= self.config.drop_margin_prob)
                margin_vec = margin_vec * keep_m.to(dtype=margin_vec.dtype).unsqueeze(-1)
            glance_vec = torch.cat([margin_vec, layout_vec], dim=-1)
            glance_logits = self.glance_head(glance_vec)

            g_for_fuse = self.glance_fuse_proj(glance_vec) if self.glance_fuse_proj is not None else glance_vec
            d_for_fuse = self.detail_fuse_norm(detail_vec) if self.detail_fuse_norm is not None else detail_vec

            if do_mod_drop and (self.config.drop_glance_prob > 0.0 or self.config.drop_detail_prob > 0.0):
                B = g_for_fuse.shape[0]
                u = torch.rand(B, device=g_for_fuse.device)
                drop_g = u < self.config.drop_glance_prob
                drop_d = (u >= self.config.drop_glance_prob) & (
                    u < self.config.drop_glance_prob + self.config.drop_detail_prob
                )
                g_scale = (~drop_g).to(dtype=g_for_fuse.dtype).unsqueeze(-1)
                d_scale = (~drop_d).to(dtype=d_for_fuse.dtype).unsqueeze(-1)
                g_fused = g_for_fuse * g_scale
                d_fused = d_for_fuse * d_scale
            else:
                g_fused = g_for_fuse
                d_fused = d_for_fuse

            fused_vec = self.fusion(torch.cat([g_fused, d_fused], dim=-1))
            logits = self.head(fused_vec)

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "glance_logits": glance_logits,
            "detail_logits": detail_logits,
            "alpha_logits": alpha_logits,
            "alpha_prob": alpha_prob,
            "ink_fraction": ink_fraction,
            "boxes_norm": boxes_norm,
            "crop_weights": crop_weights,
            "crop_centers": crop_centers,
            "crop_radii": crop_radii,
        }
        if return_crops:
            out["crops4"] = crops4
        for k_aux, v_aux in detail_aux.items():
            out[k_aux] = v_aux
        return out

    @torch.no_grad()
    def predict_detail_tta_probs(self, crops4: torch.Tensor) -> torch.Tensor:
        """Exact 4-way equivariant TTA over Detail crops ``[B, K, 4, Ch, Cw]``.

        If we rotate each crop clockwise by ``k * 90°``, the true clockwise correction
        shifts from ``c`` to ``(c - k) % 4`` (equivalently ``probs_k[..., (c - k) % 4]``
        contributes to ``probs_eq[..., c]``, which is ``torch.roll(probs_k, shifts=+k, dims=-1)``!).
        """
        B = crops4.shape[0]
        temp = self.temperature.clamp_min(0.05).to(dtype=torch.float32)
        acc = torch.zeros((B, 4), device=crops4.device, dtype=torch.float32)
        for k in range(4):
            rot_crops = apply_cw_rotation_tensor(crops4, k)
            _, d_logits, _ = self.encode_detail_crops(rot_crops)
            probs_k = torch.softmax(d_logits.float() / temp, dim=-1)
            # p_eq[c] += p_k[(c - k) % 4]  <=>  torch.roll(probs_k, shifts=+k, dims=-1)
            acc = acc + torch.roll(probs_k, shifts=k, dims=-1)
        return acc / 4.0

    @torch.no_grad()
    def predict_full_tta_probs(
        self,
        glance_rgb01: torch.Tensor,
        detail_rgb01: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact 4-way equivariant TTA over the entire dual-stream model."""
        if detail_rgb01 is None:
            detail_rgb01 = glance_rgb01
        B = glance_rgb01.shape[0]
        temp = self.temperature.clamp_min(0.05).to(dtype=torch.float32)
        acc_fused = torch.zeros((B, 4), device=glance_rgb01.device, dtype=torch.float32)
        acc_glance = torch.zeros((B, 4), device=glance_rgb01.device, dtype=torch.float32)
        acc_detail = torch.zeros((B, 4), device=glance_rgb01.device, dtype=torch.float32)
        ink_frac_0: torch.Tensor | None = None
        for k in range(4):
            g_k = apply_cw_rotation_tensor(glance_rgb01, k)
            d_k = apply_cw_rotation_tensor(detail_rgb01, k)
            out_k = self.forward(g_k, d_k, apply_modality_dropout=False)
            if k == 0:
                ink_frac_0 = out_k["ink_fraction"]
            acc_fused += torch.roll(torch.softmax(out_k["logits"].float() / temp, dim=-1), shifts=k, dims=-1)
            acc_glance += torch.roll(torch.softmax(out_k["glance_logits"].float() / temp, dim=-1), shifts=k, dims=-1)
            acc_detail += torch.roll(torch.softmax(out_k["detail_logits"].float() / temp, dim=-1), shifts=k, dims=-1)
        assert ink_frac_0 is not None
        return {
            "probs": acc_fused / 4.0,
            "glance_probs": acc_glance / 4.0,
            "detail_probs": acc_detail / 4.0,
            "ink_fraction": ink_frac_0,
        }

    @torch.no_grad()
    def predict_pil(
        self,
        im: Image.Image,
        *,
        detail_max_side: int = 1536,
        tta_mode: str = "auto",
        eval_dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Run single-image orientation prediction on a PIL RGB image.

        ``tta_mode``:
          - ``"off"``: single pass
          - ``"auto"``: run fast 4-way Detail TTA when ``confidence < tta_conf_threshold``
          - ``"detail"``: always average with 4-way Detail TTA
          - ``"full"``: full 4-way equivariant TTA over Glance + Detail
        """
        device = next(self.parameters()).device
        if eval_dtype is None:
            eval_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        d_side = max(self.config.glance_size, min(int(detail_max_side), max(im.size)))
        d_side = max(self.config.glance_size, (d_side // 32) * 32)
        sq_detail, content_box = letterbox_square_pil(im, d_side)
        detail_t = pil_to_rgb01_tensor(sq_detail).unsqueeze(0).to(device=device)
        glance_t = _safe_downsample(detail_t, (self.config.glance_size, self.config.glance_size))

        temp = self.temperature.clamp_min(0.05).to(dtype=torch.float32)
        use_amp = eval_dtype in (torch.bfloat16, torch.float16) and device.type in ("cuda", "mps")
        with torch.autocast(device_type=device.type, dtype=eval_dtype, enabled=use_amp):
            if tta_mode == "full":
                res = self.predict_full_tta_probs(glance_t, detail_t)
                probs = res["probs"][0]
                g_probs = res["glance_probs"][0]
                d_probs = res["detail_probs"][0]
                ink_frac = float(res["ink_fraction"][0].item())
                tta_used = "full"
            else:
                out = self.forward(glance_t, detail_t, apply_modality_dropout=False, return_crops=(tta_mode != "off"))
                probs = torch.softmax(out["logits"].float() / temp, dim=-1)[0]
                g_probs = torch.softmax(out["glance_logits"].float() / temp, dim=-1)[0]
                d_probs = torch.softmax(out["detail_logits"].float() / temp, dim=-1)[0]
                ink_frac = float(out["ink_fraction"][0].item())
                tta_used = "off"
                if tta_mode == "detail" or (
                    tta_mode == "auto" and float(probs.max().item()) < self.config.tta_conf_threshold
                ):
                    d_tta = self.predict_detail_tta_probs(out["crops4"])[0]
                    if self.config.detail_only_orient:
                        # In v3 detail-only mode, 4-way Detail TTA IS the exact uniform 4-way equivariant prediction
                        probs = d_tta
                        g_probs = d_tta
                    else:
                        # Legacy v1/v2: blend fused prob with equivariant Detail TTA (50/50)
                        probs = 0.5 * probs + 0.5 * d_tta
                    d_probs = d_tta
                    tta_used = "detail"

        is_blank = ink_frac < self.config.blank_ink_threshold
        if is_blank:
            pred_cls = 0
            conf = float(probs[0].item())
        else:
            pred_cls = int(probs.argmax().item())
            conf = float(probs[pred_cls].item())

        rot_cw = CW_DEGREES[pred_cls]
        return {
            "rot_cw_deg": rot_cw,
            "pil_ccw_deg": cw_to_pil_ccw(rot_cw),
            "class_idx": pred_cls,
            "confidence": round(conf, 4),
            "is_blank": is_blank,
            "ink_fraction": round(ink_frac, 5),
            "tta_used": tta_used,
            "content_box_norm": [round(v, 4) for v in content_box],
            "probs": {str(d): round(float(probs[i].item()), 4) for i, d in enumerate(CW_DEGREES)},
            "glance_probs": {str(d): round(float(g_probs[i].item()), 4) for i, d in enumerate(CW_DEGREES)},
            "detail_probs": {str(d): round(float(d_probs[i].item()), 4) for i, d in enumerate(CW_DEGREES)},
        }

    def save_pretrained(self, out_dir: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        cfg_dict = self.config.to_dict()
        (out_p / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        meta = {"orient_heb_config": json.dumps(cfg_dict)}
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_safetensors(tensors, str(out_p / "model.safetensors"), metadata=meta)
        return out_p

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "OrientHebModel":
        p = Path(path)
        weights_p = (p / "model.safetensors") if p.is_dir() else p
        cfg_p = (p / "config.json") if p.is_dir() else (p.parent / "config.json")
        state: dict[str, torch.Tensor] = {}
        cfg_dict: dict[str, Any] = {}
        with safe_open(str(weights_p), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            if "orient_heb_config" in raw_meta:
                cfg_dict.update(json.loads(raw_meta["orient_heb_config"]))
            for k in f.keys():
                state[k] = f.get_tensor(k)
        if cfg_p.is_file():
            cfg_dict.update(json.loads(cfg_p.read_text(encoding="utf-8")))
        model = cls(OrientHebConfig.from_dict(cfg_dict), pretrained_backbone=False)
        model.load_state_dict(state, strict=True)
        return model.to(torch.device(device))


def extract_crop_char_targets(
    char_map_gt: torch.Tensor,
    crop_centers: torch.Tensor,
    crop_radii: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-crop binary character presence ``[B, K, C]`` from ``char_map_gt [B, C, G, G]``.

    Uses exact spatial intersection of each crop box ``[cx - r, cx + r] x [cy - r, cy + r]``
    against the normalized ``G x G`` grid so only characters physically inside each crop are 1.
    """
    B, C, Gh, Gw = char_map_gt.shape
    device = char_map_gt.device
    cm = char_map_gt.float()
    gx = torch.linspace(0.5 / Gw, 1.0 - 0.5 / Gw, Gw, device=device)  # [Gw]
    gy = torch.linspace(0.5 / Gh, 1.0 - 0.5 / Gh, Gh, device=device)  # [Gh]

    cx = crop_centers[..., 0].to(device=device, dtype=torch.float32)  # [B, K]
    cy = crop_centers[..., 1].to(device=device, dtype=torch.float32)  # [B, K]
    r = crop_radii.to(device=device, dtype=torch.float32)             # [B, K]

    in_x = (gx[None, None, :] >= (cx - r)[..., None]) & (gx[None, None, :] <= (cx + r)[..., None])  # [B, K, Gw]
    in_y = (gy[None, None, :] >= (cy - r)[..., None]) & (gy[None, None, :] <= (cy + r)[..., None])  # [B, K, Gh]
    # [B, K, Gh, Gw]
    in_box = (in_y.unsqueeze(-1) & in_x.unsqueeze(-2)).float()
    # [B, K, C]: >0.5 means at least one grid cell inside crop k holds char c
    hits = torch.einsum("bkhw,bchw->bkc", in_box, cm)
    return (hits > 0.5).float()


def compute_orient_heb_loss(
    out: dict[str, torch.Tensor],
    labels: torch.Tensor,
    alpha_gt: torch.Tensor,
    distractor_gt: torch.Tensor | None = None,
    *,
    char_map_gt: torch.Tensor | None = None,
    is_blank: torch.Tensor | None = None,
    lambda_glance: float = 0.5,
    lambda_detail: float = 0.5,
    lambda_scale: float = 0.60,
    lambda_char: float = 0.40,
    lambda_mask: float = 1.0,
    lambda_dist: float = 0.20,
    label_smoothing: float = 0.02,
    char_threshold: float = DEFAULT_CHAR_THRESHOLD,
) -> dict[str, torch.Tensor]:
    """Compute decoupled multi-task loss for Orient Heb.

    - Orientation CE losses are computed only on non-blank samples (``is_blank == False``).
    - Per-scale auxiliary CE (``MAC+FB``, ``MED``, ``FINE``) prevents MIL scale-collapse.
    - Anti-shortcut per-crop 37-char Hebrew+digit presence BCE fires ONLY for exact characters
      physically inside each upright crop, and suppresses all chars on rotated crops.
    - Foreground α_ink supervision uses crisp InkSep/ORLI BCE + Dice + Charbonnier L1.
    """
    device = out["logits"].device
    detail_only = out["logits"] is out["detail_logits"]
    valid = (~is_blank.bool()) if is_blank is not None else torch.ones_like(labels, dtype=torch.bool)
    zero = out["logits"].float().sum() * 0.0
    if valid.any():
        ce_fused = F.cross_entropy(out["logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
        if detail_only:
            ce_glance = ce_fused.detach()
            ce_detail = ce_fused.detach()
        else:
            ce_glance = F.cross_entropy(out["glance_logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
            ce_detail = F.cross_entropy(out["detail_logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
    else:
        ce_fused = ce_glance = ce_detail = zero

    # Per-scale auxiliary orientation CE (MAC+FB, MED, FINE) so no scale is starved in MIL
    scale_loss = zero
    if valid.any() and lambda_scale > 0.0 and "mac_logits" in out and "med_logits" in out and "fine_logits" in out:
        ce_mac = F.cross_entropy(out["mac_logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
        ce_med = F.cross_entropy(out["med_logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
        ce_fin = F.cross_entropy(out["fine_logits"][valid].float(), labels[valid], label_smoothing=label_smoothing)
        scale_loss = (ce_mac + ce_med + ce_fin) / 3.0

    # Training-only anti-shortcut per-crop Hebrew+digit character presence BCE
    char_loss = zero
    char_f1 = torch.zeros((), device=device, dtype=torch.float32)
    char_rot_fp = torch.zeros((), device=device, dtype=torch.float32)
    if "char_logits" in out and char_map_gt is not None and lambda_char > 0.0:
        c_logits = out["char_logits"].float()  # [B, K, 37]
        crop_gt = extract_crop_char_targets(
            char_map_gt.to(device=device), out["crop_centers"], out["crop_radii"]
        )  # [B, K, 37]
        upright_mask = valid & (labels == 0)
        rot_mask = valid & (labels != 0)
        terms: list[torch.Tensor] = []
        if upright_mask.any():
            u_log = c_logits[upright_mask]   # [Bu, K, 37]
            u_tgt = crop_gt[upright_mask]    # [Bu, K, 37]
            # Anti-shortcut filter: skip saturated whole-page MAC/FB crops (>22/37 chars present)
            # where "lighting all Hebrew letters up" would be an easy shortcut; always keep selective
            # FINE/MED crops and sparse sticky-note MAC crops (<=22 chars), with strictly proper
            # unweighted BCE (pos_weight=1.0) so probabilities stay calibrated and FP stays low!
            n_pos_crop = u_tgt.sum(dim=-1)  # [Bu, K]
            sel = n_pos_crop <= 22.0
            if not sel.any():
                sel = torch.ones_like(n_pos_crop, dtype=torch.bool)
            bce_up = F.binary_cross_entropy_with_logits(u_log[sel], u_tgt[sel])
            terms.append(bce_up)
            with torch.no_grad():
                u_pred = (torch.sigmoid(u_log[sel]) >= float(char_threshold)).float()
                u_t_sel = u_tgt[sel]
                tp = (u_pred * u_t_sel).sum()
                fp = (u_pred * (1.0 - u_t_sel)).sum()
                fn = ((1.0 - u_pred) * u_t_sel).sum()
                char_f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1.0)
        if rot_mask.any():
            r_log = c_logits[rot_mask]
            bce_rot = F.binary_cross_entropy_with_logits(r_log, torch.zeros_like(r_log))
            terms.append(0.50 * bce_rot)
            with torch.no_grad():
                char_rot_fp = (torch.sigmoid(r_log) >= float(char_threshold)).float().mean()
        if terms:
            char_loss = sum(terms) / float(len(terms))

    # InkSep/ORLI-proven crisp foreground α_ink mask loss:
    # 1) Binary-floor foreground-weighted BCE (protects faint/thin 1-2px strokes)
    # 2) Stroke-weighted Charbonnier L1 (preserves crisp antialiased stroke necks)
    # 3) Pure-negative-safe Soft Dice
    # 4) 3x3 binary-halo protected distractor suppression + light 1% halo-protected OHEM
    a_logits = out["alpha_logits"].float()
    a_gt = alpha_gt.float().to(device=device).clamp(0.0, 1.0)
    if tuple(a_gt.shape[-2:]) != tuple(a_logits.shape[-2:]):
        a_gt = _safe_downsample(a_gt, (a_logits.shape[-2], a_logits.shape[-1]))
    a_gt_bin = (a_gt >= 0.15).float()

    bce_map = F.binary_cross_entropy_with_logits(a_logits, a_gt, reduction="none")
    fg_ind = torch.maximum(a_gt, a_gt_bin * 0.75)
    w_map = 1.0 + 4.0 * fg_ind
    bce_loss = (bce_map * w_map).sum() / w_map.sum().clamp_min(1.0)

    prob = torch.sigmoid(a_logits)
    charb_map = torch.sqrt((prob - a_gt).pow(2) + 1e-4) - 1e-2
    l1_loss = (w_map * charb_map).sum() / w_map.sum().clamp_min(1.0)

    has_ink = a_gt_bin.sum(dim=(1, 2, 3)) > 4.0
    if torch.any(has_ink):
        p_pos = prob[has_ink]
        t_pos = a_gt_bin[has_ink]
        inter = (p_pos * t_pos).sum(dim=(1, 2, 3))
        denom = p_pos.sum(dim=(1, 2, 3)) + t_pos.sum(dim=(1, 2, 3)) + 1.0
        dice_loss = (1.0 - (2.0 * inter + 1.0) / denom).mean()
    else:
        dice_loss = prob.mean() * 2.0

    mask_loss = bce_loss + 0.65 * dice_loss + 0.50 * l1_loss

    # 3x3 binary positive-ink safety halo protects crossing strokes from adjacent ruling/bleed
    a_halo = F.max_pool2d((a_gt >= 0.10).float(), kernel_size=3, stride=1, padding=1)
    if distractor_gt is not None and lambda_dist > 0.0:
        d_gt = distractor_gt.float().to(device=device).clamp(0.0, 1.0)
        if tuple(d_gt.shape[-2:]) != tuple(a_logits.shape[-2:]):
            d_gt = _safe_downsample(d_gt, (a_logits.shape[-2], a_logits.shape[-1]))
        neg_dist_mask = (d_gt * (1.0 - a_halo)).clamp(0.0, 1.0)
        dist_sum = neg_dist_mask.sum()
        if dist_sum > 1.0:
            bce_zero = F.binary_cross_entropy_with_logits(a_logits, torch.zeros_like(a_logits), reduction="none")
            dist_neg = ((bce_zero + prob.pow(2)) * neg_dist_mask).sum() / dist_sum
        else:
            dist_neg = torch.zeros((), device=device, dtype=torch.float32)
        bg_mask = a_halo < 0.02
        bg_bce = bce_map[bg_mask]
        if bg_bce.numel() > 0:
            k_hard = max(1, int(round(bg_bce.numel() * 0.01)))
            ohem_loss = torch.topk(bg_bce, k=k_hard, largest=True).values.mean()
        else:
            ohem_loss = torch.zeros((), device=device, dtype=torch.float32)
        dist_loss = dist_neg + 0.30 * ohem_loss
    else:
        dist_loss = torch.zeros((), device=device, dtype=torch.float32)

    if detail_only:
        total = (
            ce_fused
            + float(lambda_scale) * scale_loss
            + float(lambda_char) * char_loss
            + float(lambda_mask) * mask_loss
            + float(lambda_dist) * dist_loss
        )
    else:
        total = (
            ce_fused
            + float(lambda_glance) * ce_glance
            + float(lambda_detail) * ce_detail
            + float(lambda_scale) * scale_loss
            + float(lambda_char) * char_loss
            + float(lambda_mask) * mask_loss
            + float(lambda_dist) * dist_loss
        )

    with torch.no_grad():
        pred_bin = (prob >= 0.5).float()
        iou_inter = (pred_bin * a_gt_bin).sum()
        iou_union = ((pred_bin + a_gt_bin) > 0.5).float().sum().clamp_min(1.0)
        alpha_iou = iou_inter / iou_union

    return {
        "loss": total,
        "ce_fused": ce_fused.detach(),
        "ce_glance": ce_glance.detach(),
        "ce_detail": ce_detail.detach(),
        "scale_loss": scale_loss.detach(),
        "char_loss": char_loss.detach(),
        "char_f1": char_f1.detach(),
        "char_rot_fp": char_rot_fp.detach(),
        "mask_loss": mask_loss.detach(),
        "dist_loss": dist_loss.detach(),
        "alpha_iou": alpha_iou.detach(),
    }
