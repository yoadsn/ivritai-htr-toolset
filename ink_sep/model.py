"""InkSep-UNet: Script-agnostic perceptual ink-separation network.

Implements the architecture specified in ink_sep/ARCHITECTURE_AND_HARNESS.md:
- Built-in 6-channel input preprocessor: RGB + local log-transmittance contrast.
- Hybrid ConvNeXt + 1/16 2D-RoPE Self-Attention encoder-bottleneck.
- Bilinear + depthwise-separable decoder with Oktay-style Spatial Attention Gates
  on every skip connection (AG-0..AG-3).
- Dual 1/1 output heads: continuous ink absorptance (alpha_ink) and Gaussian
  centerline ridge (S_skel).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Norm2d(nn.GroupNorm):
    """Fused channel-group normalization for NCHW tensors (batch-size independent, fast on MPS)."""

    def __init__(self, num_channels: int, groups: int = 8, eps: float = 1e-6):
        g = min(groups, num_channels)
        while num_channels % g != 0 and g > 1:
            g -= 1
        super().__init__(g, num_channels, eps=eps)


class LocalLogContrast(nn.Module):
    """Computes RGB + local log-transmittance contrast (+ optional luminance reflectance).

    Default v7 mode (``use_lum_refl=True``, 9 channels):
      - ch 0..2: RGB ``x`` in [0, 1] (preserves dark-surround / scanner-border exposure cues)
      - ch 3..5: ``Delta_I = log(G_12(x) + eps) - log(x + eps)`` (micro-stroke Beer-Lambert contrast)
      - ch 6..8: ``R_lum = x / (G_48(L(x)) + 0.04)`` clamped to [0, 1.5] (cancels multiplicative
        cast shadows & illumination gradients while preserving true ink & cover chromaticity)

    Legacy v1-v6 mode (``use_lum_refl=False``, 6 channels):
      - ch 0..2: RGB ``x``, ch 3..5: ``Delta_I``.
    """

    def __init__(
        self,
        sigma: float = 12.0,
        eps: float = 1e-3,
        use_lum_refl: bool = True,
        sigma_refl: float = 48.0,
        refl_eps: float = 0.04,
    ):
        super().__init__()
        self.sigma = float(sigma)
        self.eps = float(eps)
        self.use_lum_refl = bool(use_lum_refl)
        self.sigma_refl = float(sigma_refl)
        self.refl_eps = float(refl_eps)
        self.out_channels = 9 if self.use_lum_refl else 6

        radius = max(1, int(round(2.5 * self.sigma)))
        self.radius = radius
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel_1d = torch.exp(-0.5 * (coords / self.sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        # Depthwise kernels for 3 RGB channels: horizontal (1, K) and vertical (K, 1)
        self.register_buffer("k_h", kernel_1d.view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_v", kernel_1d.view(1, 1, -1, 1).repeat(3, 1, 1, 1), persistent=False)

        if self.use_lum_refl:
            r_refl = max(1, int(round(2.5 * self.sigma_refl)))
            self.radius_refl = r_refl
            c_r = torch.arange(-r_refl, r_refl + 1, dtype=torch.float32)
            k_r = torch.exp(-0.5 * (c_r / self.sigma_refl) ** 2)
            k_r = k_r / k_r.sum()
            self.register_buffer("k_h_refl", k_r.view(1, 1, 1, -1), persistent=False)
            self.register_buffer("k_v_refl", k_r.view(1, 1, -1, 1), persistent=False)
        else:
            self.radius_refl = 0

    @staticmethod
    def _sep_blur(x: torch.Tensor, k_h: torch.Tensor, k_v: torch.Tensor, radius: int, groups: int) -> torch.Tensor:
        _, _, h, w = x.shape
        mode_w = "reflect" if radius < w else "replicate"
        mode_h = "reflect" if radius < h else "replicate"
        b = F.pad(x, (radius, radius, 0, 0), mode=mode_w)
        b = F.conv2d(b, k_h, groups=groups)
        b = F.pad(b, (0, 0, radius, radius), mode=mode_h)
        b = F.conv2d(b, k_v, groups=groups)
        return b

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # Compute Gaussian blur in fp32 for log/division stability even under bf16 autocast
        x = rgb.float().clamp(0.0, 1.0)
        k_h = self.k_h.to(dtype=x.dtype, device=x.device)
        k_v = self.k_v.to(dtype=x.dtype, device=x.device)
        blurred = self._sep_blur(x, k_h, k_v, self.radius, groups=3)
        delta = torch.log(blurred + self.eps) - torch.log(x + self.eps)
        # Scale log-contrast gently so typical ink/paper contrast sits in [-1, 2]
        delta = delta.clamp(-2.5, 4.0)
        if not self.use_lum_refl:
            return torch.cat([x, delta], dim=1).to(dtype=rgb.dtype)
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        kr_h = self.k_h_refl.to(dtype=x.dtype, device=x.device)
        kr_v = self.k_v_refl.to(dtype=x.dtype, device=x.device)
        lum_bg = self._sep_blur(lum, kr_h, kr_v, self.radius_refl, groups=1)
        r_lum = (x / (lum_bg + self.refl_eps)).clamp(0.0, 1.5)
        return torch.cat([x, delta, r_lum], dim=1).to(dtype=rgb.dtype)


class ResConvBlock(nn.Module):
    """Full-resolution residual 3x3 conv block with GroupNorm (no BatchNorm)."""

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(x + h)


class ConvNeXtBlock(nn.Module):
    """ConvNeXt block: 7x7 depthwise conv (with optional dilation) + LN2d + 4x MLP."""

    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, mlp_ratio: float = 3.0, layer_scale_init: float = 1e-4):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=dim,
        )
        self.norm = Norm2d(dim)
        hidden = int(round(dim * mlp_ratio))
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return x + self.gamma * h


def _build_2d_rope_cos_sin(h: int, w: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0):
    """Build resolution-agnostic 2D Rotary Position Embedding cos/sin tables.

    Splits head_dim into two equal halves: first half encodes Y, second half X.
    Each half rotates adjacent pairs (2k, 2k+1).
    """
    half = head_dim // 2
    assert half % 2 == 0, "head_dim must be divisible by 4 for 2D RoPE"
    quarter = half // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, quarter, device=device, dtype=torch.float32) / quarter))

    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
    # (H*W, quarter)
    ang_y = grid_y.reshape(-1, 1) * inv_freq.view(1, -1)
    ang_x = grid_x.reshape(-1, 1) * inv_freq.view(1, -1)
    # Repeat each angle for pair (2k, 2k+1) -> (H*W, half) each -> concat -> (H*W, head_dim)
    ang_y = torch.repeat_interleave(ang_y, 2, dim=-1)
    ang_x = torch.repeat_interleave(ang_x, 2, dim=-1)
    angles = torch.cat([ang_y, ang_x], dim=-1)  # (N, head_dim)
    cos = torch.cos(angles).to(dtype=dtype).view(1, 1, h * w, head_dim)
    sin = torch.sin(angles).to(dtype=dtype).view(1, 1, h * w, head_dim)
    return cos, sin


def _apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # t: (B, heads, N, head_dim)
    t_even = t[..., 0::2]
    t_odd = t[..., 1::2]
    t_rot = torch.stack([-t_odd, t_even], dim=-1).flatten(-2)
    return t * cos + t_rot * sin


class RoPETransformerBlock2D(nn.Module):
    """Pre-norm 2D self-attention block with 2D-RoPE and Flash/SDPA."""

    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 3.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)

        qkv = self.qkv(self.norm1(tokens)).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, heads, head_dim)
        q = q.transpose(1, 2)  # (B, heads, N, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = _build_2d_rope_cos_sin(h, w, self.head_dim, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn = F.scaled_dot_product_attention(q, k, v)  # (B, heads, N, head_dim)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        tokens = tokens + self.proj(attn)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class SpatialAttentionGate(nn.Module):
    """Oktay-style additive spatial attention gate for skip connections.

    Uses deep decoder context g to gate high-resolution encoder skip x:
        psi = sigmoid(Conv1x1(ReLU(W_g(g) + W_x(x))))
        out = x * psi
    """

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=False),
            Norm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=False),
            Norm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.psi(self.w_g(g) + self.w_x(x))
        return x * gate, gate


class BilinearDSUpsample(nn.Module):
    """Checkerboard-free 2x bilinear upsample + 3x3 depthwise-separable conv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = Norm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self.act(self.norm(self.pw(self.dw(x))))


class InkSepUNet(nn.Module):
    """Hybrid ConvNeXt + 2D-RoPE Attention-Gated U-Net for perceptual ink separation.

    Inputs:
        rgb: float tensor (B, 3, H, W) in [0, 1].
    Outputs:
        dict with:
          - 'alpha_logits': (B, 1, H, W)
          - 'skel_logits':  (B, 1, H, W)
          - 'gates': optional dict {'ag0', 'ag1', 'ag2', 'ag3'} if return_gates=True
    """

    def __init__(
        self,
        channels: tuple[int, int, int, int, int] = (32, 64, 128, 256, 384),
        sigma_contrast: float = 12.0,
        use_lum_refl: bool = True,
        sigma_refl: float = 48.0,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.channels = channels
        self.sigma_contrast = sigma_contrast
        self.use_lum_refl = bool(use_lum_refl)
        self.sigma_refl = float(sigma_refl)
        self.padding_mode = str(padding_mode)

        # 0. Built-in 9-channel (v7) or 6-channel (legacy v1-v6) illumination-invariant preprocessor
        self.input_prep = LocalLogContrast(
            sigma=sigma_contrast,
            use_lum_refl=self.use_lum_refl,
            sigma_refl=self.sigma_refl,
        )
        self.in_channels = self.input_prep.out_channels

        # Encoder
        self.enc0_stem = nn.Sequential(
            nn.Conv2d(self.in_channels, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
        )
        self.enc0 = nn.Sequential(
            ResConvBlock(c0, groups=8),
            ResConvBlock(c0, groups=8),
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=2, stride=2),
            Norm2d(c1),
        )
        self.enc1 = nn.Sequential(
            ConvNeXtBlock(c1, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c1, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=2, stride=2),
            Norm2d(c2),
        )
        self.enc2 = nn.Sequential(
            ConvNeXtBlock(c2, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c2, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c2, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        self.down3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=2, stride=2),
            Norm2d(c3),
        )
        self.enc3 = nn.Sequential(
            ConvNeXtBlock(c3, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c3, kernel_size=7, dilation=2, mlp_ratio=3.0),
            ConvNeXtBlock(c3, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        # Bottleneck (1/16)
        self.down4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=2, stride=2),
            Norm2d(c4),
        )
        self.bottleneck_conv = nn.Sequential(
            ConvNeXtBlock(c4, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c4, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )
        self.bottleneck_attn = nn.Sequential(
            RoPETransformerBlock2D(c4, num_heads=6, mlp_ratio=3.0),
            RoPETransformerBlock2D(c4, num_heads=6, mlp_ratio=3.0),
        )

        # Decoder + Oktay Spatial Attention Gates
        self.up3 = BilinearDSUpsample(c4, c3)
        self.ag3 = SpatialAttentionGate(c3, c3, max(16, c3 // 2))
        self.dec3 = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, kernel_size=1, bias=False),
            Norm2d(c3),
            nn.GELU(),
            ConvNeXtBlock(c3, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c3, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        self.up2 = BilinearDSUpsample(c3, c2)
        self.ag2 = SpatialAttentionGate(c2, c2, max(16, c2 // 2))
        self.dec2 = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, kernel_size=1, bias=False),
            Norm2d(c2),
            nn.GELU(),
            ConvNeXtBlock(c2, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c2, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        self.up1 = BilinearDSUpsample(c2, c1)
        self.ag1 = SpatialAttentionGate(c1, c1, max(16, c1 // 2))
        self.dec1 = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False),
            Norm2d(c1),
            nn.GELU(),
            ConvNeXtBlock(c1, kernel_size=7, dilation=1, mlp_ratio=3.0),
            ConvNeXtBlock(c1, kernel_size=7, dilation=1, mlp_ratio=3.0),
        )

        self.up0 = BilinearDSUpsample(c1, c0)
        self.ag0 = SpatialAttentionGate(c0, c0, max(16, c0 // 2))
        self.dec0 = nn.Sequential(
            nn.Conv2d(c0 * 2, c0, kernel_size=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
            ResConvBlock(c0, groups=8),
            ResConvBlock(c0, groups=8),
        )

        # Dual 1/1 Output Heads
        self.head_alpha = nn.Sequential(
            nn.Conv2d(c0, c0 // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, c0 // 2),
            nn.GELU(),
            nn.Conv2d(c0 // 2, 1, kernel_size=1),
        )
        self.head_skel = nn.Sequential(
            nn.Conv2d(c0, c0 // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, c0 // 2),
            nn.GELU(),
            nn.Conv2d(c0 // 2, 1, kernel_size=1),
        )

        # Initialize output biases slightly negative to reflect ~6% ink sparsity
        nn.init.constant_(self.head_alpha[-1].bias, -2.2)
        nn.init.constant_(self.head_skel[-1].bias, -2.8)

        # Optional reflection padding on all spatial convolutions (eliminates tile-border cliffs in v9+)
        if self.padding_mode != "zeros":
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    pad = m.padding if isinstance(m.padding, tuple) else (m.padding, m.padding)
                    if pad[0] > 0 or pad[1] > 0:
                        m.padding_mode = self.padding_mode
            self.register_buffer("_reflect_pad_marker", torch.tensor(1, dtype=torch.uint8))

    def forward(self, rgb: torch.Tensor, return_gates: bool = False) -> dict[str, Any]:
        x_in = self.input_prep(rgb)  # (B, 6, H, W)

        s0 = self.enc0(self.enc0_stem(x_in))  # (B, 32, H, W)
        s1 = self.enc1(self.down1(s0))        # (B, 64, H/2, W/2)
        s2 = self.enc2(self.down2(s1))        # (B, 128, H/4, W/4)
        s3 = self.enc3(self.down3(s2))        # (B, 256, H/8, W/8)

        b = self.bottleneck_conv(self.down4(s3))  # (B, 384, H/16, W/16)
        b = self.bottleneck_attn(b)

        u3 = self.up3(b, s3.shape[-2:])
        g3, psi3 = self.ag3(u3, s3)
        d3 = self.dec3(torch.cat([u3, g3], dim=1))

        u2 = self.up2(d3, s2.shape[-2:])
        g2, psi2 = self.ag2(u2, s2)
        d2 = self.dec2(torch.cat([u2, g2], dim=1))

        u1 = self.up1(d2, s1.shape[-2:])
        g1, psi1 = self.ag1(u1, s1)
        d1 = self.dec1(torch.cat([u1, g1], dim=1))

        u0 = self.up0(d1, s0.shape[-2:])
        g0, psi0 = self.ag0(u0, s0)
        d0 = self.dec0(torch.cat([u0, g0], dim=1))

        out: dict[str, Any] = {
            "alpha_logits": self.head_alpha(d0),
            "skel_logits": self.head_skel(d0),
        }
        if return_gates:
            out["gates"] = {"ag0": psi0, "ag1": psi1, "ag2": psi2, "ag3": psi3}
        return out

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, torch.Tensor], **kwargs: Any) -> "InkSepUNet":
        """Instantiate InkSepUNet matching the checkpoint's input channel count and padding mode."""
        stem_w = state_dict.get("enc0_stem.0.weight")
        if stem_w is not None and "use_lum_refl" not in kwargs:
            kwargs["use_lum_refl"] = int(stem_w.shape[1]) == 9
        if "_reflect_pad_marker" in state_dict and "padding_mode" not in kwargs:
            kwargs["padding_mode"] = "reflect"
        model = cls(**kwargs)
        model.load_state_dict(state_dict)
        return model


def warm_start_model_state(model: InkSepUNet, src_state: dict[str, torch.Tensor]) -> str:
    """Load initial weights into ``model``, cleanly adapting 6-ch->9-ch stems and reflect-pad markers."""
    adapted = dict(src_state)
    # Harmonize _reflect_pad_marker buffer when warm-starting zeros-padded v1-v7 into reflect-padded v9+
    has_dst_marker = hasattr(model, "_reflect_pad_marker")
    if has_dst_marker and "_reflect_pad_marker" not in adapted:
        adapted["_reflect_pad_marker"] = model._reflect_pad_marker.detach().clone().cpu()
    elif not has_dst_marker and "_reflect_pad_marker" in adapted:
        adapted.pop("_reflect_pad_marker", None)

    dst_w = model.enc0_stem[0].weight
    src_w = adapted.get("enc0_stem.0.weight")
    if src_w is not None and src_w.shape != dst_w.shape:
        if (
            src_w.ndim == 4
            and dst_w.ndim == 4
            and src_w.shape[0] == dst_w.shape[0]
            and src_w.shape[2:] == dst_w.shape[2:]
            and src_w.shape[1] < dst_w.shape[1]
        ):
            new_w = torch.zeros_like(dst_w, device=src_w.device, dtype=src_w.dtype)
            new_w[:, : src_w.shape[1], :, :] = src_w
            adapted["enc0_stem.0.weight"] = new_w
            model.load_state_dict(adapted, strict=True)
            extra_ch = int(dst_w.shape[1] - src_w.shape[1])
            return f"warm-started {src_w.shape[1]}-ch -> {dst_w.shape[1]}-ch stem (zero-init {extra_ch} new channels, pad={model.padding_mode})"
    model.load_state_dict(adapted, strict=True)
    return f"loaded exact {dst_w.shape[1]}-ch weights (pad={model.padding_mode})"


@torch.no_grad()
def _safe_reflect_pad(x: torch.Tensor, pad_w: int, pad_h: int) -> torch.Tensor:
    """Reflect-pad (B, C, H, W) on right/bottom safely even when pad >= H or pad >= W."""
    if pad_w <= 0 and pad_h <= 0:
        return x
    cur = x
    rem_w, rem_h = int(pad_w), int(pad_h)
    while rem_w > 0 or rem_h > 0:
        h, w = cur.shape[-2], cur.shape[-1]
        if (rem_w > 0 and w <= 1) or (rem_h > 0 and h <= 1):
            return F.pad(cur, (0, rem_w, 0, rem_h), mode="replicate")
        sw = min(rem_w, w - 1) if rem_w > 0 else 0
        sh = min(rem_h, h - 1) if rem_h > 0 else 0
        cur = F.pad(cur, (0, sw, 0, sh), mode="reflect")
        rem_w -= sw
        rem_h -= sh
    return cur


@torch.no_grad()
def predict_padded(
    model: InkSepUNet,
    rgb: torch.Tensor,
    return_gates: bool = False,
) -> dict[str, Any]:
    """Run InkSepUNet on arbitrary (B, 3, H, W) by reflection-padding to mult of 16."""
    _, _, h, w = rgb.shape
    target_h = max(64, ((h + 15) // 16) * 16)
    target_w = max(64, ((w + 15) // 16) * 16)
    pad_h = target_h - h
    pad_w = target_w - w
    x = _safe_reflect_pad(rgb, pad_w, pad_h) if (pad_h or pad_w) else rgb
    out = model(x, return_gates=return_gates)
    res: dict[str, Any] = {
        "alpha": torch.sigmoid(out["alpha_logits"][..., :h, :w]),
        "skel": torch.sigmoid(out["skel_logits"][..., :h, :w]),
        "alpha_logits": out["alpha_logits"][..., :h, :w],
        "skel_logits": out["skel_logits"][..., :h, :w],
    }
    if return_gates and "gates" in out:
        gates = {}
        for k, g in out["gates"].items():
            # Upsample gates to input spatial extent for easy overlay
            g_up = F.interpolate(g.float(), size=(h + pad_h, w + pad_w), mode="bilinear", align_corners=False)
            gates[k] = g_up[..., :h, :w]
        res["gates"] = gates
    return res


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


@torch.no_grad()
def predict_tiled(
    model: InkSepUNet,
    rgb: torch.Tensor,
    tile_size: int = 384,
    stride: int | None = None,
    batch_size: int = 8,
    return_gates: bool = False,
) -> dict[str, Any]:
    """Run InkSepUNet on full pages via overlapping Hann-blended tiles at the trained perception field.

    Keeping every forward pass within `tile_size × tile_size` (e.g. 384×384 → 24×24 RoPE bottleneck)
    prevents 2D-RoPE position extrapolation and global-softmax attention dilution on tall/wide pages.
    Falls back to single-pass `predict_padded` when `max(H, W) <= tile_size`.
    """
    b, _, h, w = rgb.shape
    assert b == 1, "predict_tiled expects batch size 1 (1, 3, H, W)"
    if h <= tile_size and w <= tile_size:
        return predict_padded(model, rgb, return_gates=return_gates)

    step = stride if stride is not None else max(16, tile_size // 2)
    device = rgb.device
    dtype = torch.float32

    # Reflection-pad only if one dimension is smaller than tile_size so every tile is tile_size × tile_size
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    x_pad = _safe_reflect_pad(rgb, pad_w, pad_h) if (pad_h or pad_w) else rgb
    hp, wp = x_pad.shape[-2], x_pad.shape[-1]

    ys = _tile_starts(hp, tile_size, step)
    xs = _tile_starts(wp, tile_size, step)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    # Smooth 2D raised-Hann blending window (strictly positive so borders stay well-weighted)
    w1d = torch.hann_window(tile_size + 2, periodic=False, device=device, dtype=dtype)[1:-1].pow(0.75) + 1e-3
    win2d = (w1d[:, None] * w1d[None, :]).view(1, 1, tile_size, tile_size)

    acc_alpha = torch.zeros((1, 1, hp, wp), device=device, dtype=dtype)
    acc_skel = torch.zeros((1, 1, hp, wp), device=device, dtype=dtype)
    acc_w = torch.zeros((1, 1, hp, wp), device=device, dtype=dtype)
    acc_gates: dict[str, torch.Tensor] = {}

    for i in range(0, len(coords), max(1, batch_size)):
        chunk = coords[i : i + max(1, batch_size)]
        tiles = torch.cat([x_pad[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] for y0, x0 in chunk], dim=0)
        out = model(tiles, return_gates=return_gates)
        alphas = torch.sigmoid(out["alpha_logits"]).to(dtype)
        skels = torch.sigmoid(out["skel_logits"]).to(dtype)

        if return_gates and "gates" in out:
            for k, g in out["gates"].items():
                if k not in acc_gates:
                    acc_gates[k] = torch.zeros((1, 1, hp, wp), device=device, dtype=dtype)
                g_up = F.interpolate(g.to(dtype), size=(tile_size, tile_size), mode="bilinear", align_corners=False)
                for j, (y0, x0) in enumerate(chunk):
                    acc_gates[k][:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += g_up[j : j + 1] * win2d

        for j, (y0, x0) in enumerate(chunk):
            acc_alpha[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += alphas[j : j + 1] * win2d
            acc_skel[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += skels[j : j + 1] * win2d
            acc_w[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += win2d

    res: dict[str, Any] = {
        "alpha": (acc_alpha / acc_w)[..., :h, :w],
        "skel": (acc_skel / acc_w)[..., :h, :w],
    }
    if return_gates and acc_gates:
        res["gates"] = {k: (g / acc_w)[..., :h, :w] for k, g in acc_gates.items()}
    return res


def _count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def describe_architecture(model: InkSepUNet | None = None, input_h: int = 384, input_w: int = 384) -> dict[str, Any]:
    """Return a structured, interactive graph spec of InkSep-UNet with live shapes & params."""
    if model is None:
        model = InkSepUNet()
    c0, c1, c2, c3, c4 = model.channels
    h, w = int(input_h), int(input_w)
    h2, w2 = h // 2, w // 2
    h4, w4 = h // 4, w // 4
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16

    total_params = sum(p.numel() for p in model.parameters())

    def fmt(ch: int, hh: int, ww: int) -> str:
        return f"[B, {ch}, {hh}, {ww}]"

    nodes = [
        {
            "id": "input_rgb",
            "name": "RGB Input",
            "short": "Input RGB",
            "kind": "Input",
            "stage": "input",
            "scale": "1/1",
            "in_shape": fmt(3, h, w),
            "out_shape": fmt(3, h, w),
            "params": 0,
            "role": "Normalized RGB photograph or synthetic notebook patch in [0, 1].",
            "ops": ["RGB float32/bf16 tensor in [0, 1]"],
            "why": "Full color information lets the model separate ink chromaticity when helpful without relying on color alone (anti-shortcut training includes same-color rules).",
        },
        {
            "id": "input_prep",
            "name": "Local Log-Contrast + Lum Reflectance" if model.use_lum_refl else "Local Log-Contrast",
            "short": f"{model.in_channels}-ch Prep",
            "kind": "Preprocessor",
            "stage": "input",
            "scale": "1/1",
            "in_shape": fmt(3, h, w),
            "out_shape": fmt(model.in_channels, h, w),
            "params": _count_params(model.input_prep),
            "role": (
                "Computes [RGB, ΔI(σ=12), R_lum = I/(G_48(L)+0.04)] (9 ch): preserves dark-surround cues, micro-stroke contrast, and shadow-flattened chromaticity."
                if model.use_lum_refl
                else "Computes local log-transmittance contrast ΔI = log(G_σ(I)+ε) − log(I+ε) with σ=12 px and concatenates with RGB."
            ),
            "ops": (
                [
                    "Separable 1D depthwise Gaussian blur (σ=12 px, reflect pad) → ΔI clamped to [-2.5, 4.0]",
                    "Separable luminance Gaussian blur (σ=48 px, reflect pad) → R_lum = I / (G_48(L) + 0.04) clamped to [0, 1.5]",
                    "Channel concat [RGB, ΔI, R_lum] → 9 channels",
                ]
                if model.use_lum_refl
                else [
                    "Separable 1D depthwise Gaussian blur (σ=12 px, reflect pad, non-learned buffer)",
                    "Beer-Lambert log ratio ΔI clamped to [-2.5, 4.0]",
                    "Channel concat [RGB, ΔI] → 6 channels",
                ]
            ),
            "why": "ΔI cancels shadows at stroke scale while R_lum flattens broad half-page cast shadows without desaturating colorful stationery covers or losing dark-surround RGB exposure.",
        },
        {
            "id": "enc0",
            "name": "Encoder Stage 0 (1/1)",
            "short": "Enc 0 · 1/1",
            "kind": "Encoder",
            "stage": "enc0",
            "scale": "1/1",
            "in_shape": fmt(model.in_channels, h, w),
            "out_shape": fmt(c0, h, w),
            "params": _count_params(model.enc0_stem, model.enc0),
            "role": "Full-resolution micro-texture extractor capturing sharp 1.5–3 px nib edges vs. diffused bleed-through.",
            "ops": [
                f"Stem: Conv 3×3 ({model.in_channels}→{c0}) + GroupNorm(8) + GELU",
                f"2 × ResConvBlock({c0}, 3×3, GroupNorm(8), GELU)",
            ],
            "why": "Uses GroupNorm instead of BatchNorm (stable for small batches & pure-negative patches) and avoids striding so exact sub-2px stroke phase is preserved for skip connection 0.",
        },
        {
            "id": "enc1",
            "name": "Encoder Stage 1 (1/2)",
            "short": "Enc 1 · 1/2",
            "kind": "Encoder",
            "stage": "enc1",
            "scale": "1/2",
            "in_shape": fmt(c0, h, w),
            "out_shape": fmt(c1, h2, w2),
            "params": _count_params(model.down1, model.enc1),
            "role": "Downsamples 2× and extracts local stroke width, corner ink pooling, and pen texture.",
            "ops": [
                f"Downsample: Conv 2×2 stride 2 ({c0}→{c1}) + Norm2d",
                f"2 × ConvNeXtBlock({c1}, 7×7 depthwise conv, Norm2d, 3× MLP, LayerScale)",
            ],
            "why": "Large 7×7 depthwise kernels rapidly grow the effective receptive field while staying lightweight on Apple Silicon MPS.",
        },
        {
            "id": "enc2",
            "name": "Encoder Stage 2 (1/4)",
            "short": "Enc 2 · 1/4",
            "kind": "Encoder",
            "stage": "enc2",
            "scale": "1/4",
            "in_shape": fmt(c1, h2, w2),
            "out_shape": fmt(c2, h4, w4),
            "params": _count_params(model.down2, model.enc2),
            "role": "Meso-scale glyph & cursive stroke geometry (25–60 px): loops, ascenders, stroke endings vs. straight rulings.",
            "ops": [
                f"Downsample: Conv 2×2 stride 2 ({c1}→{c2}) + Norm2d",
                f"3 × ConvNeXtBlock({c2}, 7×7 depthwise conv, Norm2d, 3× MLP)",
            ],
            "why": "Captures ballistic handwriting curvature and letter cadence that distinguish script from geometric grids or filled floral petals.",
        },
        {
            "id": "enc3",
            "name": "Encoder Stage 3 (1/8)",
            "short": "Enc 3 · 1/8",
            "kind": "Encoder",
            "stage": "enc3",
            "scale": "1/8",
            "in_shape": fmt(c2, h4, w4),
            "out_shape": fmt(c3, h8, w8),
            "params": _count_params(model.down3, model.enc3),
            "role": "Word-line & multi-ruling rhythm (60–150 px) using alternating dilated depthwise convolutions.",
            "ops": [
                f"Downsample: Conv 2×2 stride 2 ({c2}→{c3}) + Norm2d",
                f"3 × ConvNeXtBlock({c3}, 7×7 dwconv with alternating dilations 1, 2, 1)",
            ],
            "why": "Dilation=2 at 1/8 scale spans ~104 px in a single block, tracking curved ruled lines across word gaps and distinguishing margins from text blocks.",
        },
        {
            "id": "bottleneck",
            "name": "Bottleneck: ConvNeXt + 2D-RoPE Attention (1/16)",
            "short": "Bottleneck · 1/16",
            "kind": "Bottleneck",
            "stage": "bottleneck",
            "scale": "1/16",
            "in_shape": fmt(c3, h8, w8),
            "out_shape": fmt(c4, h16, w16),
            "params": _count_params(model.down4, model.bottleneck_conv, model.bottleneck_attn),
            "role": "Global patch/page perceptual reasoning (>350 px ERF): tracks curved spine rulings, page edges, floral borders, and overall writing layout.",
            "ops": [
                f"Downsample: Conv 2×2 stride 2 ({c3}→{c4}) + Norm2d",
                f"2 × ConvNeXtBlock({c4}, 7×7 dwconv)",
                f"2 × RoPETransformerBlock2D(dim={c4}, 6 heads, head_dim={c4//6}, 2D-RoPE, SDPA, 3× FFN)",
            ],
            "why": "2D Rotary Position Embeddings (splitting head_dim across Y and X) make global self-attention resolution-agnostic: train on 384×384 patches, run directly on 768×1024 full pages!",
        },
        {
            "id": "ag3",
            "name": "Spatial Attention Gate 3 (1/8)",
            "short": "AG-3",
            "kind": "Attention Gate",
            "stage": "ag3",
            "scale": "1/8",
            "in_shape": f"g:{fmt(c3, h8, w8)} + x:{fmt(c3, h8, w8)}",
            "out_shape": fmt(c3, h8, w8),
            "params": _count_params(model.ag3),
            "role": "Gates 1/8 encoder skip using global bottleneck context before fusing into Decoder 3.",
            "ops": [
                f"W_g(g) + W_x(x) → {max(16, c3//2)} ch (1×1 Conv + Norm2d)",
                "GELU → Conv 1×1 → Sigmoid spatial mask ψ ∈ [0,1]",
                "Output: x ⊙ ψ",
            ],
            "why": "Suppresses macro non-ink regions (floral covers, desk borders, finger occluders) before high-res reconstruction.",
        },
        {
            "id": "dec3",
            "name": "Decoder Stage 3 (1/8)",
            "short": "Dec 3 · 1/8",
            "kind": "Decoder",
            "stage": "dec3",
            "scale": "1/8",
            "in_shape": f"{fmt(c4, h16, w16)} + skip:{fmt(c3, h8, w8)}",
            "out_shape": fmt(c3, h8, w8),
            "params": _count_params(model.up3, model.dec3),
            "role": "Upsamples global context to 1/8 scale and merges with gated word-line features.",
            "ops": [
                f"Bilinear 2× upsample + 3×3 depthwise-separable conv ({c4}→{c3})",
                f"Concat [up, gated_skip] ({c3*2}→{c3}) + 2 × ConvNeXtBlock({c3})",
            ],
            "why": "Bilinear + depthwise-separable upsampling eliminates ConvTranspose2d checkerboard artifacts that corrupt thin line skeletons.",
        },
        {
            "id": "ag2",
            "name": "Spatial Attention Gate 2 (1/4)",
            "short": "AG-2",
            "kind": "Attention Gate",
            "stage": "ag2",
            "scale": "1/4",
            "in_shape": f"g:{fmt(c2, h4, w4)} + x:{fmt(c2, h4, w4)}",
            "out_shape": fmt(c2, h4, w4),
            "params": _count_params(model.ag2),
            "role": "Gates 1/4 meso-scale skip features to reject straight rulings and botanical motifs.",
            "ops": [
                f"W_g(g) + W_x(x) → {max(16, c2//2)} ch (1×1 Conv + Norm2d)",
                "GELU → Conv 1×1 → Sigmoid spatial mask ψ ∈ [0,1]",
                "Output: x ⊙ ψ",
            ],
            "why": "Prevents crisp ruled-line segments in empty margins from surviving into Decoder 2.",
        },
        {
            "id": "dec2",
            "name": "Decoder Stage 2 (1/4)",
            "short": "Dec 2 · 1/4",
            "kind": "Decoder",
            "stage": "dec2",
            "scale": "1/4",
            "in_shape": f"{fmt(c3, h8, w8)} + skip:{fmt(c2, h4, w4)}",
            "out_shape": fmt(c2, h4, w4),
            "params": _count_params(model.up2, model.dec2),
            "role": "Reconstructs clean letter topology and continuous strokes across ruled-line intersections.",
            "ops": [
                f"Bilinear 2× upsample + 3×3 depthwise-separable conv ({c3}→{c2})",
                f"Concat [up, gated_skip] ({c2*2}→{c2}) + 2 × ConvNeXtBlock({c2})",
            ],
            "why": "Combines line-level continuity with meso-scale character curvature so strokes do not break at crossings.",
        },
        {
            "id": "ag1",
            "name": "Spatial Attention Gate 1 (1/2)",
            "short": "AG-1",
            "kind": "Attention Gate",
            "stage": "ag1",
            "scale": "1/2",
            "in_shape": f"g:{fmt(c1, h2, w2)} + x:{fmt(c1, h2, w2)}",
            "out_shape": fmt(c1, h2, w2),
            "params": _count_params(model.ag1),
            "role": "Gates 1/2 fine-edge skip features using character-level context.",
            "ops": [
                f"W_g(g) + W_x(x) → {max(16, c1//2)} ch (1×1 Conv + Norm2d)",
                "GELU → Conv 1×1 → Sigmoid spatial mask ψ ∈ [0,1]",
                "Output: x ⊙ ψ",
            ],
            "why": "Filters out reverse-side bleed-through and paper fibers before final full-resolution synthesis.",
        },
        {
            "id": "dec1",
            "name": "Decoder Stage 1 (1/2)",
            "short": "Dec 1 · 1/2",
            "kind": "Decoder",
            "stage": "dec1",
            "scale": "1/2",
            "in_shape": f"{fmt(c2, h4, w4)} + skip:{fmt(c1, h2, w2)}",
            "out_shape": fmt(c1, h2, w2),
            "params": _count_params(model.up1, model.dec1),
            "role": "Refines stroke widths, tight cursive loops (ע, ם, פ, ש), and subtle nib tapers.",
            "ops": [
                f"Bilinear 2× upsample + 3×3 depthwise-separable conv ({c2}→{c1})",
                f"Concat [up, gated_skip] ({c1*2}→{c1}) + 2 × ConvNeXtBlock({c1})",
            ],
            "why": "Maintains separation inside tight loops where over-thickening would collapse the skeleton.",
        },
        {
            "id": "ag0",
            "name": "Spatial Attention Gate 0 (1/1)",
            "short": "AG-0",
            "kind": "Attention Gate",
            "stage": "ag0",
            "scale": "1/1",
            "in_shape": f"g:{fmt(c0, h, w)} + x:{fmt(c0, h, w)}",
            "out_shape": fmt(c0, h, w),
            "params": _count_params(model.ag0),
            "role": "Pixel-precise spatial gate on the raw 1/1 skip connection.",
            "ops": [
                f"W_g(g) + W_x(x) → {max(16, c0//2)} ch (1×1 Conv + Norm2d)",
                "GELU → Conv 1×1 → Sigmoid spatial mask ψ ∈ [0,1]",
                "Output: x ⊙ ψ",
            ],
            "why": "Crucial anti-leakage gate: a standard U-Net leaks sharp floral petals and ruled edges straight through 1/1 skips; AG-0 only opens where deep context confirms handwriting.",
        },
        {
            "id": "dec0",
            "name": "Decoder Stage 0 (1/1)",
            "short": "Dec 0 · 1/1",
            "kind": "Decoder",
            "stage": "dec0",
            "scale": "1/1",
            "in_shape": f"{fmt(c1, h2, w2)} + skip:{fmt(c0, h, w)}",
            "out_shape": fmt(c0, h, w),
            "params": _count_params(model.up0, model.dec0),
            "role": "Full-resolution refinement producing razor-sharp stroke edges and exact pixel alignment.",
            "ops": [
                f"Bilinear 2× upsample + 3×3 depthwise-separable conv ({c1}→{c0})",
                f"Concat [up, gated_skip] ({c0*2}→{c0}) + GroupNorm(8) + GELU",
                f"2 × ResConvBlock({c0}, 3×3, GroupNorm(8))",
            ],
            "why": "Preserves exact sub-pixel nib location needed by downstream Lee skeletonization and cubic Bézier fitting.",
        },
        {
            "id": "head_alpha",
            "name": "Ink Absorptance Head (α_ink)",
            "short": "Head: α_ink",
            "kind": "Output Head",
            "stage": "out",
            "scale": "1/1",
            "in_shape": fmt(c0, h, w),
            "out_shape": fmt(1, h, w),
            "params": _count_params(model.head_alpha),
            "role": "Predicts continuous ink matte α_ink ∈ [0, 1] (0 = paper/ruling/clutter, 1 = dense pen ink).",
            "ops": [
                f"Conv 3×3 ({c0}→{c0//2}) + GroupNorm(4) + GELU",
                f"Conv 1×1 ({c0//2}→1, init bias -2.2) + Sigmoid",
            ],
            "why": "Continuous target captures faint ballpoint skips & variable pressure while suppressing ruled lines beneath crossings.",
        },
        {
            "id": "head_skel",
            "name": "Centerline Ridge Head (S_skel)",
            "short": "Head: S_skel",
            "kind": "Output Head",
            "stage": "out",
            "scale": "1/1",
            "in_shape": fmt(c0, h, w),
            "out_shape": fmt(1, h, w),
            "params": _count_params(model.head_skel),
            "role": "Predicts Gaussian-softened medial-axis centerline S_skel ∈ [0, 1] (σ = 0.85 px).",
            "ops": [
                f"Conv 3×3 ({c0}→{c0//2}) + GroupNorm(4) + GELU",
                f"Conv 1×1 ({c0//2}→1, init bias -2.8) + Sigmoid",
            ],
            "why": "Aux topology head sharpens stroke midlines through tight loops and feeds downstream hysteresis: (α > 0.30) | (S > 0.45).",
        },
    ]

    for node in nodes:
        node["param_pct"] = round(100.0 * node["params"] / max(1, total_params), 2)

    edges = [
        {"from": "input_rgb", "to": "input_prep", "kind": "main"},
        {"from": "input_prep", "to": "enc0", "kind": "main"},
        {"from": "enc0", "to": "enc1", "kind": "down"},
        {"from": "enc1", "to": "enc2", "kind": "down"},
        {"from": "enc2", "to": "enc3", "kind": "down"},
        {"from": "enc3", "to": "bottleneck", "kind": "down"},
        {"from": "bottleneck", "to": "dec3", "kind": "up"},
        {"from": "dec3", "to": "dec2", "kind": "up"},
        {"from": "dec2", "to": "dec1", "kind": "up"},
        {"from": "dec1", "to": "dec0", "kind": "up"},
        {"from": "dec0", "to": "head_alpha", "kind": "head"},
        {"from": "dec0", "to": "head_skel", "kind": "head"},
        # Skip connections into attention gates
        {"from": "enc0", "to": "ag0", "kind": "skip"},
        {"from": "enc1", "to": "ag1", "kind": "skip"},
        {"from": "enc2", "to": "ag2", "kind": "skip"},
        {"from": "enc3", "to": "ag3", "kind": "skip"},
        # Gate context signals from upsampled decoder
        {"from": "bottleneck", "to": "ag3", "kind": "gate"},
        {"from": "dec3", "to": "ag2", "kind": "gate"},
        {"from": "dec2", "to": "ag1", "kind": "gate"},
        {"from": "dec1", "to": "ag0", "kind": "gate"},
        # Gated skip outputs into decoder stages
        {"from": "ag3", "to": "dec3", "kind": "gated_skip"},
        {"from": "ag2", "to": "dec2", "kind": "gated_skip"},
        {"from": "ag1", "to": "dec1", "kind": "gated_skip"},
        {"from": "ag0", "to": "dec0", "kind": "gated_skip"},
    ]

    return {
        "name": "InkSep-UNet",
        "total_params": total_params,
        "fp16_mb": round(total_params * 2 / (1024 * 1024), 2),
        "input_h": h,
        "input_w": w,
        "channels": list(model.channels),
        "nodes": nodes,
        "edges": edges,
    }
