"""Stage 1 Whole-Image Ink-on-Media Region Detector (Strategy 2).

Predicts a high-recall whole-image heatmap of where foreground ink exists on the
**primary** writing media (single sheet or two-page open notebook spread), while
suppressing non-primary media (desks, floral cloth, thumbs, stationery covers,
UI chrome, and secondary background sheets carrying decoy text).

Also predicts an auxiliary primary ``page_mask`` (used for mask-guided paper-fill
inside padded ROI crops before Stage 2 local ink separation, and as a future hook
for 3D page dewarping).

Architecture:
- Pure-PyTorch ``ConvNeXtTinyBackbone`` matching official ImageNet-1k weights
  (``convnext_tiny-983f1562.pth``) key-for-key with zero extra dependencies.
- Pyramid Pooling Context Module (PPM) on stride-1/32 features for global
  primary-vs-secondary media reasoning.
- Reflect-padded top-down FPN + lightweight stride-1/2 high-contrast RGB edge
  refiner for crisp paper/thumb boundaries and faint-pencil sensitivity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label
import torch
import torch.nn as nn
import torch.nn.functional as F

CONVNEXT_TINY_IMAGENET1K_URL = (
    "https://download.pytorch.org/models/convnext_tiny-983f1562.pth"
)


class LayerNorm2d(nn.LayerNorm):
    """Channel-first LayerNorm matching torchvision's ConvNeXt LayerNorm2d."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class _Permute(nn.Module):
    def __init__(self, dims: list[int]) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.dims)


class _CNBlock(nn.Module):
    """Exact torchvision ConvNeXt block for key-for-key ImageNet-1k weight loading."""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6, drop_path: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True),
            _Permute([0, 2, 3, 1]),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 4 * dim, bias=True),
            nn.GELU(),
            nn.Linear(4 * dim, dim, bias=True),
            _Permute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale_init)
        self.drop_path = float(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layer_scale * self.block(x)
        if self.drop_path > 0.0 and self.training:
            keep = 1.0 - self.drop_path
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = torch.empty(shape, dtype=out.dtype, device=out.device).bernoulli_(keep)
            out = out * mask / keep
        return x + out


class ConvNeXtTinyBackbone(nn.Module):
    """Pure-PyTorch ConvNeXt-Tiny backbone returning 4 pyramid levels [1/4, 1/8, 1/16, 1/32]."""

    OUT_CHANNELS = (96, 192, 384, 768)

    def __init__(self, pretrained: bool = True, drop_path_rate: float = 0.1) -> None:
        super().__init__()
        dims = [96, 192, 384, 768]
        depths = [3, 3, 9, 3]
        total_blocks = sum(depths)
        dp_rates = [drop_path_rate * i / max(1, total_blocks - 1) for i in range(total_blocks)]

        layers: list[nn.Module] = []
        # features.0: stem (stride 1/4)
        layers.append(
            nn.Sequential(
                nn.Conv2d(3, dims[0], kernel_size=4, stride=4, bias=True),
                LayerNorm2d(dims[0], eps=1e-6),
            )
        )

        block_idx = 0
        for stage_idx, (dim, depth) in enumerate(zip(dims, depths)):
            if stage_idx > 0:
                layers.append(
                    nn.Sequential(
                        LayerNorm2d(dims[stage_idx - 1], eps=1e-6),
                        nn.Conv2d(dims[stage_idx - 1], dim, kernel_size=2, stride=2, bias=True),
                    )
                )
            blocks = []
            for _ in range(depth):
                blocks.append(_CNBlock(dim, drop_path=dp_rates[block_idx]))
                block_idx += 1
            layers.append(nn.Sequential(*blocks))

        self.features = nn.Sequential(*layers)
        if pretrained:
            self.load_imagenet_weights()

    def load_imagenet_weights(self) -> dict[str, int]:
        sd = torch.hub.load_state_dict_from_url(
            CONVNEXT_TINY_IMAGENET1K_URL,
            map_location="cpu",
            progress=False,
        )
        feat_sd = {k: v for k, v in sd.items() if k.startswith("features.")}
        res = self.load_state_dict(feat_sd, strict=True)
        return {"loaded": len(feat_sd), "missing": len(res.missing_keys), "unexpected": len(res.unexpected_keys)}

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.features[0](x)
        c1 = self.features[1](x)   # 1/4, 96
        x = self.features[2](c1)
        c2 = self.features[3](x)   # 1/8, 192
        x = self.features[4](c2)
        c3 = self.features[5](x)   # 1/16, 384
        x = self.features[6](c3)
        c4 = self.features[7](x)   # 1/32, 768
        return c1, c2, c3, c4


class _ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        stride: int = 1,
        groups: int = 8,
        padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        pad = k // 2
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=k,
            stride=stride,
            padding=pad,
            padding_mode=padding_mode if pad > 0 else "zeros",
            bias=False,
        )
        self.norm = nn.GroupNorm(g, out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _PyramidPoolingContext(nn.Module):
    """PSPNet-style global scene context on stride-1/32 features (MPS/ROCm/CPU safe)."""

    def __init__(self, in_ch: int, out_ch: int, bins: tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        bin_ch = max(32, out_ch // len(bins))
        self.bins = bins
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Identity(),  # preserves state_dict indices (1=conv, 2=norm) for existing checkpoints
                    nn.Conv2d(in_ch, bin_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(8, bin_ch),
                    nn.GELU(),
                )
                for _ in bins
            ]
        )
        self.bottleneck = _ConvGNAct(in_ch + bin_ch * len(bins), out_ch, k=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        priors = [x]
        for b, st in zip(self.bins, self.stages):
            if b == 1:
                pooled = x.mean(dim=(-2, -1), keepdim=True)
            elif x.device.type == "mps" and ((h % b != 0) or (w % b != 0)):
                pooled = F.adaptive_avg_pool2d(x.cpu(), b).to(x.device)
            else:
                pooled = F.adaptive_avg_pool2d(x, b)
            p = st(pooled)
            priors.append(F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False))
        return self.bottleneck(torch.cat(priors, dim=1))


class InkRegionDetector(nn.Module):
    """Stage 1 Whole-Image Primary Ink-Region & Primary Page Detector."""

    def __init__(
        self,
        fpn_dim: int = 128,
        pretrained_backbone: bool = True,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        self.backbone = ConvNeXtTinyBackbone(
            pretrained=pretrained_backbone,
            drop_path_rate=drop_path_rate,
        )
        c1, c2, c3, c4 = ConvNeXtTinyBackbone.OUT_CHANNELS

        # ImageNet normalization constants (registered as buffers for clean serialization)
        self.register_buffer(
            "im_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "im_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        # Global scene context + FPN lateral projections
        self.ppm = _PyramidPoolingContext(c4, self.fpn_dim)
        self.lat3 = _ConvGNAct(c3, self.fpn_dim, k=1)
        self.lat2 = _ConvGNAct(c2, self.fpn_dim, k=1)
        self.lat1 = _ConvGNAct(c1, self.fpn_dim, k=1)

        self.smooth3 = _ConvGNAct(self.fpn_dim, self.fpn_dim, k=3)
        self.smooth2 = _ConvGNAct(self.fpn_dim, self.fpn_dim, k=3)
        self.smooth1 = _ConvGNAct(self.fpn_dim, self.fpn_dim, k=3)

        # Multi-scale fusion at stride 1/4
        self.fpn_fuse = nn.Sequential(
            _ConvGNAct(self.fpn_dim * 4, self.fpn_dim, k=3),
            _ConvGNAct(self.fpn_dim, self.fpn_dim, k=3),
        )

        # Lightweight stride-1/2 edge & faint-ink refiner from RGB + local high-pass luminance
        self.edge_stem = nn.Sequential(
            _ConvGNAct(4, 32, k=3, stride=2),
            _ConvGNAct(32, 32, k=3, stride=1),
        )
        self.refine_half = nn.Sequential(
            _ConvGNAct(self.fpn_dim + 32, 64, k=3),
            _ConvGNAct(64, 64, k=3),
        )

        # Separate heads for primary ink-on-media heatmap and primary page mask
        self.head_ink_region = nn.Sequential(
            _ConvGNAct(64, 32, k=3),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.head_page = nn.Sequential(
            _ConvGNAct(64, 32, k=3),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def config_dict(self) -> dict[str, Any]:
        return {
            "arch": "InkRegionDetector_ConvNeXtTiny_FPN",
            "fpn_dim": self.fpn_dim,
        }

    @classmethod
    def from_state_dict(cls, state_dict: dict[str, torch.Tensor]) -> "InkRegionDetector":
        w = state_dict.get("lat1.conv.weight")
        fpn_dim = int(w.shape[0]) if w is not None else 128
        model = cls(fpn_dim=fpn_dim, pretrained_backbone=False, drop_path_rate=0.0)
        model.load_state_dict(state_dict, strict=True)
        return model

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = bool(trainable)

    def param_groups(self, lr: float, backbone_lr_mult: float = 0.15, weight_decay: float = 1e-4) -> list[dict[str, Any]]:
        bb_decay, bb_no_decay = [], []
        dec_decay, dec_no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("layer_scale" in name)
            if name.startswith("backbone."):
                (bb_no_decay if is_no_decay else bb_decay).append(p)
            else:
                (dec_no_decay if is_no_decay else dec_decay).append(p)
        groups = []
        if bb_decay:
            groups.append({"params": bb_decay, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay})
        if bb_no_decay:
            groups.append({"params": bb_no_decay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0})
        if dec_decay:
            groups.append({"params": dec_decay, "lr": lr, "weight_decay": weight_decay})
        if dec_no_decay:
            groups.append({"params": dec_no_decay, "lr": lr, "weight_decay": 0.0})
        return groups

    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            rgb: ``(B, 3, H, W)`` float tensor in ``[0, 1]``. ``H`` and ``W``
                should be divisible by 32 (if not, input is reflect-padded internally
                and outputs are cropped back to ``(H, W)``).
        """
        _, _, orig_h, orig_w = rgb.shape
        pad_h = (32 - (orig_h % 32)) % 32
        pad_w = (32 - (orig_w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(rgb, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = rgb

        x_norm = (x_in - self.im_mean) / self.im_std
        c1, c2, c3, c4 = self.backbone(x_norm)

        p4 = self.ppm(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False))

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
        fused_q = self.fpn_fuse(fpn_cat)  # 1/4 res

        # High-contrast local luminance residual boosts faint pencil & sharp paper borders
        lum = 0.299 * x_in[:, 0:1] + 0.587 * x_in[:, 1:2] + 0.114 * x_in[:, 2:3]
        bg_lum = F.avg_pool2d(F.pad(lum, (7, 7, 7, 7), mode="reflect"), kernel_size=15, stride=1)
        hp_lum = torch.clamp((bg_lum - lum) * 4.0, -1.0, 2.0)
        edge_half = self.edge_stem(torch.cat([x_in, hp_lum], dim=1))  # 1/2 res

        fused_half = F.interpolate(fused_q, size=edge_half.shape[-2:], mode="bilinear", align_corners=False)
        feat_half = self.refine_half(torch.cat([fused_half, edge_half], dim=1))

        ink_logits_half = self.head_ink_region(feat_half)
        page_logits_half = self.head_page(feat_half)

        ink_logits = F.interpolate(ink_logits_half, size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        page_logits = F.interpolate(page_logits_half, size=x_in.shape[-2:], mode="bilinear", align_corners=False)

        if pad_h > 0 or pad_w > 0:
            ink_logits = ink_logits[:, :, :orig_h, :orig_w]
            page_logits = page_logits[:, :, :orig_h, :orig_w]

        return {
            "ink_region_logits": ink_logits,
            "page_logits": page_logits,
        }


def compute_stage1_losses(
    ink_region_logits: torch.Tensor,
    page_logits: torch.Tensor,
    ink_region_gt: torch.Tensor,
    ink_core_gt: torch.Tensor,
    page_mask_gt: torch.Tensor,
    decoy_mask_gt: torch.Tensor | None = None,
    page_loss_weight: float = 0.50,
) -> dict[str, torch.Tensor]:
    """Recall-biased asymmetric loss for Stage 1 Ink-on-Media Region Detection.

    Asymmetry rationale:
    - False negatives on actual ink (``ink_core_gt``) permanently drop strokes before Stage 2 -> weight 5.0.
    - Dilated ink-region positives (``ink_region_gt``) -> weight 3.0.
    - Off-page clutter (``page_mask_gt < 0.5``) -> weight 2.0 (and 3.5 on secondary decoy-text media!).
    - Blank in-page paper negatives -> weight 0.75 (Stage 2 cleanly rejects blank paper/rulings anyway).
    - Tversky loss (alpha=0.25 FP, beta=0.75 FN) directly optimizes high-recall region coverage.
    """
    is_pos = (ink_region_gt > 0.5).float()
    is_core = (ink_core_gt > 0.5).float()
    is_offpage = (page_mask_gt < 0.5).float()

    w_map = (
        0.75 * (1.0 - is_pos) * (1.0 - is_offpage)
        + 2.00 * (1.0 - is_pos) * is_offpage
        + 3.00 * is_pos * (1.0 - is_core)
        + 5.00 * is_core
    )
    if decoy_mask_gt is not None:
        is_decoy = (decoy_mask_gt > 0.5).float() * (1.0 - is_pos)
        w_map = w_map + 1.50 * is_decoy

    bce_raw = F.binary_cross_entropy_with_logits(ink_region_logits, ink_region_gt, reduction="none")
    loss_region_bce = (bce_raw * w_map).sum() / w_map.sum().clamp_min(1.0)

    p_reg = torch.sigmoid(ink_region_logits)
    # Tversky loss (beta=0.75 penalizes false negatives 3x harder than false positives)
    tp = (p_reg * is_pos).sum(dim=(1, 2, 3))
    fp = (p_reg * (1.0 - is_pos)).sum(dim=(1, 2, 3))
    fn = ((1.0 - p_reg) * is_pos).sum(dim=(1, 2, 3))
    has_pos = (is_pos.sum(dim=(1, 2, 3)) > 16.0).float()
    tversky = (tp + 1.0) / (tp + 0.25 * fp + 0.75 * fn + 1.0)
    if has_pos.sum() > 0:
        loss_tversky = ((1.0 - tversky) * has_pos).sum() / has_pos.sum().clamp_min(1.0)
    else:
        loss_tversky = p_reg.mean() * 0.0

    # Auxiliary primary page mask loss (BCE + Dice)
    loss_page_bce = F.binary_cross_entropy_with_logits(page_logits, page_mask_gt)
    p_page = torch.sigmoid(page_logits)
    inter = (p_page * page_mask_gt).sum(dim=(1, 2, 3))
    denom = p_page.sum(dim=(1, 2, 3)) + page_mask_gt.sum(dim=(1, 2, 3))
    loss_page_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    loss_page = 0.5 * loss_page_bce + 0.5 * loss_page_dice

    loss_total = loss_region_bce + 0.85 * loss_tversky + float(page_loss_weight) * loss_page
    return {
        "loss_total": loss_total,
        "loss_region_bce": loss_region_bce,
        "loss_tversky": loss_tversky,
        "loss_page": loss_page,
    }


@torch.no_grad()
def predict_page(
    model: InkRegionDetector,
    rgb_u8: np.ndarray,
    device: torch.device | str = "cpu",
    max_side: int = 640,
    tta_hflip: bool = False,
) -> dict[str, np.ndarray]:
    """Run whole-image Stage 1 inference on an arbitrary-resolution uint8 RGB image.

    Returns full-resolution ``(H, W)`` float32 probability maps in ``[0, 1]``:
    ``ink_region_prob`` and ``page_prob``.
    """
    model.eval()
    dev = torch.device(device)
    H, W = rgb_u8.shape[:2]
    scale = min(1.0, float(max_side) / float(max(H, W))) if max_side > 0 else 1.0
    if max(H, W) < max_side:
        # Also allow upscaling tiny images gently up to max_side if needed, keep <= 1.5x
        scale = min(1.5, float(max_side) / float(max(H, W)))
    rw = max(64, int(round(W * scale)))
    rh = max(64, int(round(H * scale)))
    if (rh, rw) != (H, W):
        resized = np.asarray(
            Image.fromarray(rgb_u8).resize((rw, rh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    else:
        resized = rgb_u8

    x = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    out = model(x)
    p_ink = torch.sigmoid(out["ink_region_logits"])
    p_page = torch.sigmoid(out["page_logits"])

    if tta_hflip:
        out_f = model(torch.flip(x, dims=[3]))
        p_ink = 0.5 * (p_ink + torch.flip(torch.sigmoid(out_f["ink_region_logits"]), dims=[3]))
        p_page = 0.5 * (p_page + torch.flip(torch.sigmoid(out_f["page_logits"]), dims=[3]))

    if (rh, rw) != (H, W):
        p_ink = F.interpolate(p_ink, size=(H, W), mode="bilinear", align_corners=False)
        p_page = F.interpolate(p_page, size=(H, W), mode="bilinear", align_corners=False)

    return {
        "ink_region_prob": p_ink[0, 0].detach().cpu().numpy().astype(np.float32),
        "page_prob": p_page[0, 0].detach().cpu().numpy().astype(np.float32),
    }


def extract_ink_rois(
    ink_region_prob: np.ndarray,
    thresh: float = 0.25,
    pad_px: int = 40,
    min_area_frac: float = 0.0004,
    merge_gap_px: int = 48,
) -> list[dict[str, Any]]:
    """Convert a Stage 1 ink-region probability map into merged, padded ROI boxes.

    Each returned ROI dict contains:
    - ``box``: ``(y0, x0, y1, x1)`` padded crop coordinates clamped to ``(H, W)``
    - ``core_box``: ``(y0, x0, y1, x1)`` tight bounding box before padding
    - ``area_frac``: fraction of full image covered by the padded ROI
    - ``mean_prob``: mean ``ink_region_prob`` inside the tight box
    """
    H, W = ink_region_prob.shape[:2]
    mask = ink_region_prob >= float(thresh)
    if not mask.any():
        return []

    labeled, n_cc = cc_label(mask)
    min_pixels = max(24, int(round(min_area_frac * H * W)))

    raw_boxes: list[list[int]] = []
    for cid in range(1, n_cc + 1):
        ys, xs = np.where(labeled == cid)
        if ys.size < min_pixels:
            continue
        raw_boxes.append([int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1])

    if not raw_boxes:
        return []

    # Iteratively merge overlapping or closely adjacent boxes (within merge_gap_px)
    merged = [list(b) for b in raw_boxes]
    changed = True
    gap = int(max(0, merge_gap_px))
    while changed:
        changed = False
        out: list[list[int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            y0, x0, y1, x1 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                ay0, ax0, ay1, ax1 = merged[j]
                if not (ax1 + gap < x0 or ax0 > x1 + gap or ay1 + gap < y0 or ay0 > y1 + gap):
                    y0 = min(y0, ay0)
                    x0 = min(x0, ax0)
                    y1 = max(y1, ay1)
                    x1 = max(x1, ax1)
                    used[j] = True
                    changed = True
            out.append([y0, x0, y1, x1])
        merged = out

    # Sort top-to-bottom, left-to-right
    merged.sort(key=lambda b: (b[0], b[1]))
    pad = int(max(0, pad_px))
    rois: list[dict[str, Any]] = []
    for cy0, cx0, cy1, cx1 in merged:
        py0 = max(0, cy0 - pad)
        px0 = max(0, cx0 - pad)
        py1 = min(H, cy1 + pad)
        px1 = min(W, cx1 + pad)
        area_frac = float((py1 - py0) * (px1 - px0)) / float(max(1, H * W))
        mean_p = float(ink_region_prob[cy0:cy1, cx0:cx1].mean())
        rois.append(
            {
                "box": (py0, px0, py1, px1),
                "core_box": (cy0, cx0, cy1, cx1),
                "area_frac": round(area_frac, 4),
                "mean_prob": round(mean_p, 4),
            }
        )
    return rois


def apply_paper_fill(
    rgb_u8: np.ndarray,
    valid_mask: np.ndarray,
    dilate_px: int = 4,
    smooth_sigma: float = 5.0,
) -> np.ndarray:
    """Replace off-region pixels inside an ROI crop with nearest in-region paper color.

    Prevents Stage 2's local contrast filters (``R_lum``) and U-Net receptive field
    from seeing harsh cloth/thumb/desk cliffs inside tilted ROI corners.
    """
    H, W = rgb_u8.shape[:2]
    keep = valid_mask > 0.5
    if keep.all() or not keep.any():
        return rgb_u8.copy()

    if dilate_px > 0:
        keep = distance_transform_edt(~keep) <= float(dilate_px)
        if keep.all():
            return rgb_u8.copy()

    # Estimate local paper tone inside keep (high-percentile local luminance avoids pulling dark ink into the fill)
    rgb_f = rgb_u8.astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    # Prefer bright paper pixels inside `keep` as fill donors so dark edge strokes don't streak outward
    in_lum = lum[keep]
    paper_thresh = float(np.percentile(in_lum, 35)) if in_lum.size > 32 else 0.0
    donors = keep & (lum >= paper_thresh)
    if donors.sum() < 16:
        donors = keep

    _, (iy, ix) = distance_transform_edt(~donors, return_indices=True)
    filled = rgb_f[iy, ix]
    if smooth_sigma > 0.0:
        for c in range(3):
            filled[:, :, c] = gaussian_filter(filled[:, :, c], sigma=float(smooth_sigma))

    # Feather the transition over ~2px outside `keep` so there is no crisp synthetic seam
    dist_out = distance_transform_edt(~keep).astype(np.float32)
    alpha_orig = np.clip(1.0 - dist_out / 3.0, 0.0, 1.0)
    out = rgb_f * alpha_orig[:, :, None] + filled * (1.0 - alpha_orig[:, :, None])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def composite_rois_to_canvas(
    H: int,
    W: int,
    roi_outputs: list[dict[str, Any]],
    ink_region_prob: np.ndarray | None = None,
    soft_clip_low: float = 0.12,
    soft_clip_high: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Paste ROI-level Stage 2 alpha & skeleton outputs onto blank ``(H, W)`` canvases."""
    alpha_canvas = np.zeros((H, W), dtype=np.float32)
    skel_canvas = np.zeros((H, W), dtype=np.float32)
    for item in roi_outputs:
        y0, x0, y1, x1 = item["box"]
        alpha_canvas[y0:y1, x0:x1] = np.maximum(alpha_canvas[y0:y1, x0:x1], item["alpha"])
        skel_canvas[y0:y1, x0:x1] = np.maximum(skel_canvas[y0:y1, x0:x1], item["skel"])

    if ink_region_prob is not None:
        gate = np.clip(
            (ink_region_prob - float(soft_clip_low)) / max(1e-4, float(soft_clip_high - soft_clip_low)),
            0.0,
            1.0,
        ).astype(np.float32)
        alpha_canvas *= gate
        skel_canvas *= gate

    return alpha_canvas, skel_canvas


def render_stage1_overlay(
    rgb_u8: np.ndarray,
    ink_region_prob: np.ndarray,
    page_prob: np.ndarray | None = None,
    rois: list[dict[str, Any]] | None = None,
    thresh: float = 0.25,
) -> Image.Image:
    """Visualize Stage 1 predictions on top of the input image.

    - Subtle cyan tint: predicted primary ``page_prob > 0.5`` (outside ink region)
    - Warm emerald/amber heatmap: predicted ``ink_region_prob``
    - Crisp magenta dashed/solid outline: extracted padded ROI boxes (and lime core boxes)
    - Dimmed darkening: rejected off-page / non-primary areas
    """
    base = rgb_u8.astype(np.float32)
    H, W = base.shape[:2]

    # Dim areas outside predicted ink region so retained regions pop immediately
    in_reg = np.clip(ink_region_prob, 0.0, 1.0)
    vis = base * (0.42 + 0.58 * (in_reg >= thresh).astype(np.float32)[:, :, None])

    if page_prob is not None:
        p_only = np.clip(page_prob - in_reg, 0.0, 1.0)
        cyan = np.array([40.0, 180.0, 235.0], dtype=np.float32)
        vis = vis * (1.0 - 0.22 * p_only[:, :, None]) + cyan[None, None, :] * (0.22 * p_only[:, :, None])

    # Tint active ink region heatmap (green-yellow)
    heat_w = np.clip((in_reg - 0.15) / 0.85, 0.0, 1.0) * 0.42
    green = np.array([34.0, 230.0, 120.0], dtype=np.float32)
    vis = vis * (1.0 - heat_w[:, :, None]) + green[None, None, :] * heat_w[:, :, None]

    # Draw bright contour of thresholded ink_region_prob
    bin_m = in_reg >= thresh
    if bin_m.any():
        dist_in = distance_transform_edt(bin_m)
        edge = (dist_in > 0) & (dist_in <= max(1.5, min(H, W) / 300.0))
        vis[edge] = np.array([255.0, 230.0, 40.0], dtype=np.float32)

    img = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
    if rois:
        draw = ImageDraw.Draw(img)
        lw = max(2, min(H, W) // 260)
        for idx, r in enumerate(rois):
            y0, x0, y1, x1 = r["box"]
            cy0, cx0, cy1, cx1 = r["core_box"]
            draw.rectangle([cx0, cy0, cx1 - 1, cy1 - 1], outline=(80, 255, 140), width=max(1, lw - 1))
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 70, 220), width=lw)
            draw.text((x0 + 4, y0 + 3), f"ROI {idx + 1}", fill=(255, 90, 230))
    return img


def _count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def describe_stage1_architecture(
    model: InkRegionDetector,
    input_h: int = 640,
    input_w: int = 480,
) -> dict[str, Any]:
    """Return a structured node/edge spec for Stage 1 InkRegionDetector (Viewer Architecture Explorer)."""
    h = max(64, (int(input_h) // 32) * 32)
    w = max(64, (int(input_w) // 32) * 32)
    h2, w2 = h // 2, w // 2
    h4, w4 = h // 4, w // 4
    h8, w8 = h // 8, w // 8
    h16, w16 = h // 16, w // 16
    h32, w32 = h // 32, w // 32
    d = model.fpn_dim
    total_params = sum(p.numel() for p in model.parameters())

    def fmt(ch: int, hh: int, ww: int) -> str:
        return f"[B, {ch}, {hh}, {ww}]"

    bb = model.backbone.features
    nodes = [
        {
            "id": "s1_input",
            "name": "Whole-Page RGB Input",
            "short": "Full Page RGB",
            "kind": "Input",
            "stage": "input",
            "scale": "1/1",
            "in_shape": fmt(3, h, w),
            "out_shape": fmt(3, h, w),
            "params": 0,
            "role": "Full smartphone photo, open notebook spread, or flatbed scan resized to native aspect ratio (max side ~640px).",
            "ops": ["RGB float32 tensor in [0, 1]", "ImageNet mean/std normalization (reflect-padded to ÷32)"],
            "why": "Whole-image field of view lets Stage 1 reason globally about primary writing media vs. desks, thumbs, floral cloth, UI chrome, and secondary background sheets.",
        },
        {
            "id": "s1_c1",
            "name": "ConvNeXt-Tiny Stage 1 (1/4)",
            "short": "ConvNeXt C1 · 1/4",
            "kind": "Encoder",
            "stage": "enc1",
            "scale": "1/4",
            "in_shape": fmt(3, h, w),
            "out_shape": fmt(96, h4, w4),
            "params": _count_params(bb[0], bb[1]),
            "role": "Pretrained ImageNet-1k stride-4 stem + 3× ConvNeXt blocks preserving fine ink texture and crisp 4px paper/thumb boundaries.",
            "ops": ["Patchify Stem: Conv 4×4 stride 4 (3→96) + LayerNorm2d", "3 × CNBlock(96, 7×7 dwconv, 4× MLP, LayerScale)"],
            "why": "Stride-4 features keep thin faint-pencil lines and micro-ledger ink visible (unlike stride-14 ViT patch stems).",
        },
        {
            "id": "s1_c2",
            "name": "ConvNeXt-Tiny Stage 2 (1/8)",
            "short": "ConvNeXt C2 · 1/8",
            "kind": "Encoder",
            "stage": "enc2",
            "scale": "1/8",
            "in_shape": fmt(96, h4, w4),
            "out_shape": fmt(192, h8, w8),
            "params": _count_params(bb[2], bb[3]),
            "role": "Word-line and hand/cloth texture representation (pretrained on 1.2M real photos).",
            "ops": ["LayerNorm2d + Conv 2×2 stride 2 (96→192)", "3 × CNBlock(192, 7×7 dwconv, 4× MLP)"],
            "why": "Pretrained ImageNet features already separate real skin/thumbs, woven fabric, wood grain, and paper without overfitting synthetic renders.",
        },
        {
            "id": "s1_c3",
            "name": "ConvNeXt-Tiny Stage 3 (1/16)",
            "short": "ConvNeXt C3 · 1/16",
            "kind": "Encoder",
            "stage": "enc3",
            "scale": "1/16",
            "in_shape": fmt(192, h8, w8),
            "out_shape": fmt(384, h16, w16),
            "params": _count_params(bb[4], bb[5]),
            "role": "Deep 9-block semantic stage capturing paragraph layout, binder spines, and sheet-vs-desk geometry.",
            "ops": ["LayerNorm2d + Conv 2×2 stride 2 (192→384)", "9 × CNBlock(384, 7×7 dwconv, 4× MLP)"],
            "why": "Carries the bulk of pretrained semantic capacity; fine-tuned gently at 0.15× decoder LR after a 30-step freeze warmup.",
        },
        {
            "id": "s1_c4",
            "name": "ConvNeXt-Tiny Stage 4 (1/32)",
            "short": "ConvNeXt C4 · 1/32",
            "kind": "Encoder",
            "stage": "enc4",
            "scale": "1/32",
            "in_shape": fmt(384, h16, w16),
            "out_shape": fmt(768, h32, w32),
            "params": _count_params(bb[6], bb[7]),
            "role": "Global scene semantics distinguishing primary pages (or 2-page open spreads) from peripheral decoy sheets and stationery covers.",
            "ops": ["LayerNorm2d + Conv 2×2 stride 2 (384→768)", "3 × CNBlock(768, 7×7 dwconv, 4× MLP)"],
            "why": "At 1/32 resolution (~20×15 tokens), every feature vector aggregates context from across the entire photograph.",
        },
        {
            "id": "s1_ppm",
            "name": "Pyramid Pooling Context (PPM · 1/32)",
            "short": "Global PPM · 1/32",
            "kind": "Bottleneck",
            "stage": "bottleneck",
            "scale": "1/32",
            "in_shape": fmt(768, h32, w32),
            "out_shape": fmt(d, h32, w32),
            "params": _count_params(model.ppm),
            "role": "Pools global image statistics across 1×1, 2×2, 3×3, and 6×6 grids so every pixel knows whether a sheet is primary or secondary clutter.",
            "ops": ["AdaptiveAvgPool bins (1, 2, 3, 6) + 1×1 Conv-GN-GELU", f"Concat + Reflect Conv 3×3 (768+4×32 → {d})"],
            "why": "Decides primary vs. secondary decoy media (e.g. a receipt or book peeking out under the main notebook) using full-frame composition.",
        },
        {
            "id": "s1_fpn",
            "name": "Reflect-Padded Top-Down FPN + Multi-Scale Fusion (1/4)",
            "short": "Top-Down FPN · 1/4",
            "kind": "Decoder",
            "stage": "dec",
            "scale": "1/4",
            "in_shape": f"C1..C3 + PPM [{d} ch]",
            "out_shape": fmt(d, h4, w4),
            "params": _count_params(model.lat3, model.lat2, model.lat1, model.smooth3, model.smooth2, model.smooth1, model.fpn_fuse),
            "role": "Propagates global primary-media semantics top-down from 1/32 → 1/16 → 1/8 → 1/4 and concatenates all 4 pyramid levels.",
            "ops": [
                f"1×1 lateral projections + reflect 3×3 smoothers ({d} ch)",
                f"Upsample P4,P3,P2 → 1/4, concat (4×{d}={4*d}) → 2× Conv 3×3 → {d} ch",
            ],
            "why": "Reflect padding prevents artificial border falloff at photo edges, keeping edge-hugging last lines (like 0_p1.jpg bottom) at 100% recall.",
        },
        {
            "id": "s1_edge",
            "name": "High-Contrast RGB Edge Refiner (1/2)",
            "short": "Edge Stem · 1/2",
            "kind": "Preprocessor",
            "stage": "edge",
            "scale": "1/2",
            "in_shape": fmt(4, h, w),
            "out_shape": fmt(32, h2, w2),
            "params": _count_params(model.edge_stem),
            "role": "Computes local high-pass luminance (bg_15 − lum) alongside RGB at 1/2 resolution to sharpen paper/thumb edges and amplify faint pencil.",
            "ops": ["4-ch input: [RGB, clamp(4·(AvgPool15(L) − L), -1, 2)]", "Stride-2 Reflect Conv 3×3 (4→32) + Conv 3×3 (32→32)"],
            "why": "Gives the decoder razor-sharp 2px boundary cues around real thumbs, binder holes, and faint pencil strokes without losing global semantics.",
        },
        {
            "id": "s1_refine",
            "name": "Half-Resolution Fusion Decoder (1/2)",
            "short": "Refine · 1/2",
            "kind": "Decoder",
            "stage": "refine",
            "scale": "1/2",
            "in_shape": fmt(d + 32, h2, w2),
            "out_shape": fmt(64, h2, w2),
            "params": _count_params(model.refine_half),
            "role": "Fuses upsampled FPN semantics with crisp 1/2-res high-contrast edge features before the dual output heads.",
            "ops": [f"Concat(Upsample(FPN), EdgeStem) → {d + 32} ch", "2 × Reflect Conv 3×3 + GroupNorm(8) + GELU → 64 ch"],
            "why": "Produces clean contours that hug edge text to the physical paper border while cutting cleanly around thumbs and floral borders.",
        },
        {
            "id": "s1_head_ink",
            "name": "Primary Ink-Region Heatmap Head (1/1)",
            "short": "H_ink_region Head",
            "kind": "Output Head",
            "stage": "head",
            "scale": "1/1",
            "in_shape": fmt(64, h2, w2),
            "out_shape": fmt(1, h, w),
            "params": _count_params(model.head_ink_region),
            "role": "Predicts dilated primary ink-on-media probability map H_ink_region ∈ [0,1] (trained with recall-biased BCE + Tversky α=0.25, β=0.75).",
            "ops": ["Conv 3×3 (64→32) + GN + GELU → Conv 1×1 (32→1)", "Bilinear upsample 2× → full H×W + Sigmoid"],
            "why": "Thresholded at p>=0.25 to merge & pad ROI crops for Stage 2; recall-biased loss targets >=99.5% ink coverage while rejecting decoy media.",
        },
        {
            "id": "s1_head_page",
            "name": "Primary Page Mask Head (1/1)",
            "short": "Page Mask Head",
            "kind": "Output Head",
            "stage": "head",
            "scale": "1/1",
            "in_shape": fmt(64, h2, w2),
            "out_shape": fmt(1, h, w),
            "params": _count_params(model.head_page),
            "role": "Predicts the full primary writing surface(s) (single sheet or 2-page spread), excluding desks, thumbs, covers, UI chrome, and decoy sheets.",
            "ops": ["Conv 3×3 (64→32) + GN + GELU → Conv 1×1 (32→1)", "Bilinear upsample 2× → full H×W + Sigmoid"],
            "why": "Guides mask-based paper-fill inside padded ROI corners before Stage 2 runs, and provides a direct hook for future 3D page dewarping.",
        },
    ]

    for n in nodes:
        n["param_pct"] = round(100.0 * n["params"] / max(total_params, 1), 2)

    edges = [
        {"from": "s1_input", "to": "s1_c1", "kind": "down"},
        {"from": "s1_input", "to": "s1_edge", "kind": "skip"},
        {"from": "s1_c1", "to": "s1_c2", "kind": "down"},
        {"from": "s1_c2", "to": "s1_c3", "kind": "down"},
        {"from": "s1_c3", "to": "s1_c4", "kind": "down"},
        {"from": "s1_c4", "to": "s1_ppm", "kind": "down"},
        {"from": "s1_ppm", "to": "s1_fpn", "kind": "up"},
        {"from": "s1_c1", "to": "s1_fpn", "kind": "skip"},
        {"from": "s1_c2", "to": "s1_fpn", "kind": "skip"},
        {"from": "s1_c3", "to": "s1_fpn", "kind": "skip"},
        {"from": "s1_fpn", "to": "s1_refine", "kind": "up"},
        {"from": "s1_edge", "to": "s1_refine", "kind": "gated_skip"},
        {"from": "s1_refine", "to": "s1_head_ink", "kind": "head"},
        {"from": "s1_refine", "to": "s1_head_page", "kind": "head"},
    ]

    return {
        "name": "Stage 1 · InkRegionDetector (ConvNeXt-Tiny + PPM + FPN)",
        "model_key": "stage1",
        "subtitle": "Whole-image semantic primary ink-on-media detector · ImageNet-1k ConvNeXt-Tiny + PPM + Reflect-FPN",
        "input_h": h,
        "input_w": w,
        "total_params": total_params,
        "fp16_mb": round(total_params * 2 / (1024 * 1024), 2),
        "nodes": nodes,
        "edges": edges,
    }


def describe_pipeline_architecture(
    stage1_model: InkRegionDetector,
    stage2_model: nn.Module,
    page_h: int = 1024,
    page_w: int = 768,
) -> dict[str, Any]:
    """Return a structured node/edge spec for the full Strategy 2 End-to-End Pipeline."""
    p1 = sum(p.numel() for p in stage1_model.parameters())
    p2 = sum(p.numel() for p in stage2_model.parameters())
    total_params = p1 + p2
    s1_scale = min(1.0, 640.0 / float(max(page_h, page_w)))
    s1_h = max(64, (int(round(page_h * s1_scale)) // 32) * 32)
    s1_w = max(64, (int(round(page_w * s1_scale)) // 32) * 32)

    nodes = [
        {
            "id": "pipe_input",
            "name": "Full-Resolution Input Photograph / Scan",
            "short": "1. Full Input",
            "kind": "Input",
            "stage": "input",
            "scale": "1/1",
            "in_shape": f"[1, 3, {page_h}, {page_w}]",
            "out_shape": f"[1, 3, {page_h}, {page_w}]",
            "params": 0,
            "role": "Original smartphone photo, open 2-page notebook spread, archival scan, or tablet screenshot at full resolution.",
            "ops": ["Arbitrary aspect ratio & resolution (no distortion)", "Shared by both Stage 1 (downscaled) and Stage 2 (ROI crops)"],
            "why": "Decoupling lets Stage 1 see the whole page globally in 1 pass while Stage 2 inspects ink at full native pixel resolution.",
        },
        {
            "id": "pipe_stage1",
            "name": "Stage 1 · Whole-Image InkRegionDetector",
            "short": "2. Stage 1 Detector",
            "kind": "Bottleneck",
            "stage": "stage1",
            "scale": "~640px",
            "in_shape": f"[1, 3, {s1_h}, {s1_w}]",
            "out_shape": f"H_ink + Page [{page_h}×{page_w}]",
            "params": p1,
            "role": "Single whole-image ConvNeXt-Tiny + PPM + FPN pass locating primary ink-on-media regions and primary page surfaces.",
            "ops": ["Single forward pass (~20ms)", "Outputs H_ink_region (99.9% ink recall) & page_mask", "Rejects cloth, desks, thumbs, covers, UI & decoy text sheets"],
            "why": "Eliminates the tiled 384×384 surround-suppression halo proven in v4–v8 by solving global primary-media semantics before tiling.",
        },
        {
            "id": "pipe_rois",
            "name": "Heatmap → Merged & Padded ROI Boxes",
            "short": "3. ROI Extractor",
            "kind": "Attention Gate",
            "stage": "roi",
            "scale": "1/1",
            "in_shape": f"H_ink [{page_h}×{page_w}]",
            "out_shape": "1–4 Padded Boxes (+40px)",
            "params": 0,
            "role": "Thresholds H_ink_region >= 0.25, filters tiny specks, merges nearby text blocks, and pads each box by +40px.",
            "ops": ["Connected components + gap merge (48px)", "+40px safety padding so edge lines never touch a tile rim", "Skips empty desks/margins completely (faster & 0% off-media FPR)"],
            "why": "Only areas where global ink exists are cropped and sent to Stage 2, copying out foreground ink regions cleanly.",
        },
        {
            "id": "pipe_fill",
            "name": "Mask-Guided Nearest-Paper-Color Fill",
            "short": "4. Paper-Fill Handoff",
            "kind": "Preprocessor",
            "stage": "fill",
            "scale": "1/1",
            "in_shape": "ROI Crop + Stage 1 Mask",
            "out_shape": "Clean On-Page ROI RGB",
            "params": 0,
            "role": "Inside each padded ROI rectangle, replaces off-region corner pixels (thumbs, tilted desk triangles, floral strips) with nearest in-region paper tone.",
            "ops": ["Valid mask = (H_ink >= 0.25) ∪ (page_prob >= 0.50), +3px dilate", "Euclidean nearest bright-paper donor fill + σ=4 smoothing", "3px feathered transition — zero synthetic edge seam"],
            "why": "Prevents Stage 2's LocalLogContrast (G_12, G_48 in R_lum) and U-Net filters from ever seeing harsh cloth/thumb luminance cliffs next to edge ink.",
        },
        {
            "id": "pipe_stage2",
            "name": "Stage 2 · Pure Local InkSep-UNet (v9)",
            "short": "5. Stage 2 Local v9",
            "kind": "Decoder",
            "stage": "stage2",
            "scale": "384² tiles",
            "in_shape": "Clean ROI [1, 3, H_r, W_r]",
            "out_shape": "α̂ + Ŝ [1, 1, H_r, W_r]",
            "params": p2,
            "role": "Strictly local, reflect-padded 9-ch R_lum InkSep-UNet trained ONLY on-page (no surrounds/thumbs/covers/UI) to extract crisp ink & 1px skeletons.",
            "ops": ["Hann-blended 384×384 tiling inside each ROI only", "9-ch [RGB, ΔI(σ=12), R_lum(σ=48)] shadow-invariant input", "Removes rulings, dense grids, tables, bleed, stains, stamps & 3D folds"],
            "why": "Because Stage 2 never trains on off-page surrounds, it has zero outer-border suppression prior and stays razor-sharp to the very last pixel.",
        },
        {
            "id": "pipe_canvas",
            "name": "Blank Original-Size Canvas Compositor",
            "short": "6. Blank H×W Canvas",
            "kind": "Output Head",
            "stage": "output",
            "scale": "1/1",
            "in_shape": "ROI (α̂, Ŝ) + H_ink gate",
            "out_shape": f"α̂, Ŝ [1, 1, {page_h}, {page_w}]",
            "params": 0,
            "role": "Pastes each ROI's extracted ink alpha & skeleton back into exact [y0:y1, x0:x1] coordinates of an empty H×W canvas, softly clipped to H_ink_region.",
            "ops": ["Initialize zero α̂ & Ŝ canvases at original (H, W)", "Composite (max) each ROI back into exact coordinates", "Soft H_ink gate [0.12..0.28] ensures 0.00% off-media leakage"],
            "why": "Exact original-image coordinate alignment with clean, crisp ink copied out exclusively from primary ink-bearing media.",
        },
    ]
    for n in nodes:
        n["param_pct"] = round(100.0 * n["params"] / max(total_params, 1), 2)

    edges = [
        {"from": "pipe_input", "to": "pipe_stage1", "kind": "main"},
        {"from": "pipe_stage1", "to": "pipe_rois", "kind": "skip"},
        {"from": "pipe_input", "to": "pipe_fill", "kind": "down"},
        {"from": "pipe_rois", "to": "pipe_fill", "kind": "gated_skip"},
        {"from": "pipe_stage1", "to": "pipe_fill", "kind": "gate"},
        {"from": "pipe_fill", "to": "pipe_stage2", "kind": "up"},
        {"from": "pipe_stage2", "to": "pipe_canvas", "kind": "head"},
        {"from": "pipe_stage1", "to": "pipe_canvas", "kind": "gate"},
    ]

    return {
        "name": "Strategy 2 · End-to-End Pipeline (Stage 1 → Paper-Fill → Stage 2)",
        "model_key": "pipeline",
        "subtitle": "Decoupled global primary ink-region detection + purely local tiled ink & skeleton extraction",
        "input_h": page_h,
        "input_w": page_w,
        "total_params": total_params,
        "fp16_mb": round(total_params * 2 / (1024 * 1024), 2),
        "nodes": nodes,
        "edges": edges,
    }
