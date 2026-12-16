"""Topology-preserving losses, evaluation metrics, and metric explanations for InkSep-UNet."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

METRIC_META: dict[str, dict[str, str]] = {
    "loss_total": {
        "label": "Total Loss",
        "group": "loss",
        "direction": "lower",
        "color": "#146b56",
        "short": "Weighted sum of all five ink-separation loss terms.",
        "formula": "L_ink + 1.0·L_dice + 1.0·L_skel + w_cl·L_clDice + 2.0·L_hard_neg",
    },
    "loss_ink": {
        "label": "Ink BCE + Charbonnier",
        "group": "loss",
        "direction": "lower",
        "color": "#2563eb",
        "short": "Stroke-width-weighted pixel BCE + smooth L1 on α_ink. Upweights thin 1.5 px ballpoint strokes (1 + 3/r) so faint strokes aren't ignored.",
        "formula": "mean(w_r · [BCE(α̂, α) + √((α̂−α)² + ε²)])",
    },
    "loss_dice": {
        "label": "Soft-Dice (α_ink)",
        "group": "loss",
        "direction": "lower",
        "color": "#7c3aed",
        "short": "Continuous overlap loss handling extreme ink sparsity (~5% ink pixels vs 95% paper) so the model can't cheat by predicting all zeros.",
        "formula": "1 − (2·Σ α̂α + ε) / (Σ α̂ + Σ α + ε)",
    },
    "loss_skel": {
        "label": "Centerline Focal-MSE",
        "group": "loss",
        "direction": "lower",
        "color": "#dc2626",
        "short": "Foreground-focused squared error on the Gaussian centerline ridge S_skel, keeping tight cursive loops sharp for downstream vectorization.",
        "formula": "mean((1 + 6·S)·(|Ŝ−S| + 0.1)·(Ŝ−S)²)",
    },
    "loss_cldice": {
        "label": "Soft-clDice (Topology)",
        "group": "loss",
        "direction": "lower",
        "color": "#d97706",
        "short": "Differentiable skeleton precision & recall (ramped in after warmup). Directly penalizes 1 px gaps at ruled crossings and residual ≥2 px stubs.",
        "formula": "1 − 2·Tprec(skel(α̂), α)·Tsens(skel(α), α̂) / (Tprec + Tsens)",
    },
    "loss_hard_neg": {
        "label": "Hard-Negative Distractor",
        "group": "loss",
        "direction": "lower",
        "color": "#be185d",
        "short": "Explicit false-positive penalty on known non-ink clutter (ruled lines, bleed-through, floral covers, stains) where α_gt = 0.",
        "formula": "mean_{M_dist ∧ α=0}[BCE(α̂, 0) + α̂²]",
    },
    "ink_f1": {
        "label": "Ink F1 (Hysteresis)",
        "group": "quality",
        "direction": "higher",
        "color": "#146b56",
        "short": "F1 overlap of downstream hysteresis mask (α̂ > 0.30 | Ŝ > 0.45) against GT ink. Primary overall extraction quality score.",
        "formula": "2·TP / (2·TP + FP + FN)",
    },
    "ink_iou": {
        "label": "Ink IoU",
        "group": "quality",
        "direction": "higher",
        "color": "#0284c7",
        "short": "Intersection-over-Union of predicted ink matte against GT ink.",
        "formula": "TP / (TP + FP + FN)",
    },
    "skel_f1": {
        "label": "Centerline F1",
        "group": "quality",
        "direction": "higher",
        "color": "#dc2626",
        "short": "F1 score of predicted centerline ridges (Ŝ > 0.35) against GT medial axes. Tracks stroke continuity and loop fidelity.",
        "formula": "2·TP_skel / (2·TP_skel + FP_skel + FN_skel)",
    },
    "distractor_fpr": {
        "label": "Distractor FPR (%)",
        "group": "anti_shortcut",
        "direction": "lower",
        "color": "#d97706",
        "short": "Percentage of known distractor pixels (ruled lines, bleed-through, floral borders) falsely predicted as ink. Target: < 0.5%.",
        "formula": "100 · FP_on_distractors / N_distractors",
    },
    "pure_neg_fpr": {
        "label": "Pure-Negative FPR (%)",
        "group": "anti_shortcut",
        "direction": "lower",
        "color": "#be185d",
        "short": "Percentage of pixels falsely marked as ink on pure-negative patches (α ≡ 0: empty ruled/floral/bleed pages). Tests anti-hallucination.",
        "formula": "100 · mean(α̂ > 0.30) on α ≡ 0 patches",
    },
    "real_0p1_margin_fpr": {
        "label": "0_p1.jpg Clutter FPR (%)",
        "group": "real_page",
        "direction": "lower",
        "color": "#7c3aed",
        "short": "Real-world false-positive ink % on the floral cover, woven desk, and empty ruled margins of 0_p1.jpg (unseen during training).",
        "formula": "100 · mean(α̂ > 0.30) on 0_p1 non-text regions",
    },
    "real_0p1_rot_iou": {
        "label": "0_p1.jpg Rotation Consistency",
        "group": "real_page",
        "direction": "higher",
        "color": "#0d9488",
        "short": "IoU agreement between predicting 0_p1.jpg upright vs rotated 90° and un-rotated. Verifies orientation-invariant perception (1D filters get ~0).",
        "formula": "IoU(M(I), rot⁻¹(M(rot(I))))",
    },
    "wild_rot_iou": {
        "label": "In-the-Wild Rotation Consistency",
        "group": "real_page",
        "direction": "higher",
        "color": "#2563eb",
        "short": "Mean 90° rotation-equivariance IoU across all local in_the_wild/ contributor pages (unseen during training). Drops sharply when grids or lines leak asymmetrically.",
        "formula": "mean_i IoU(M(I_i), rot⁻¹(M(rot(I_i))))",
    },
    "val_3d_ink_f1": {
        "label": "3D Page Ink F1",
        "group": "quality",
        "direction": "higher",
        "color": "#059669",
        "short": "Hysteresis Ink F1 across the 6 fixed 3D page-in-a-box validation scenes (arch, unfolded folds, >90° rolled corners, crumpled over far floor).",
        "formula": "2·TP_3d / (2·TP_3d + FP_3d + FN_3d)",
    },
    "val_3d_dist_fpr": {
        "label": "3D Page Distractor FPR (%)",
        "group": "anti_shortcut",
        "direction": "lower",
        "color": "#ea580c",
        "short": "False-positive ink % on 3D page distractors (crease shadows, rolled-over paper back-faces, table edges, defocused far floors, covers).",
        "formula": "100 · FP_3d_dist / N_3d_dist",
    },
}


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable soft-skeletonization (Shit et al., CVPR 2021)."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(iters):
        cur = _soft_erode(cur)
        opened = _soft_open(cur)
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(alpha_pred: torch.Tensor, alpha_gt: torch.Tensor, iters: int = 5, smooth: float = 1.0) -> torch.Tensor:
    """Compute differentiable soft-clDice loss over non-empty ink samples in the batch."""
    # Evaluate in float32 for numerical stability
    pred = alpha_pred.float()
    gt = alpha_gt.float()

    # Only compute clDice on samples that actually contain ink (skip pure-negative patches)
    ink_mass = gt.sum(dim=(1, 2, 3))
    has_ink = ink_mass > 10.0
    if not torch.any(has_ink):
        return pred.new_zeros(())

    pred = pred[has_ink]
    gt = gt[has_ink]
    skel_pred = soft_skeletonize(pred, iters=iters)
    skel_gt = soft_skeletonize(gt, iters=iters)

    tprec = ((skel_pred * gt).sum(dim=(1, 2, 3)) + smooth) / (skel_pred.sum(dim=(1, 2, 3)) + smooth)
    tsens = ((skel_gt * pred).sum(dim=(1, 2, 3)) + smooth) / (skel_gt.sum(dim=(1, 2, 3)) + smooth)
    cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
    return (1.0 - cl_dice).mean()


def compute_inksep_losses(
    alpha_logits: torch.Tensor,
    skel_logits: torch.Tensor,
    alpha_gt: torch.Tensor,
    skel_gt: torch.Tensor,
    distractor_gt: torch.Tensor,
    radius_weight: torch.Tensor | None = None,
    cldice_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute all 5 InkSep-UNet losses and total loss."""
    a_log = alpha_logits.float()
    s_log = skel_logits.float()
    a_gt = alpha_gt.float()
    s_gt = skel_gt.float()
    d_gt = distractor_gt.float()

    a_pred = torch.sigmoid(a_log)
    s_pred = torch.sigmoid(s_log)

    # 1. Stroke-width-weighted BCE + Charbonnier L1
    if radius_weight is None:
        w = torch.ones_like(a_gt)
    else:
        w = radius_weight.float()
    bce_map = F.binary_cross_entropy_with_logits(a_log, a_gt, reduction="none")
    charb_map = torch.sqrt((a_pred - a_gt).pow(2) + 1e-4) - 1e-2
    loss_ink = (w * (bce_map + charb_map)).mean()

    # 2. Continuous Soft-Dice (handles 4-9% ink sparsity; stable on pure-negative batches too)
    # Compute per-sample on ink-bearing patches; on pure negatives, penalize mean(a_pred)
    ink_mass = a_gt.sum(dim=(1, 2, 3))
    has_ink = ink_mass > 10.0
    if torch.any(has_ink):
        p_pos = a_pred[has_ink]
        t_pos = a_gt[has_ink]
        inter = (p_pos * t_pos).sum(dim=(1, 2, 3))
        denom = p_pos.sum(dim=(1, 2, 3)) + t_pos.sum(dim=(1, 2, 3))
        dice_pos = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        loss_dice = dice_pos.mean()
    else:
        loss_dice = a_pred.mean()

    # 3. Centerline Focal-MSE
    s_diff = s_pred - s_gt
    s_weight = (1.0 + 6.0 * s_gt) * (s_diff.abs() + 0.1)
    loss_skel = (s_weight * s_diff.pow(2)).mean() * 4.0

    # 4. Differentiable soft-clDice (only evaluated when weight > 0 to save warmup compute)
    if cldice_weight > 0.0:
        loss_cldice = soft_cldice_loss(a_pred, a_gt, iters=5)
    else:
        loss_cldice = a_pred.new_zeros(())

    # 5. Halo-Protected Hard-Negative Distractor Penalty on M_distractor * (1 - dilate3(alpha_gt))
    # Preserves v11's strong 2.0 weight and raw dist_sum normalization (0.59% VAL_LOCAL dist_FPR),
    # while the 3x3 positive-ink safety halo prevents distractor pixels directly touching stroke
    # boundaries from eroding crossing strokes.
    a_halo = F.max_pool2d(a_gt, kernel_size=3, stride=1, padding=1)
    neg_dist_mask = (d_gt * (1.0 - a_halo)).clamp(0.0, 1.0)
    dist_sum = neg_dist_mask.sum()
    if dist_sum > 1.0:
        bce_zero = F.binary_cross_entropy_with_logits(a_log, torch.zeros_like(a_log), reduction="none")
        s_zero = F.binary_cross_entropy_with_logits(s_log, torch.zeros_like(s_log), reduction="none")
        hard_map = bce_zero + a_pred.pow(2) + 0.5 * s_zero
        loss_hard_neg = (hard_map * neg_dist_mask).sum() / dist_sum
    else:
        loss_hard_neg = a_pred.new_zeros(())

    loss_total = (
        loss_ink
        + 1.0 * loss_dice
        + 1.0 * loss_skel
        + float(cldice_weight) * loss_cldice
        + 2.0 * loss_hard_neg
    )

    return {
        "loss_total": loss_total,
        "loss_ink": loss_ink,
        "loss_dice": loss_dice,
        "loss_skel": loss_skel,
        "loss_cldice": loss_cldice,
        "loss_hard_neg": loss_hard_neg,
    }


@torch.no_grad()
def compute_batch_metrics(
    alpha_pred: torch.Tensor,
    skel_pred: torch.Tensor,
    alpha_gt: torch.Tensor,
    skel_gt: torch.Tensor,
    distractor_gt: torch.Tensor,
) -> dict[str, float]:
    """Compute interpretable segmentation, centerline, and anti-shortcut FPR metrics."""
    a_p = alpha_pred.float()
    s_p = skel_pred.float()
    a_t = alpha_gt.float()
    s_t = skel_gt.float()
    d_t = distractor_gt.float()

    # Downstream hysteresis binary prediction
    pred_bin = (a_p > 0.30) | (s_p > 0.45)
    gt_bin = a_t > 0.25

    tp = (pred_bin & gt_bin).sum().item()
    fp = (pred_bin & ~gt_bin).sum().item()
    fn = (~pred_bin & gt_bin).sum().item()
    ink_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    ink_iou = tp / max(1.0, tp + fp + fn)

    # Centerline F1
    sp_bin = s_p > 0.35
    st_bin = s_t > 0.35
    s_tp = (sp_bin & st_bin).sum().item()
    s_fp = (sp_bin & ~st_bin).sum().item()
    s_fn = (~sp_bin & st_bin).sum().item()
    skel_f1 = (2.0 * s_tp) / max(1.0, 2.0 * s_tp + s_fp + s_fn)

    # Distractor FPR (% of known non-ink distractor pixels falsely predicted as ink)
    dist_neg = (d_t > 0.25) & ~gt_bin
    dist_n = dist_neg.sum().item()
    dist_fp = (pred_bin & dist_neg).sum().item()
    distractor_fpr = (100.0 * dist_fp / dist_n) if dist_n > 0 else 0.0

    # Pure negative FPR (patches with alpha_gt max == 0)
    pure_mask = a_t.amax(dim=(1, 2, 3)) < 1e-4
    if torch.any(pure_mask):
        pure_fpr = float(pred_bin[pure_mask].float().mean().item() * 100.0)
    else:
        pure_fpr = float("nan")

    return {
        "ink_f1": round(ink_f1, 4),
        "ink_iou": round(ink_iou, 4),
        "skel_f1": round(skel_f1, 4),
        "distractor_fpr": round(distractor_fpr, 4),
        "pure_neg_fpr": round(pure_fpr, 4) if pure_fpr == pure_fpr else None,  # type: ignore[dict-item]
    }
