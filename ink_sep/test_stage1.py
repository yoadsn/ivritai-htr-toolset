"""Unit tests for Stage 1 InkRegionDetector, Stage 1 full-page data, and ROI handoff."""

from __future__ import annotations

import numpy as np
import torch

from ink_sep.page_detector import (
    ConvNeXtTinyBackbone,
    InkRegionDetector,
    apply_paper_fill,
    composite_rois_to_canvas,
    compute_stage1_losses,
    extract_ink_rois,
    predict_page,
)
from ink_sep.stage1_data import (
    compute_ink_region_target,
    generate_stage1_sample,
)


def test_convnext_pretrained_load_exact():
    bb = ConvNeXtTinyBackbone(pretrained=False)
    stats = bb.load_imagenet_weights()
    assert stats["loaded"] == 178
    assert stats["missing"] == 0
    assert stats["unexpected"] == 0


def test_detector_forward_and_roundtrip():
    m = InkRegionDetector(fpn_dim=96, pretrained_backbone=False).eval()
    for h, w in [(256, 192), (263, 211)]:
        x = torch.rand(1, 3, h, w)
        with torch.no_grad():
            out = m(x)
        assert out["ink_region_logits"].shape == (1, 1, h, w)
        assert out["page_logits"].shape == (1, 1, h, w)
        assert torch.isfinite(out["ink_region_logits"]).all()

    m2 = InkRegionDetector.from_state_dict(m.state_dict()).eval()
    x = torch.rand(1, 3, 256, 192)
    with torch.no_grad():
        o1 = m(x)["ink_region_logits"]
        o2 = m2(x)["ink_region_logits"]
    assert torch.allclose(o1, o2, atol=1e-5)


def test_stage1_loss_and_backward():
    m = InkRegionDetector(fpn_dim=64, pretrained_backbone=False)
    x = torch.rand(2, 3, 256, 192)
    reg = torch.zeros(2, 1, 256, 192)
    reg[:, :, 40:180, 30:150] = 1.0
    core = torch.zeros_like(reg)
    core[:, :, 60:160, 50:130] = 1.0
    pm = torch.zeros_like(reg)
    pm[:, :, 20:210, 15:175] = 1.0
    decoy = torch.zeros_like(reg)
    decoy[:, :, 215:255, 0:90] = 1.0

    out = m(x)
    ls = compute_stage1_losses(
        out["ink_region_logits"],
        out["page_logits"],
        reg,
        core,
        pm,
        decoy_mask_gt=decoy,
    )
    ls["loss_total"].backward()
    assert torch.isfinite(ls["loss_total"])
    assert m.head_ink_region[-1].weight.grad is not None
    assert m.backbone.features[0][0].weight.grad is not None


def test_stage1_data_regimes():
    # 1. Secondary decoy media strictly outside page_mask & ink_region
    s_dec = generate_stage1_sample(
        seed=901,
        target_h=448,
        target_w=384,
        composition="page_on_surround",
        domain="hebrew_hand",
        clutter="woven_fabric",
        page_3d="off",
        force_decoy=True,
        force_thumb=True,
        allow_rot90=False,
    )
    pm = s_dec["page_mask"][0].numpy()
    reg = s_dec["ink_region"][0].numpy()
    dec = s_dec["decoy_mask"][0].numpy()
    assert dec.sum() > 200, "Expected injected decoy media pixels"
    assert (dec * pm).sum() == 0, "Decoy media must lie strictly outside primary page_mask"
    assert (dec * reg).sum() == 0, "Decoy media must never be marked as primary ink_region"
    assert reg.sum() > 500, "Expected primary ink region"

    # 2. Two-page open spread has ink across both left and right halves
    s_sp = generate_stage1_sample(
        seed=902,
        target_h=384,
        target_w=512,
        composition="two_page_spread",
        domain="hebrew_hand",
        clutter="woven_fabric",
        page_3d="off",
        force_decoy=False,
        force_thumb=False,
        allow_rot90=False,
    )
    reg_sp = s_sp["ink_region"][0].numpy()
    assert reg_sp[:, :256].mean() > 0.15, "Left page of spread missing ink region"
    assert reg_sp[:, 256:].mean() > 0.15, "Right page of spread missing ink region"

    # 3. Digital screen UI chrome subtracted from page_mask
    s_ui = generate_stage1_sample(
        seed=903,
        target_h=448,
        target_w=384,
        composition="digital_screen",
        domain="digital_notes",
        clutter="ui_chrome",
        page_3d="off",
        force_decoy=False,
        force_thumb=False,
        allow_rot90=False,
    )
    pm_ui = s_ui["page_mask"][0].numpy()
    assert pm_ui[:20, :].mean() < 0.05, "Top UI chrome should be off-page"
    assert pm_ui[-16:, :].mean() < 0.05, "Bottom UI chrome should be off-page"

    # 4. Pure negative yields zero ink_region
    s_neg = generate_stage1_sample(
        seed=904,
        target_h=448,
        target_w=384,
        composition="page_on_surround",
        domain="pure_negative",
        clutter="stationery_cover",
        page_3d="off",
        force_decoy=True,
        force_thumb=False,
        allow_rot90=False,
    )
    assert float(s_neg["ink_region"].sum()) == 0.0


def test_roi_paper_fill_and_canvas_compositing():
    H, W = 400, 300
    prob = np.zeros((H, W), dtype=np.float32)
    prob[30:110, 40:140] = 0.9
    prob[260:340, 150:260] = 0.85

    rois = extract_ink_rois(prob, thresh=0.25, pad_px=20, merge_gap_px=20)
    assert len(rois) == 2
    assert rois[0]["box"] == (10, 20, 130, 160)
    assert rois[1]["box"] == (240, 130, 360, 280)

    # Test paper-fill replaces dark red cloth outside valid mask with warm cream paper
    rgb = np.full((120, 120, 3), 235, dtype=np.uint8)
    rgb[95:, :] = (180, 40, 60)  # pink floral cloth at bottom
    valid = np.ones((120, 120), dtype=np.float32)
    valid[95:, :] = 0.0
    filled = apply_paper_fill(rgb, valid, dilate_px=0, smooth_sigma=2.0)
    assert filled[110, 60, 1] > 210, "Off-page cloth should be filled with nearby cream paper tone"

    # Test compositing back onto blank HxW canvas
    roi_outs = []
    for r in rois:
        y0, x0, y1, x1 = r["box"]
        roi_outs.append(
            {
                "box": r["box"],
                "alpha": np.ones((y1 - y0, x1 - x0), dtype=np.float32) * 0.8,
                "skel": np.ones((y1 - y0, x1 - x0), dtype=np.float32) * 0.6,
            }
        )
    a_full, s_full = composite_rois_to_canvas(H, W, roi_outs, ink_region_prob=prob)
    assert a_full.shape == (H, W) and s_full.shape == (H, W)
    assert float(a_full[70, 90]) > 0.75
    assert float(a_full[190, 10]) == 0.0


def test_predict_page_helper():
    m = InkRegionDetector(fpn_dim=64, pretrained_backbone=False).eval()
    rgb = np.random.default_rng(0).integers(0, 255, size=(310, 230, 3), dtype=np.uint8)
    res = predict_page(m, rgb, device="cpu", max_side=256, tta_hflip=True)
    assert res["ink_region_prob"].shape == (310, 230)
    assert res["page_prob"].shape == (310, 230)
    assert 0.0 <= float(res["ink_region_prob"].min()) <= float(res["ink_region_prob"].max()) <= 1.0


if __name__ == "__main__":
    test_convnext_pretrained_load_exact()
    test_detector_forward_and_roundtrip()
    test_stage1_loss_and_backward()
    test_stage1_data_regimes()
    test_roi_paper_fill_and_canvas_compositing()
    test_predict_page_helper()
    print("ALL STAGE 1 TESTS PASSED!")
