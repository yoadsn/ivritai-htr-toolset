"""Unit tests for Orient Heb (rotation sign conventions, 4-way TTA equivariance,
gradient flow into extra R_lum/ΔI stem channels, blank/sparse fallbacks, and I/O).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from orient_heb.data import (
    DEFAULT_DONATED_MANIFEST,
    PAIRED_4ROT_ORDER,
    OrientHebSynthDataset,
    corrupt_upright_for_label,
    load_verified_donated_manifest,
    sample_orient_synth_config,
)
from orient_heb.model import (
    CW_DEGREES,
    IsotropicRlumPrep,
    OrientHebConfig,
    OrientHebModel,
    apply_cw_rotation_pil,
    apply_cw_rotation_tensor,
    clean_ink_mask,
    compute_ink_bboxes_norm,
    compute_orient_heb_loss,
    cw_to_pil_ccw,
    pil_to_rgb01_tensor,
)

ROOT = Path(__file__).resolve().parent.parent


def _make_asymmetric_arrow_image(size: int = 64) -> Image.Image:
    """Create a strongly asymmetric L-arrow RGB image with unique quadrant colors."""
    arr = np.full((size, size, 3), 245, dtype=np.uint8)
    # Vertical stem on the right (like Hebrew right margin / tall ל on right-top)
    arr[8:54, 44:52] = [20, 30, 180]
    # Horizontal roof at the top (top-heavy Hebrew bar)
    arr[8:16, 16:52] = [180, 20, 30]
    # Small punctuation dot at bottom-left
    arr[48:56, 10:18] = [20, 140, 40]
    return Image.fromarray(arr, mode="RGB")


class OrientHebTests(unittest.TestCase):
    def test_cw_rotation_pil_and_tensor_exact_match(self) -> None:
        im = _make_asymmetric_arrow_image(64)
        t = pil_to_rgb01_tensor(im).unsqueeze(0)  # [1, 3, 64, 64]

        for k, deg in enumerate(CW_DEGREES):
            im_rot = apply_cw_rotation_pil(im, deg)
            t_rot_from_pil = pil_to_rgb01_tensor(im_rot).unsqueeze(0)
            t_rot_from_tensor = apply_cw_rotation_tensor(t, k)
            self.assertTrue(
                torch.allclose(t_rot_from_pil, t_rot_from_tensor, atol=1e-6),
                f"PIL and tensor CW rotation mismatch at {deg}°",
            )
            # Corrupting an upright image for target label `deg` and applying `deg` CW must restore exact upright
            corrupted = corrupt_upright_for_label(im, deg)
            restored = apply_cw_rotation_pil(corrupted, deg)
            self.assertTrue(
                np.array_equal(np.asarray(im), np.asarray(restored)),
                f"Round-trip corrupt->correct failed for label {deg}°",
            )

        # Verify 90° CW actually moves top-left pixel (0, 0) to top-right (0, W-1)
        grid = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
        rot90 = apply_cw_rotation_tensor(grid, 1)
        self.assertEqual(float(rot90[0, 0, 0, 3].item()), 0.0)
        self.assertEqual(float(rot90[0, 0, 3, 3].item()), 3.0)

    def test_rlum_prep_rotation_equivariance(self) -> None:
        prep = IsotropicRlumPrep().eval()
        im = _make_asymmetric_arrow_image(64)
        x = pil_to_rgb01_tensor(im).unsqueeze(0)
        y0 = prep(x)
        for k in (1, 2, 3):
            xk = apply_cw_rotation_tensor(x, k)
            yk = prep(xk)
            yk_expected = apply_cw_rotation_tensor(y0, k)
            self.assertTrue(
                torch.allclose(yk, yk_expected, atol=1e-4),
                f"IsotropicRlumPrep broke rotation equivariance at k={k} (max diff={(yk - yk_expected).abs().max().item()})",
            )

    def test_4way_equivariant_tta_sign_convention(self) -> None:
        """Verify P_eq(rot_m(x))[(c - m) % 4] == P_eq(x)[c] and exact argmax on an oracle arrow detector."""
        cfg = OrientHebConfig(glance_size=256, crop_size=96, num_interior_crops=2, num_edge_crops=2, num_fallback_crops=1)
        model = OrientHebModel(cfg, pretrained_backbone=False).eval()

        # Part A: Exact algebraic equivariance on untrained real Detail CNN over asymmetric crops
        im = _make_asymmetric_arrow_image(96)
        x_rgb = pil_to_rgb01_tensor(im)
        crops0 = torch.cat([x_rgb, x_rgb, torch.ones(1, 96, 96)], dim=0).view(1, 1, 7, 96, 96)
        p0 = model.predict_detail_tta_probs(crops0)[0]
        for m in (1, 2, 3):
            crops_m = apply_cw_rotation_tensor(crops0, m)
            pm = model.predict_detail_tta_probs(crops_m)[0]
            # Rotating input CW by m shifts the needed CW correction from c to (c - m) % 4
            expected_pm = torch.roll(p0, shifts=-m, dims=-1)
            self.assertTrue(
                torch.allclose(pm, expected_pm, atol=1e-4),
                f"Detail TTA equivariance sign mismatch at m={m}: got {pm.tolist()} vs expected {expected_pm.tolist()}",
            )

        # Part B: Oracle directional detector verifies exact ground-truth label recovery under TTA
        # Upright arrow has red horizontal roof in top half (row 8..16) and green dot at bottom-left
        orig_encode = model.encode_detail_crops

        def oracle_encode(crops7: torch.Tensor):
            # crops7: [B, K, 7, H, W]; detect which quadrant holds the green punctuation dot (ch1 > ch0 & ch1 > ch2)
            B, K, _, H, W = crops7.shape
            r, g, b = crops7[:, 0, 0], crops7[:, 0, 1], crops7[:, 0, 2]
            green = (g - 0.5 * (r + b)).clamp_min(0.0)
            q_tl = green[:, : H // 2, : W // 2].mean(dim=(-2, -1))
            q_tr = green[:, : H // 2, W // 2 :].mean(dim=(-2, -1))
            q_br = green[:, H // 2 :, W // 2 :].mean(dim=(-2, -1))
            q_bl = green[:, H // 2 :, : W // 2].mean(dim=(-2, -1))
            # Upright (needs 0° CW): dot at bottom-left -> class 0
            # Corrupted 270° CW (needs 90° CW): dot at bottom-right -> class 1
            # Corrupted 180° CW (needs 180° CW): dot at top-right -> class 2
            # Corrupted 90° CW (needs 270° CW): dot at top-left -> class 3
            logits = torch.stack([q_bl, q_br, q_tr, q_tl], dim=-1) * 40.0
            return torch.zeros((B, cfg.detail_dim)), logits, torch.ones((B, K)) / K

        model.encode_detail_crops = oracle_encode  # type: ignore[method-assign]
        try:
            for target_cls, target_deg in enumerate(CW_DEGREES):
                corrupted = corrupt_upright_for_label(im, target_deg)
                xc = pil_to_rgb01_tensor(corrupted)
                cc = torch.cat([xc, xc, torch.ones(1, 96, 96)], dim=0).view(1, 1, 7, 96, 96)
                probs = model.predict_detail_tta_probs(cc)[0]
                self.assertEqual(
                    int(probs.argmax().item()),
                    target_cls,
                    f"Oracle TTA predicted {probs.tolist()} for target_deg={target_deg} (cls={target_cls})",
                )
        finally:
            model.encode_detail_crops = orig_encode  # type: ignore[method-assign]

    def test_tight_ink_bbox_under_background_haze_and_thin_strokes(self) -> None:
        """Verify background sigmoid haze (~0.04) and isolated 1-px specks don't stretch ink bbox,
        while genuine 1-px-wide thin strokes are preserved intact."""
        alpha = torch.full((1, 1, 128, 128), 0.04, dtype=torch.float32)
        # Put 1-px thin horizontal strokes strictly in [x: 24..72, y: 16..56] (left-top quadrant)
        for row in (20, 32, 44, 54):
            alpha[0, 0, row, 24:72] = 0.85
        # Add isolated 1-px noise specks in far bottom-right corner
        alpha[0, 0, 120, 120] = 0.95
        alpha[0, 0, 110, 118] = 0.90

        cleaned = clean_ink_mask(alpha, thresh=0.30)
        # Isolated corner specks must be suppressed
        self.assertEqual(float(cleaned[0, 0, 120, 120].item()), 0.0)
        # Genuine 1-px thin strokes must remain intact!
        self.assertGreater(float(cleaned[0, 0, 32, 40].item()), 0.7)

        box = compute_ink_bboxes_norm(alpha)[0].tolist()
        # Tight box must wrap [24/127..72/127, 20/127..54/127] (+ 0.035 pad), NOT [0, 0, 1, 1]!
        self.assertGreater(box[0], 0.12)
        self.assertLess(box[2], 0.65)
        self.assertGreater(box[1], 0.08)
        self.assertLess(box[3], 0.52)

    def test_gated_extra_stem_gradient_flow_and_backward(self) -> None:
        cfg = OrientHebConfig(glance_size=256, crop_size=96, num_interior_crops=2, num_edge_crops=2, num_fallback_crops=1)
        model = OrientHebModel(cfg, pretrained_backbone=False).train()
        x = torch.rand(2, 3, 256, 256)
        alpha_gt = (torch.rand(2, 1, 64, 64) > 0.85).float()
        dist_gt = (torch.rand(2, 1, 64, 64) > 0.90).float()
        labels = torch.tensor([0, 2], dtype=torch.long)

        out = model(x, x)
        losses = compute_orient_heb_loss(out, labels, alpha_gt, dist_gt)
        losses["loss"].backward()

        for mod_name, stem in [("glance", model.glance_enc.stem_0), ("detail", model.detail_enc.stem_0)]:
            g_w = stem.extra_conv.weight.grad
            g_gate = stem.extra_gate.grad
            self.assertIsNotNone(g_w, f"{mod_name} extra_conv received no gradient")
            self.assertIsNotNone(g_gate, f"{mod_name} extra_gate received no gradient")
            assert g_w is not None and g_gate is not None
            self.assertTrue(torch.isfinite(g_w).all() and float(g_w.abs().sum().item()) > 0.0)
            self.assertTrue(torch.isfinite(g_gate).all() and float(g_gate.abs().sum().item()) > 0.0)

    def test_blank_and_sparse_fallback_and_safetensors_roundtrip(self) -> None:
        cfg = OrientHebConfig(glance_size=256, crop_size=96, num_interior_crops=2, num_edge_crops=2, num_fallback_crops=2)
        model = OrientHebModel(cfg, pretrained_backbone=False).eval()

        # Blank page must not NaN and must safely default to 0° when ink_fraction < blank_ink_threshold
        model.config.blank_ink_threshold = 0.99  # force blank guard trigger on untrained model
        blank = Image.new("RGB", (320, 240), (250, 250, 250))
        res_blank = model.predict_pil(blank, detail_max_side=256, tta_mode="off")
        self.assertTrue(res_blank["is_blank"])
        self.assertEqual(res_blank["rot_cw_deg"], 0)
        self.assertEqual(res_blank["pil_ccw_deg"], 0)

        # Save & reload safetensors round-trip exact parity
        model.config.blank_ink_threshold = 0.0015
        im = _make_asymmetric_arrow_image(256)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = model.save_pretrained(Path(tmp) / "ckpt")
            reloaded = OrientHebModel.from_pretrained(ckpt_dir, device="cpu").eval()
            p1 = model.predict_pil(im, detail_max_side=256, tta_mode="off")
            p2 = reloaded.predict_pil(im, detail_max_side=256, tta_mode="off")
            self.assertEqual(p1["probs"], p2["probs"])
            self.assertEqual(p1["rot_cw_deg"], p2["rot_cw_deg"])

    def test_donated_manifest_integrity(self) -> None:
        self.assertTrue(DEFAULT_DONATED_MANIFEST.is_file())
        data = load_verified_donated_manifest()
        self.assertEqual(data["total"], 45)
        self.assertEqual(len(data["samples"]), 45)
        uids = set()
        for item in data["samples"]:
            cw = int(item["cw_deg_to_upright"])
            pil = int(item["pil_ccw_deg_to_upright"])
            self.assertIn(cw, CW_DEGREES)
            self.assertEqual(pil, cw_to_pil_ccw(cw))
            uids.add(item["uid"])
        self.assertEqual(len(uids), 45)

    def test_no_full_page_ltr_and_paired_4rot_order(self) -> None:
        rng = np.random.default_rng(123)
        domains = set()
        for _ in range(200):
            cfg, _, _ = sample_orient_synth_config(rng)
            domains.add(cfg.domain)
        self.assertFalse(domains & {"multiscript", "math_notes", "exotic_scripts", "casia_online", "asemic"})
        self.assertIn("hebrew_hand", domains)

        # Verify paired_4rot yields exact (0, 180, 90, 270) per generated page so batch_size<=4 works cleanly
        ds = OrientHebSynthDataset(glance_size=256, detail_size=256, base_seed=7, paired_4rot=True)
        it = iter(ds)
        first4 = [next(it) for _ in range(4)]
        self.assertEqual(tuple(x["rot_cw_deg"] for x in first4), PAIRED_4ROT_ORDER)
        # First pair (0°, 180°) and second pair (90°, 270°) are exact opposite rotations of the same page
        self.assertTrue(
            torch.allclose(
                apply_cw_rotation_tensor(first4[1]["glance_rgb"], 2),
                first4[0]["glance_rgb"],
                atol=1e-4,
            )
        )

    def test_no_curl_rot90_label_corruption_and_v1_compat(self) -> None:
        from document_synth.synth import _warp_curl_and_perspective

        rng = np.random.default_rng(77)
        for _ in range(100):
            cfg, _, _ = sample_orient_synth_config(rng)
            self.assertFalse(cfg.allow_curl_rot90)

        # Verify _warp_curl_and_perspective(..., curl_mode="strong", allow_rot90=False) never injects ±90° rotation
        H, W = 64, 64
        R = np.ones((H, W, 3), dtype=np.float32)
        a = np.zeros((H, W), dtype=np.float32)
        d = np.zeros((H, W), dtype=np.float32)
        for s in range(60):
            _, _, _, _, wp = _warp_curl_and_perspective(
                np.random.default_rng(s), R, a, d, "strong", return_warp_params=True, allow_rot90=False
            )
            self.assertLessEqual(abs(float(wp["deg"])), 21.0)

        # Verify v1/v2 checkpoints (without newer v3 keys) still deserialize cleanly
        v1_cfg = OrientHebConfig.from_dict({"glance_size": 768, "crop_size": 192})
        self.assertFalse(v1_cfg.balanced_fusion)
        self.assertFalse(v1_cfg.detail_only_orient)
        self.assertFalse(v1_cfg.multiscale_crops)
        v2_cfg = OrientHebConfig.from_dict({"glance_size": 768, "crop_size": 192, "balanced_fusion": True})
        self.assertTrue(v2_cfg.balanced_fusion)
        self.assertFalse(v2_cfg.detail_only_orient)
        self.assertFalse(v2_cfg.multiscale_crops)
        v3_cfg = OrientHebConfig.from_dict({
            "glance_size": 768,
            "crop_size": 192,
            "balanced_fusion": True,
            "detail_only_orient": True,
            "multiscale_crops": True,
        })
        self.assertTrue(v3_cfg.detail_only_orient)
        self.assertTrue(v3_cfg.multiscale_crops)
        self.assertEqual(v3_cfg.detail_backbone_name, "convnextv2_atto")
        self.assertFalse(v3_cfg.use_detail_s3)
        self.assertFalse(v3_cfg.use_char_aux)
        self.assertFalse(v3_cfg.scale_group_dropout)

    def test_v4_nano_s3_char_aux_and_scale_dropout(self) -> None:
        from document_synth.synth import SYNTH_CHAR_VOCAB
        from orient_heb.model import HEBREW_CHAR_VOCAB, extract_crop_char_targets

        self.assertEqual(HEBREW_CHAR_VOCAB, SYNTH_CHAR_VOCAB)
        self.assertEqual(len(HEBREW_CHAR_VOCAB), 37)
        for ch in "ךםןףץ0123456789":
            self.assertIn(ch, HEBREW_CHAR_VOCAB)

        # Verify exact spatial per-crop character target extraction
        cmap = torch.zeros(1, 37, 64, 64, dtype=torch.uint8)
        cmap[0, 0, 10, 10] = 1   # top-left (x ~ 0.16, y ~ 0.16)
        cmap[0, 20, 54, 54] = 1  # bottom-right (x ~ 0.85, y ~ 0.85)
        centers = torch.tensor([[[0.16, 0.16], [0.85, 0.85]]], dtype=torch.float32)
        radii = torch.tensor([[0.10, 0.10]], dtype=torch.float32)
        tgt = extract_crop_char_targets(cmap, centers, radii)
        self.assertEqual(float(tgt[0, 0, 0].item()), 1.0)
        self.assertEqual(float(tgt[0, 0, 20].item()), 0.0)
        self.assertEqual(float(tgt[0, 1, 20].item()), 1.0)
        self.assertEqual(float(tgt[0, 1, 0].item()), 0.0)

        cfg = OrientHebConfig(
            glance_size=256,
            crop_size=96,
            backbone_name="convnextv2_atto",
            detail_backbone_name="convnextv2_nano",
            detail_only_orient=True,
            multiscale_crops=True,
            use_detail_s3=True,
            use_char_aux=True,
            scale_group_dropout=True,
        )
        model = OrientHebModel(cfg, pretrained_backbone=False).train()
        self.assertIsNotNone(model.char_head)
        x = torch.rand(2, 3, 256, 256)
        x_hi = torch.rand(2, 3, 384, 384)
        a_gt = (torch.rand(2, 1, 128, 128) > 0.85).float()
        d_gt = (torch.rand(2, 1, 128, 128) > 0.90).float()
        cm = (torch.rand(2, 37, 64, 64) > 0.98).to(dtype=torch.uint8)
        y = torch.tensor([0, 2], dtype=torch.long)

        out = model(x, x_hi, return_crops=True, return_aux=True)
        self.assertEqual(tuple(out["char_logits"].shape), (2, 12, 37))
        self.assertIn("mac_logits", out)
        self.assertIn("med_logits", out)
        self.assertIn("fine_logits", out)

        losses = compute_orient_heb_loss(out, y, a_gt, d_gt, char_map_gt=cm)
        self.assertGreater(float(losses["char_loss"].item()), 0.0)
        self.assertGreater(float(losses["scale_loss"].item()), 0.0)
        losses["loss"].backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"v4 parameter {name} received no gradient")
                self.assertTrue(torch.isfinite(p.grad).all(), f"v4 parameter {name} has non-finite grad")

    def test_v3_localizer_multiscale_pyramid_and_grad_flow(self) -> None:
        cfg = OrientHebConfig(
            glance_size=256,
            crop_size=96,
            detail_backbone_name="convnextv2_atto",
            detail_only_orient=True,
            multiscale_crops=True,
            use_detail_s3=False,
            use_char_aux=False,
            scale_group_dropout=False,
        )
        model = OrientHebModel(cfg, pretrained_backbone=False).train()
        self.assertIsNone(model.margin_enc)
        self.assertIsNone(model.fusion)
        self.assertEqual(model.crop_sampler.num_crops, 12)

        x = torch.rand(2, 3, 256, 256)
        x_hi = torch.rand(2, 3, 384, 384)
        a_gt = (torch.rand(2, 1, 128, 128) > 0.85).float()
        d_gt = (torch.rand(2, 1, 128, 128) > 0.90).float()
        y = torch.tensor([0, 2], dtype=torch.long)

        out = model(x, x_hi, return_crops=True)
        self.assertEqual(tuple(out["crops4"].shape), (2, 12, 7, 96, 96))
        self.assertIs(out["logits"], out["detail_logits"])
        # Macro crops (0, 1) must be wider than Fine crops (6..10)
        self.assertGreater(float(out["crop_radii"][0, 1].item()), float(out["crop_radii"][0, 6].item()))
        self.assertTrue(torch.isfinite(out["crops4"]).all())

        losses = compute_orient_heb_loss(out, y, a_gt, d_gt)
        losses["loss"].backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"v3 parameter {name} received no gradient")
                self.assertTrue(torch.isfinite(p.grad).all(), f"v3 parameter {name} has non-finite grad")

        # Verify predict_pil(tta_mode="detail") returns exact uniform 4-way equivariant d_tta
        model.eval()
        im = _make_asymmetric_arrow_image(256)
        res = model.predict_pil(im, detail_max_side=384, tta_mode="detail")
        self.assertEqual(res["probs"], res["detail_probs"])
        self.assertEqual(res["tta_used"], "detail")

    def test_orient_heb_model_has_no_heavy_repo_imports(self) -> None:
        tree = ast.parse((ROOT / "orient_heb" / "model.py").read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        self.assertFalse(mods & {"document_synth", "ink_sep", "orli_ft", "workbench"})


if __name__ == "__main__":
    unittest.main()
