"""Unit and parity tests for standalone Kraken-free ORLI finetuning package."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch

from ink_sep.synth import REAL_PAGE, SynthConfig, generate_full_page
from orli_ft.data import (
    build_orli_val_samples,
    collate_orli_batch,
    encode_baselines_to_targets,
)
from orli_ft.model import (
    DEFAULT_PRETRAINED_PATH,
    OrliModel,
    compute_orli_loss,
    pick_device,
)


class TestOrliSynthBaselines(unittest.TestCase):
    def test_english_vocabulary_has_400_unique_words(self):
        import re
        from document_synth.synth import LATIN_WORDS, _BASE_LATIN_WORDS

        self.assertEqual(len(LATIN_WORDS), 400)
        self.assertEqual(len(set(LATIN_WORDS)), 400)
        self.assertTrue(set(_BASE_LATIN_WORDS).issubset(LATIN_WORDS))
        self.assertTrue(all(re.fullmatch(r"[a-z]+", w) for w in LATIN_WORDS))

    def test_hebrew_vocabulary_has_2000_unique_words(self):
        import re
        from document_synth.synth import HEBREW_WORDS, _BASE_HEBREW_WORDS

        self.assertEqual(len(HEBREW_WORDS), 2000)
        self.assertEqual(len(set(HEBREW_WORDS)), 2000)
        self.assertTrue(set(_BASE_HEBREW_WORDS).issubset(HEBREW_WORDS))
        self.assertTrue(all(re.fullmatch(r"[\u05d0-\u05ea]+", w) for w in HEBREW_WORDS))

    def setUp(self) -> None:
        # These regression fixtures describe specific historical seeded pages.
        # Keep their vocabulary fixed even as the training word pool grows.
        if self._testMethodName in {
            "test_seed_103_bottom_right_line_not_split_by_keep_mask_graze",
            "test_seed_91425_continuous_lines_across_center_fold_stay_unsplit",
            "test_heb_printed_scan_bottom_line_not_fragmented",
            "test_layout_continuations_are_separate_ink_backed_targets",
        }:
            from unittest.mock import patch
            from document_synth.synth import _BASE_HEBREW_WORDS
            self.enterContext(patch("document_synth.synth.HEBREW_WORDS", _BASE_HEBREW_WORDS))
        from document_synth.synth import DATA_DIR, HEBREW_ZIP
        from ink_sep.math_render import MATH_FONT_DIR
        from ink_sep.synth import EXOTIC_FONT_DIR
        from ink_sep.test_synth import _require_asset_manifest

        name = self._testMethodName
        if name == "test_pure_negative_has_zero_baselines":
            return
        if name in {
            "test_seed_52212_bottom_lines_not_split_by_tilted_page_edge",
            "test_seed_1813_asymmetric_spread_has_no_sliced_orphan_stub",
            "test_val_suite_covers_hebrew_and_other_scripts",
        }:
            _require_asset_manifest(self, EXOTIC_FONT_DIR)
            if name != "test_val_suite_covers_hebrew_and_other_scripts":
                return
        if name == "test_val_suite_covers_hebrew_and_other_scripts":
            _require_asset_manifest(self, MATH_FONT_DIR)
            if not list(DATA_DIR.glob("1241-P*.wptt")):
                self.skipTest("Local CASIA WPTT samples are not installed")
        if not HEBREW_ZIP.is_file():
            self.skipTest("Hebrew font archive is not installed")

    def test_hebrew_spread_rtl_reading_order(self) -> None:
        cfg = SynthConfig(
            seed=103,
            domain="hebrew_hand",
            composition="two_page_spread",
            curl="off",
            page_3d="off",
            ruling="ruled",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        self.assertEqual(res["reading_direction"], "rtl")
        bls = res["baselines_px"]
        self.assertGreaterEqual(len(bls), 10)
        mid_x = res["raster"].width * 0.5
        # Seed 103 has a twin-wire binding. No line may bridge its two pages.
        for line in bls:
            self.assertTrue(max(x for x, _ in line) < mid_x or min(x for x, _ in line) > mid_x)
        # On an RTL two-page spread, right-page lines must appear before left-page lines
        sides = [("R" if (sum(p[0] for p in bl) / len(bl)) >= mid_x else "L") for bl in bls]
        if "R" in sides and "L" in sides:
            last_r = max(i for i, s in enumerate(sides) if s == "R")
            first_l = min(i for i, s in enumerate(sides) if s == "L")
            self.assertLess(last_r, first_l, f"Expected all right-page lines before left-page lines, got {sides}")
        # Each baseline must have 16 points oriented L->R canonically
        for bl in bls:
            self.assertEqual(len(bl), 16)
            self.assertLessEqual(bl[0][0], bl[-1][0] + 1e-3)

    def test_seed_103_bottom_right_line_not_split_by_keep_mask_graze(self) -> None:
        cfg = SynthConfig(
            seed=103,
            size=512,
            domain="hebrew_hand",
            composition="two_page_spread",
            curl="mild",
            page_3d="off",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        bls = res["baselines_px"]
        self.assertEqual(len(bls), 12)
        # Every line on both pages must span the full half-page width (no tiny split stubs)
        for bl in bls:
            self.assertGreater(bl[-1][0] - bl[0][0], 320.0)

    def test_seed_52212_bottom_lines_not_split_by_tilted_page_edge(self) -> None:
        cfg = SynthConfig(
            seed=52212,
            size=512,
            domain="exotic_scripts",
            composition="two_page_spread",
            curl="mild",
            page_3d="off",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        bls = res["baselines_px"]
        self.assertEqual(len(bls), 14)
        for bl in bls:
            self.assertGreater(bl[-1][0] - bl[0][0], 350.0)

    def test_seed_1813_asymmetric_spread_has_no_sliced_orphan_stub(self) -> None:
        cfg = SynthConfig(
            seed=1813,
            size=512,
            domain="exotic_scripts",
            composition="two_page_spread",
            curl="mild",
            page_3d="off",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        bls = res["baselines_px"]
        self.assertEqual(len(bls), 38)
        for bl in bls:
            self.assertGreater(bl[-1][0] - bl[0][0], 320.0)

    def test_edge_clutter_cannot_put_a_binding_through_text(self):
        import numpy as np
        from document_synth.synth import _apply_binder_and_stacked_edges

        # Seed 3 used to draw a second, unlabelled spiral down the middle.
        alpha = np.zeros((160, 320), dtype=np.float32)
        paper = np.ones((*alpha.shape, 3), dtype=np.float32)
        page, _, _ = _apply_binder_and_stacked_edges(
            np.random.default_rng(3), paper, alpha, alpha.copy()
        )
        self.assertTrue((page[50:110, 140:180] > 0.95).all())

    def test_two_page_spread_always_clears_center_gutter_and_preserves_rtl_order(self) -> None:
        # Both crease-only spreads (seeds 8104 and 91425) must clear a center gutter so lines never
        # bridge across the spine and RTL reading order always places right-page lines before left-page lines.
        for seed in (8104, 91425):
            cfg = SynthConfig(
                seed=seed,
                size=512,
                domain="hebrew_hand",
                composition="two_page_spread",
                ruling="ruled",
                stroke_scale="fine",
                curl="mild",
                page_3d="off",
                return_baselines=True,
            )
            res = generate_full_page(cfg)
            bls = res["baselines_px"]
            self.assertGreaterEqual(len(bls), 10, f"seed {seed} should have >=10 lines")
            mid_x = res["raster"].width * 0.5
            spanning = [bl for bl in bls if bl[0][0] < mid_x - 40 and bl[-1][0] > mid_x + 40]
            self.assertEqual(len(spanning), 0, f"seed {seed} had spine-crossing lines")
            sides = [("R" if (sum(p[0] for p in bl) / len(bl)) >= mid_x else "L") for bl in bls]
            if "R" in sides and "L" in sides:
                self.assertLess(max(i for i, s in enumerate(sides) if s == "R"), min(i for i, s in enumerate(sides) if s == "L"))

    def test_calibrated_heavy_bleed_relative_contrast_and_nonuniformity(self) -> None:
        import numpy as np
        from document_synth.synth import _render_heavy_bleed_layer

        H, W = 384, 512
        R_base = np.full((H, W, 3), 0.78, dtype=np.float32)
        line_ys = [40.0 + k * 36.0 for k in range(8)]
        # Pure-negative heavy bleed stays well below crisp faint foreground contrast
        rng_neg = np.random.default_rng(7303)
        abs_neg, dist_neg = _render_heavy_bleed_layer(
            rng_neg, H, W, line_ys, 36.0, 2.0, "fine", "pure_negative", R_base,
            fg_contrast=0.55, is_pure_negative=True,
        )
        self.assertGreater(float(dist_neg.mean()), 0.01)
        R_neg = R_base * np.exp(-abs_neg)
        diff_neg = np.power(R_base, 1.0 / 2.2) - np.power(R_neg, 1.0 / 2.2)
        c_neg = np.max(diff_neg, axis=-1)[dist_neg > 0.5]
        self.assertLess(float(np.median(c_neg)), 0.16)
        # Non-uniform paper soak must create meaningful spatial contrast variance
        self.assertGreater(float(np.std(c_neg) / max(1e-4, np.mean(c_neg))), 0.15)

        # Faint foreground + heavy bleed scales strictly relative to fg_contrast (no 0.32 floor)
        rng_faint = np.random.default_rng(7305)
        abs_f, dist_f = _render_heavy_bleed_layer(
            rng_faint, H, W, line_ys, 36.0, 2.0, "fine", "hebrew_hand", R_base,
            fg_contrast=0.18, is_pure_negative=False,
        )
        R_f = R_base * np.exp(-abs_f)
        diff_f = np.power(R_base, 1.0 / 2.2) - np.power(R_f, 1.0 / 2.2)
        c_f = np.max(diff_f, axis=-1)[dist_f > 0.5]
        self.assertLess(float(np.median(c_f)), 0.10)

        # Dark-ink pages (fg_contrast >= 0.34) produce crisp, realistic spiral-notebook verso bleed
        # with clearly visible contrast (24-44% of fg) and sharp edges (not exclusively blurry mush).
        sharpnesses = []
        for s in range(7400, 7410):
            rng_d = np.random.default_rng(s)
            abs_d, dist_d = _render_heavy_bleed_layer(
                rng_d, H, W, line_ys, 36.0, 2.0, "fine", "hebrew_hand", R_base,
                fg_contrast=0.48, is_pure_negative=False,
            )
            R_d = R_base * np.exp(-abs_d)
            lum_d = 0.299 * R_d[..., 0] + 0.587 * R_d[..., 1] + 0.114 * R_d[..., 2]
            gy, gx = np.gradient(lum_d)
            c_d = np.max(np.power(R_base, 1.0 / 2.2) - np.power(R_d, 1.0 / 2.2), axis=-1)
            m = dist_d > 0.5
            if m.sum() > 50:
                c95 = float(np.percentile(c_d[m], 95))
                g95 = float(np.percentile(np.hypot(gx, gy)[m], 95))
                sharpnesses.append(g95 / max(c95, 1e-4))
        self.assertGreater(max(sharpnesses), 0.35)

    def test_heb_printed_scan_bottom_line_not_fragmented(self) -> None:
        from orli_ft.data import VAL_ORLI_SPECS

        spec = next(s for s in VAL_ORLI_SPECS if s["id"] == "heb_printed_scan")
        res = generate_full_page(SynthConfig(**spec["cfg"]))
        self.assertEqual(len(res["baselines_px"]), 21)
        for bl in res["baselines_px"]:
            self.assertGreater(bl[-1][0] - bl[0][0], 500.0)

    def test_pure_negative_has_zero_baselines(self) -> None:
        cfg = SynthConfig(
            seed=106,
            domain="pure_negative",
            composition="page_on_surround",
            page_3d="flat_tilted",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        self.assertEqual(res["baselines_px"], [])
        self.assertEqual(res["baselines_norm"], [])
        targets = encode_baselines_to_targets(res["baselines_norm"])
        # Only [BOS, EOS]
        self.assertEqual(targets["tokens"].shape, (2, 4))
        self.assertEqual(int(targets["tokens"][0].argmax()), 1)
        self.assertEqual(int(targets["tokens"][1].argmax()), 2)

    def test_val_suite_covers_hebrew_and_other_scripts(self) -> None:
        vals = build_orli_val_samples(image_size=(640, 480))
        groups = [s["group"] for s in vals]
        self.assertEqual(groups.count("hebrew"), 6)
        self.assertEqual(groups.count("other"), 5)
        self.assertEqual(groups.count("pure_neg"), 1)
        # Ensure Latin, Cyrillic, CASIA, Exotic, Math are represented in "other"
        other_srcs = " ".join(s["source"] for s in vals if s["group"] == "other")
        self.assertIn("latin:", other_srcs)
        self.assertIn("cyrillic:", other_srcs)
        self.assertIn("casia", other_srcs)
        self.assertIn("exotic:", other_srcs)
        self.assertIn("math_", other_srcs)

    def test_layout_continuations_are_separate_ink_backed_targets(self):
        from orli_ft.data import build_layout_val_samples

        samples = build_layout_val_samples(image_size=(640, 480))
        for sample in samples:
            lines = torch.tensor(sample["baselines_px"])
            self.assertGreaterEqual(len(lines), 2)
            self.assertEqual(len(lines), len(sample["tokens"]) - 2)
            self.assertTrue(torch.all(lines[:, :, 1].mean(1).diff() > 0))
        for sample in samples[:2]:
            # Last four rows follow the long/short pair. Check both RTL and LTR.
            lines = torch.tensor(sample["baselines_norm"])
            pair = lines[-6:-4]
            x = pair[:, :, 0]
            widths = x.amax(1) - x.amin(1)
            self.assertLess(widths[1], widths[0] * 0.75)
            edges = x.amax(1) if sample["reading_direction"] == "rtl" else x.amin(1)
            self.assertLess(abs(edges.diff().item()), 0.04)
            mask = sample["ink_alpha"][0]
            h, w = mask.shape
            for line in pair:
                y = round(float(line[:, 1].mean()) * h)
                left, right = round(float(line[:, 0].min()) * w), round(float(line[:, 0].max()) * w)
                self.assertGreater(float(mask[y-6:y+2, left:right].max()), 0.2)

    def test_list_marker_gap_and_words_share_one_baseline(self):
        import numpy as np
        from orli_ft.data import _jitter_layout

        for seed, domain, layout, prose, first in [
            (9400, "hebrew_hand", "prose_list", 2, "(1)"),
            (9408, "multiscript", "prose_list", 4, "-"),
            (9411, "multiscript", "list", 0, "*"),
        ]:
            page = generate_full_page(SynthConfig(
                seed=seed, domain=domain, layout=layout, composition="full_dense",
                stroke_scale="medium", ruling="ruled", page_3d="off", curl="off",
                texture_split="holdout", return_baselines=True,
            ))
            markers = page["resolved"]["list_markers"]
            self.assertEqual(markers[0], first)
            lines = _jitter_layout(page, np.random.default_rng(seed))
            self.assertEqual(len(lines), prose + len(markers))
            mask = page["alpha_gt"]
            h, w = mask.shape
            self.assertEqual(page["raster"].size, (w, h))
            for line in lines[prose:]:
                xy = np.asarray(line) * [w, h]
                rtl = page["reading_direction"] == "rtl"
                x, y = np.rint(xy[xy[:, 0].argmax() if rtl else xy[:, 0].argmin()]).astype(int)
                strip = mask[y-20:y+6, x-90:x+3][:, ::-1] if rtl else mask[y-20:y+6, x-2:x+91]
                self.assertGreater(strip[:, :20].max(), 0.15)
                self.assertGreater(strip[:, 50:].max(), 0.15)
                self.assertTrue((strip[:, 25:50].max(axis=0) < 0.1).any())

    def test_marginalia_generation_and_val_suite(self) -> None:
        from orli_ft.data import build_orli_marginalia_val_samples

        # Verify marginalia='on' produces valid Hebrew RTL baselines including short/auxiliary lines
        cfg = SynthConfig(
            seed=7102,
            size=512,
            domain="hebrew_hand",
            composition="two_page_spread",
            ruling="ruled",
            stroke_scale="fine",
            curl="mild",
            page_3d="off",
            marginalia="on",
            return_baselines=True,
        )
        res = generate_full_page(cfg)
        self.assertEqual(res["resolved"]["marginalia"], "on")
        self.assertGreaterEqual(res["resolved"]["marginalia_count"], 1)
        self.assertEqual(res["reading_direction"], "rtl")
        bls = res["baselines_px"]
        self.assertGreaterEqual(len(bls), 10)
        # All baselines canonically L->R oriented, 16 points, non-degenerate
        for bl in bls:
            self.assertEqual(len(bl), 16)
            self.assertLessEqual(bl[0][0], bl[-1][0] + 1e-3)
            self.assertGreater(bl[-1][0] - bl[0][0], 11.0)
        # Verify the 3-page marginalia validation suite builds cleanly
        mvals = build_orli_marginalia_val_samples(image_size=(640, 480))
        self.assertEqual(len(mvals), 3)
        for s in mvals:
            self.assertEqual(s["group"], "marginalia")
            self.assertGreater(len(s["baselines_px"]), 4)

    def test_heavy_bleed_generation_and_val_suite(self) -> None:
        from orli_ft.data import build_orli_bleed_val_samples, sample_orli_synth_config

        bvals = build_orli_bleed_val_samples(image_size=(640, 480))
        self.assertEqual(len(bvals), 4)
        by_id = {s["id"]: s for s in bvals}
        self.assertIn("bleed_short_rtl_list", by_id)
        self.assertIn("bleed_sparse_note", by_id)
        self.assertIn("bleed_crisp_list_gaps", by_id)
        self.assertIn("bleed_pure_neg", by_id)
        # Short RTL list + same-row verso bleed must keep short foreground baselines (not extended full-width)
        short_bls = by_id["bleed_short_rtl_list"]["baselines_px"]
        self.assertGreaterEqual(len(short_bls), 6)
        short_widths = [bl[-1][0] - bl[0][0] for bl in short_bls]
        self.assertLess(float(sum(short_widths) / len(short_widths)), 350.0)
        # Crisp list+gaps bleed val page must have foreground baselines and non-empty ink alpha
        crisp_s = by_id["bleed_crisp_list_gaps"]
        self.assertGreaterEqual(len(crisp_s["baselines_px"]), 6)
        self.assertGreater(float(crisp_s["ink_alpha"].mean()), 0.005)
        # Pure-negative verso bleed page must have strictly 0 GT baselines
        self.assertEqual(len(by_id["bleed_pure_neg"]["baselines_px"]), 0)
        self.assertEqual(by_id["bleed_pure_neg"]["tokens"].shape, (2, 4))
        # Verify faint_ink_ratio does not silently cut heavy_bleed_ratio below requested budget
        import numpy as np
        rng = np.random.default_rng(1234)
        cfgs = [
            sample_orli_synth_config(rng, heavy_bleed_ratio=0.32, faint_ink_ratio=0.12, layout_ratio=0.24)
            for _ in range(400)
        ]
        non_dig = [c for c in cfgs if c.domain not in ("pure_negative", "digital_notes") and c.composition != "digital_screen"]
        heavy_frac = sum(1 for c in non_dig if c.bleed == "heavy") / float(len(non_dig))
        self.assertGreater(heavy_frac, 0.26)


class TestOrliModelAndTrainingStep(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_PRETRAINED_PATH.is_file(), "Published orli_base.safetensors not present")
    def test_pretrained_parity_and_mps_backward(self) -> None:
        dev = pick_device("auto")
        model = OrliModel.from_pretrained(DEFAULT_PRETRAINED_PATH, image_size=(1920, 1440), device=dev)
        # 1. Parity on real 0_p1.jpg
        if REAL_PAGE.is_file():
            im = Image.open(REAL_PAGE).convert("RGB")
            res = model.generate(im, max_lines=64, eval_dtype=torch.bfloat16)[0]
            self.assertTrue(res["eos_reached"])
            self.assertGreaterEqual(res["num_lines"], 24)
            self.assertLessEqual(res["num_lines"], 34)

        # 2. Forward + backward step including pure-negative and positive synthetic samples
        model.set_gradient_checkpointing(True)
        model.freeze_encoder(True)
        model.train(True)
        cfg = SynthConfig(seed=404, domain="hebrew_hand", composition="full_dense", curl="off", page_3d="off", return_baselines=True)
        page = generate_full_page(cfg)
        targets = encode_baselines_to_targets(page["baselines_norm"])
        from orli_ft.model import preprocess_image

        batch = collate_orli_batch(
            [
                {
                    "image": preprocess_image(page["raster"], (1920, 1440)),
                    "tokens": targets["tokens"],
                    "curves": targets["curves"],
                    "polylines": targets["polylines"],
                }
            ]
        )
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
            losses = compute_orli_loss(model, batch)
        self.assertTrue(torch.isfinite(losses["loss"]).item())
        losses["loss"].backward()
        grad_count = sum(1 for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_count, 50)
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item())

        # 3. Clean save & reload roundtrip without Kraken metadata
        with tempfile.TemporaryDirectory() as tmp:
            saved = model.save_pretrained(tmp, filename="test.safetensors")
            self.assertTrue(saved.is_file())
            self.assertTrue((Path(tmp) / "config.json").is_file())
            reloaded = OrliModel.from_pretrained(saved, device="cpu")
            self.assertEqual(reloaded.config.image_size, (1920, 1440))

    def test_ink_mask_head_upgrade_backward_and_viterbi(self) -> None:
        from orli_ft.data import preprocess_alpha_mask
        from orli_ft.model import compute_ink_mask_loss, preprocess_image
        from orli_ft.seam_polygon import extract_viterbi_polygons

        if not DEFAULT_PRETRAINED_PATH.is_file():
            self.skipTest(f"Pretrained weights missing at {DEFAULT_PRETRAINED_PATH}")

        dev = pick_device("auto")
        # 1. Load baseline-only checkpoint upgraded with enable_ink_mask=True (no weight mismatch!)
        model = OrliModel.from_pretrained(
            DEFAULT_PRETRAINED_PATH,
            image_size=(640, 480),
            enable_ink_mask=True,
            device=dev,
        )
        self.assertTrue(model.enable_ink_mask)
        self.assertIn("ink_mask_head", model.nn)

        # 2. Freeze 100% of baseline weights and run a Phase-1 mask-only forward/backward step
        model.freeze_baseline_for_mask_training(True)
        model.train(True)
        page = generate_full_page(
            SynthConfig(
                seed=7305,
                size=512,
                domain="hebrew_hand",
                composition="full_dense",
                ruling="ruled",
                bleed="heavy",
                curl="off",
                page_3d="off",
                return_baselines=True,
            )
        )
        img_t = preprocess_image(page["raster"], (640, 480)).unsqueeze(0).to(dev)
        alpha_gt = preprocess_alpha_mask(page["alpha_gt"], (320, 240)).unsqueeze(0).to(dev)

        use_bf16 = dev.type in ("mps", "cuda")
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model.forward_mask_only(img_t)
            self.assertEqual(tuple(logits.shape), (1, 1, 320, 240))
            ml = compute_ink_mask_loss(logits, alpha_gt)
        self.assertTrue(torch.isfinite(ml["mask_loss"]).item())
        ml["mask_loss"].backward()

        # Verify ONLY ink_mask_head received gradients; base ORLI weights stayed 100% frozen
        for k in ("encoder", "adapter", "decoder", "regressor"):
            for p in model.nn[k].parameters():
                self.assertIsNone(p.grad)
        mask_grads = [p.grad for p in model.nn["ink_mask_head"].parameters() if p.grad is not None]
        self.assertGreater(len(mask_grads), 10)
        for g in mask_grads:
            self.assertTrue(torch.isfinite(g).all().item())

        # 3. Single-pass generate(return_ink_mask=True) -> CC-aware Viterbi polygons
        gen = model.generate(page["raster"], max_lines=16, eval_dtype=torch.bfloat16 if use_bf16 else torch.float32, return_ink_mask=True)[0]
        self.assertIn("ink_alpha", gen)
        self.assertEqual(gen["ink_alpha"].shape, (320, 240))
        bls = page["baselines_px"]
        v_polys = extract_viterbi_polygons(bls, page["alpha_gt"], page["raster"].size)
        self.assertEqual(len(v_polys), len(bls))
        for vp in v_polys:
            self.assertEqual(len(vp["polygon_px"]), 80)

        # 3b. Regression: narrow tall Hebrew ascender (1.55*step) must not be clipped by smoothing or sparse rays
        import numpy as np

        W_t, H_t = 600, 400
        alpha_t = np.zeros((H_t, W_t), dtype=np.float32)
        # Line 0 at y=110 with words on left & right, word space in middle [240..360]
        alpha_t[80:110, 60:220] = 1.0
        alpha_t[80:110, 380:540] = 1.0
        # Line 1 at y=210 (step=100) with normal body + a narrow 6px tall ascender rising 105px (to y=105, above Line 0's y=110!)
        alpha_t[180:210, 60:540] = 1.0
        alpha_t[105:185, 297:303] = 1.0  # tall stem reaching into Line 0's word space
        # Line 2 at y=360 (double-spaced below line 1, step=100) with a 145px tall stem (to y=215)
        alpha_t[330:360, 60:540] = 1.0
        alpha_t[215:335, 300:306] = 1.0
        res_t = extract_viterbi_polygons(
            [[[50, 110], [550, 110]], [[50, 210], [550, 210]], [[50, 360], [550, 360]]],
            alpha_t,
            (W_t, H_t),
            line_steps_px=[100.0, 100.0, 100.0],
        )
        bot0 = np.array(res_t[0]["polygon_px"][40:][::-1])
        top1 = np.array(res_t[1]["polygon_px"][:40])
        top2 = np.array(res_t[2]["polygon_px"][:40])
        self.assertLessEqual(float(np.interp(300.0, top1[:, 0], top1[:, 1])), 106.0)
        self.assertLessEqual(float(np.interp(303.0, top2[:, 0], top2[:, 1])), 216.0)
        # Strict non-overlap: upper line's bottom edge must stay <= lower line's top edge even where seam arches above y0!
        xs_chk = np.linspace(60.0, 540.0, 49)
        self.assertLessEqual(
            float((np.interp(xs_chk, bot0[:, 0], bot0[:, 1]) - np.interp(xs_chk, top1[:, 0], top1[:, 1])).max()),
            1.5,
        )

        # 4. Clean save & reload roundtrip preserving enable_ink_mask=True
        with tempfile.TemporaryDirectory() as tmp:
            saved = model.save_pretrained(tmp, filename="mask_test.safetensors")
            reloaded = OrliModel.from_pretrained(saved, device="cpu")
            self.assertTrue(reloaded.enable_ink_mask)
            self.assertIn("ink_mask_head", reloaded.nn)

    def test_rlum9ch_warm_start_parity_and_deep_freeze_backward(self) -> None:
        from orli_ft.model import OrliConfig, RlumStem
        from orli_ft.train import build_optimizer

        torch.manual_seed(17)
        base_cfg = OrliConfig(model_variant="tiny", image_size=(320, 256), enable_ink_mask=False, encoder_input_mode="rgb")
        base_model = OrliModel(base_cfg, pretrained_backbone=False).eval()
        x = torch.randn(1, 3, 320, 256)
        with torch.no_grad():
            base_mem = base_model.forward_encoder_embeddings(x)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = base_model.save_pretrained(tmp, filename="base.safetensors")
            v4 = OrliModel.from_pretrained(
                ckpt,
                image_size=(320, 256),
                enable_ink_mask=True,
                encoder_input_mode="rlum9ch",
                device="cpu",
            ).eval()
            self.assertEqual(v4.encoder_input_mode, "rlum9ch")
            self.assertIsInstance(v4.nn["encoder"].stem_0, RlumStem)
            self.assertEqual(v4.stem_extra_weight_norm(), 0.0)

            # Exact Step-0 identity: encoder embeddings match 3-ch base bit-for-bit within float tolerance
            with torch.no_grad():
                v4_mem, v4_mask = v4.forward_encoder_and_mask(x, compute_mask=True)
            self.assertIsNotNone(v4_mask)
            self.assertEqual(tuple(v4_mask.shape), (1, 1, 160, 128))
            self.assertLess(float((v4_mem - base_mem).abs().max().item()), 1e-5)

            # Deep freeze: stem + stages_0 trainable with separate LRs; stages_1..3 frozen
            v4.set_gradient_checkpointing(True)
            opt = build_optimizer(
                v4,
                base_lr=3e-5,
                weight_decay=1e-4,
                freeze_encoder=True,
                encoder_freeze_mode="deep",
                encoder_lr_mult=0.25,
                stem_extra_lr_mult=3.0,
                reg_lr_mult=2.5,
                mask_lr_mult=10.0,
            )
            group_lrs = {g["name"]: g["lr_mult"] for g in opt.param_groups}
            self.assertAlmostEqual(group_lrs["stem_extra_decay"], 3.0)
            self.assertAlmostEqual(group_lrs["encoder_decay"], 0.25)
            self.assertAlmostEqual(group_lrs["ink_mask_head_decay"], 10.0)

            for stage_name in ("stages_1", "stages_2", "stages_3"):
                for p in getattr(v4.nn["encoder"], stage_name).parameters():
                    self.assertFalse(p.requires_grad)

            # Backward pass with detach_mask_neck=True populates finite non-zero grads on extra_conv + stages_0
            v4.train(True)
            for stage_name in ("stages_1", "stages_2", "stages_3"):
                self.assertFalse(getattr(v4.nn["encoder"], stage_name).training)
            self.assertTrue(v4.nn["encoder"].stages_0.training)

            targets = encode_baselines_to_targets([[[0.1, 0.3], [0.9, 0.3]], [[0.1, 0.6], [0.9, 0.6]]])
            batch = collate_orli_batch([{
                "image": x[0],
                "tokens": targets["tokens"],
                "curves": targets["curves"],
                "polylines": targets["polylines"],
                "ink_alpha": torch.zeros(1, 160, 128),
            }])
            opt.zero_grad(set_to_none=True)
            losses = compute_orli_loss(v4, batch, mask_loss_weight=0.5, detach_mask_neck=True)
            losses["loss"].backward()

            extra_grad = v4.nn["encoder"].stem_0.extra_conv.weight.grad
            rgb_grad = v4.nn["encoder"].stem_0.rgb_conv.weight.grad
            self.assertIsNotNone(extra_grad)
            self.assertIsNotNone(rgb_grad)
            self.assertTrue(torch.isfinite(extra_grad).all().item())
            self.assertGreater(float(extra_grad.norm().item()), 0.0)
            for stage_name in ("stages_1", "stages_2", "stages_3"):
                for p in getattr(v4.nn["encoder"], stage_name).parameters():
                    self.assertIsNone(p.grad)

            opt.step()
            self.assertGreater(v4.stem_extra_weight_norm() or 0.0, 0.0)

            # Save & reload auto-detects rlum9ch cleanly without passing encoder_input_mode
            saved_v4 = v4.save_pretrained(tmp, filename="v4.safetensors")
            reloaded = OrliModel.from_pretrained(saved_v4, device="cpu").eval()
            self.assertEqual(reloaded.encoder_input_mode, "rlum9ch")
            self.assertIsInstance(reloaded.nn["encoder"].stem_0, RlumStem)
            with torch.no_grad():
                m1 = v4.eval().forward_encoder_embeddings(x)
                m2 = reloaded.forward_encoder_embeddings(x)
            self.assertLess(float((m1 - m2).abs().max().item()), 1e-5)

    def test_v41_rlum_ms_mask_stem_halo_loss_and_augmentations(self) -> None:
        import numpy as np
        from orli_ft.data import _apply_corner_shadow, sample_orli_synth_config
        from orli_ft.model import OrliConfig, compute_ink_mask_loss

        torch.manual_seed(23)
        x = torch.randn(1, 3, 320, 256)
        legacy_cfg = OrliConfig(
            model_variant="tiny",
            image_size=(320, 256),
            enable_ink_mask=True,
            encoder_input_mode="rlum9ch",
            mask_stem_mode="legacy",
        )
        legacy_model = OrliModel(legacy_cfg, pretrained_backbone=False).eval()
        with torch.no_grad():
            legacy_mem = legacy_model.forward_encoder_embeddings(x)

        with tempfile.TemporaryDirectory() as tmp:
            legacy_ckpt = legacy_model.save_pretrained(tmp, filename="v4_legacy.safetensors")
            # 1. Upgrade legacy 32-ch mask checkpoint -> v4.1 rlum_ms 12->48 ch stem cleanly
            v41 = OrliModel.from_pretrained(
                legacy_ckpt,
                image_size=(320, 256),
                enable_ink_mask=True,
                encoder_input_mode="rlum9ch",
                mask_stem_mode="rlum_ms",
                device="cpu",
            ).eval()
            self.assertEqual(v41.config.mask_stem_mode, "rlum_ms")
            self.assertEqual(v41.nn["ink_mask_head"].detail_stem.in_channels, 12)
            self.assertEqual(v41.nn["ink_mask_head"].detail_stem.out_channels, 48)
            with torch.no_grad():
                v41_mem, v41_mask = v41.forward_encoder_and_mask(x, compute_mask=True)
            self.assertLess(float((v41_mem - legacy_mem).abs().max().item()), 1e-5)
            self.assertEqual(tuple(v41_mask.shape), (1, 1, 160, 128))

            # 2. Save & reload auto-detects rlum_ms without passing mask_stem_mode
            v41_ckpt = v41.save_pretrained(tmp, filename="v41.safetensors")
            reloaded = OrliModel.from_pretrained(v41_ckpt, device="cpu").eval()
            self.assertEqual(reloaded.config.mask_stem_mode, "rlum_ms")
            self.assertEqual(reloaded.nn["ink_mask_head"].detail_stem.in_channels, 12)

        # 3. Halo-protected distractor mask loss: distractor pixels inside 3x3 halo of ink do not spike hard-neg
        logits = torch.zeros(1, 1, 32, 32, requires_grad=True)
        alpha = torch.zeros(1, 1, 32, 32)
        alpha[:, :, 15:17, 10:22] = 0.25  # faint stroke
        dist_adjacent = torch.zeros(1, 1, 32, 32)
        dist_adjacent[:, :, 14:18, 10:22] = 1.0  # directly touching faint stroke -> protected by 3x3 halo
        dist_far = torch.zeros(1, 1, 32, 32)
        dist_far[:, :, 2:6, 2:28] = 1.0  # far away bleed/ruling -> strongly penalized
        ml_adj = compute_ink_mask_loss(logits, alpha, distractor_mask=dist_adjacent)
        ml_far = compute_ink_mask_loss(logits, alpha, distractor_mask=dist_far)
        self.assertTrue(torch.isfinite(ml_far["mask_loss"]).item())
        self.assertGreater(float(ml_far["mask_hard_neg"].item()), float(ml_adj["mask_hard_neg"].item()))
        ml_far["mask_loss"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

        # 4. Data rebalance & corner shadow augmentation
        rng = np.random.default_rng(77)
        for _ in range(12):
            cfg = sample_orli_synth_config(rng, pure_neg_ratio=0.0, faint_ink_ratio=1.0)
            if cfg.domain != "digital_notes" and cfg.composition != "digital_screen":
                self.assertIn(cfg.pen, ("faint_pencil", "graphite"))
                self.assertIn(cfg.bleed, ("off", "light"))
        bright = Image.fromarray(np.full((64, 64, 3), 220, dtype=np.uint8), mode="RGB")
        shadowed = _apply_corner_shadow(bright, np.random.default_rng(19))
        self.assertEqual(shadowed.size, bright.size)
        arr_s = np.asarray(shadowed, dtype=np.float32)
        self.assertLess(float(arr_s.min()), 160.0)
        self.assertGreater(float(arr_s.max()), 180.0)


        # 5. Pure-negative (0-line) cls_loss uses the >=16*B normalization floor so BOS->EOS
        # gradients at batch_size=1 are not amplified ~16-26x relative to multi-line pages.
        neg_t = encode_baselines_to_targets([])
        neg_batch = collate_orli_batch([{"image": x[0], **neg_t}])
        pos_t = encode_baselines_to_targets([[[0.1, 0.1 + 0.04 * i], [0.9, 0.1 + 0.04 * i]] for i in range(15)])
        pos_batch = collate_orli_batch([{"image": x[0], **pos_t}])
        with torch.no_grad():
            out_neg = compute_orli_loss(reloaded, neg_batch, mask_loss_weight=0.0)
            out_pos = compute_orli_loss(reloaded, pos_batch, mask_loss_weight=0.0)
        self.assertTrue(torch.isfinite(out_neg["cls_loss"]))
        # On a 1-target empty page floored to denom=16, cls_loss must be much smaller than an unfloored 1-target CE (~1.0+)
        self.assertLess(float(out_neg["cls_loss"].item()), 0.25)
        self.assertEqual(float(out_neg["curve_loss"].item()), 0.0)
        self.assertEqual(float(out_neg["anchor_loss"].item()), 0.0)
        self.assertGreater(float(out_pos["curve_loss"].item()), 0.0)


class TestOrliPipelinePackageAndServer(unittest.TestCase):
    def test_unlabeled_cutouts_align_package_and_http_server(self):
        import base64
        import io
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        import numpy as np
        from PIL import Image

        from orli_ft.model import OrliConfig, OrliModel
        from orli_ft.package import package_artifact
        from orli_ft.pipeline import (
            OrliPipeline,
            SCHEMA_ALIGNED,
            SCHEMA_CUTOUTS,
            build_unlabeled_cutouts_from_predictions,
            estimate_unlabeled_line_steps,
        )
        from orli_ft.server import create_server

        # 1. Verify standalone inference modules have zero ink_sep imports
        for mod_path in ("orli_ft/pipeline.py", "orli_ft/package.py", "orli_ft/server.py", "orli_ft/seam_polygon.py", "orli_ft/model.py"):
            src = Path(mod_path).read_text(encoding="utf-8")
            self.assertNotIn("from ink_sep", src, f"{mod_path} must not import ink_sep")
            self.assertNotIn("import ink_sep", src, f"{mod_path} must not import ink_sep")

        # 2. Verify unlabeled local line-step estimator discards big inter-paragraph gaps
        items = [
            {"x_min": 50.0, "x_max": 550.0, "y_med": 100.0},
            {"x_min": 50.0, "x_max": 550.0, "y_med": 160.0},
            {"x_min": 50.0, "x_max": 550.0, "y_med": 220.0},
            # Big 240px gap to second paragraph
            {"x_min": 50.0, "x_max": 550.0, "y_med": 460.0},
            {"x_min": 50.0, "x_max": 550.0, "y_med": 520.0},
        ]
        steps = estimate_unlabeled_line_steps(items, img_h=1000, global_step_px=60.0)
        for st in steps:
            self.assertAlmostEqual(st, 60.0, delta=2.0)

        # 3. Verify all 3 crop styles (dimmed, clean_white, raw_bbox) in build_unlabeled_cutouts_from_predictions
        im_syn = Image.new("RGB", (600, 400), (248, 246, 240))
        alpha_syn = np.zeros((200, 300), dtype=np.float32)
        alpha_syn[40:55, 30:270] = 1.0
        alpha_syn[90:105, 30:270] = 1.0
        bls_syn = [[[60.0, 110.0], [540.0, 110.0]], [[60.0, 210.0], [540.0, 210.0]]]
        for style in ("dimmed", "clean_white", "raw_bbox"):
            res = build_unlabeled_cutouts_from_predictions(
                im_syn,
                bls_syn,
                alpha_np=alpha_syn,
                poly_mode="auto",
                crop_style=style,
                include_crops=True,
                include_mask_previews=True,
                include_raw_preview=True,
            )
            self.assertEqual(res["schemaVersion"], SCHEMA_CUTOUTS)
            self.assertEqual(res["polygon_source"], "orli_mask_viterbi")
            self.assertEqual(res["n_lines"], 2)
            self.assertTrue(res["lines"][0]["crop_url"].startswith("data:image/jpeg;base64,"))
            self.assertIn("ink_mask", res["images"])

        # 4. Package a tiny pico+v6 (rlum9ch + rlum_ms) model into bf16 artifact, load via OrliPipeline, and test HTTP server + Bearer auth
        cfg = OrliConfig(
            model_variant="pico",
            image_size=(640, 480),
            max_predicted_lines=16,
            enable_ink_mask=True,
            encoder_input_mode="rlum9ch",
            mask_stem_mode="rlum_ms",
        )
        m = OrliModel(cfg, pretrained_backbone=False)
        with tempfile.TemporaryDirectory() as tmp:
            raw_ckpt = m.save_pretrained(Path(tmp) / "raw", filename="best.safetensors")
            art_dir = Path(tmp) / "artifact"
            manifest = package_artifact(raw_ckpt, art_dir, dtype="bf16", image_size=(640, 480))
            self.assertEqual(manifest["weight_dtype"], "bfloat16")
            self.assertEqual(manifest["encoder_input_mode"], "rlum9ch")
            self.assertEqual(manifest["mask_stem_mode"], "rlum_ms")
            self.assertGreater(manifest["rlum_extra_params"], 0)
            manifest_again = package_artifact(raw_ckpt, art_dir, dtype="bf16", image_size=(640, 480))
            self.assertEqual(manifest["weights_sha256"], manifest_again["weights_sha256"])
            self.assertTrue((art_dir / "model.safetensors").is_file())
            self.assertTrue((art_dir / "config.json").is_file())
            self.assertTrue((art_dir / "manifest.json").is_file())
            self.assertTrue((art_dir / "Dockerfile.infer").is_file())
            self.assertTrue((art_dir / "Dockerfile.infer.dockerignore").is_file())
            self.assertTrue((art_dir / "requirements-infer.txt").is_file())

            pipe = OrliPipeline(art_dir, device="cpu", precision="fp32", image_size=(640, 480), max_lines=4)
            self.assertTrue(pipe.has_ink_mask)
            w_ms = pipe.warmup()
            self.assertGreaterEqual(w_ms, 0.0)

            test_key = "orli_test_bearer_key_12345"
            srv = create_server(pipe, host="127.0.0.1", port=0, api_key=test_key)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # GET /health & /ready stay unauthenticated for Cloud Run probes
                for probe in ("/health", "/ready"):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{probe}") as r:
                        health = json.loads(r.read())
                    self.assertEqual(health["status"], "ok")
                    self.assertTrue(health["enable_ink_mask"])
                    self.assertEqual(health["encoder_input_mode"], "rlum9ch")
                    self.assertEqual(health["mask_stem_mode"], "rlum_ms")
                    self.assertTrue(health["auth_required"])

                # OPTIONS preflight stays unauthenticated
                req_opt = urllib.request.Request(f"http://127.0.0.1:{port}/v1/cutouts", method="OPTIONS")
                with urllib.request.urlopen(req_opt) as r:
                    self.assertEqual(r.status, 204)

                buf = io.BytesIO()
                im_syn.save(buf, format="JPEG", quality=85)
                img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                cutouts_payload = json.dumps({"image_base64": img_b64, "crop_style": "clean_white", "max_lines": 4}).encode("utf-8")

                # Missing / wrong / non-Bearer Authorization headers must return 401
                for bad_headers in (
                    {"Content-Type": "application/json"},
                    {"Content-Type": "application/json", "Authorization": "Bearer wrong-token"},
                    {"Content-Type": "application/json", "Authorization": f"Basic {test_key}"},
                ):
                    req_unauth = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/cutouts",
                        data=cutouts_payload,
                        headers=bad_headers,
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req_unauth)
                    self.assertEqual(ctx.exception.code, 401)
                    self.assertIn("Bearer", ctx.exception.headers.get("WWW-Authenticate", ""))

                auth_headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {test_key}",
                }

                # POST /v1/cutouts with valid Bearer token
                req_c = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/cutouts",
                    data=cutouts_payload,
                    headers=auth_headers,
                    method="POST",
                )
                with urllib.request.urlopen(req_c) as r:
                    out_c = json.loads(r.read())
                self.assertEqual(out_c["schemaVersion"], SCHEMA_CUTOUTS)
                self.assertIn("lines", out_c)
                self.assertTrue(out_c["has_ink_mask"])

                # POST /v1/align with valid Bearer token
                dummy_target = {
                    "schemaVersion": "sample-page/1.0",
                    "id": "test-page-1",
                    "page": {"type": "note", "widthMm": 148, "heightMm": 210},
                    "render": {"fontMm": 7.0, "lineStepMm": 10.0},
                    "regions": [
                        {
                            "id": "r1",
                            "order": 0,
                            "lines": [
                                {"id": "l1", "order": 0, "text": "שלום עולם", "baseline": [[10, 20], [90, 20]]},
                            ],
                        }
                    ],
                }
                req_a = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/align",
                    data=json.dumps({"image_base64": img_b64, "target_labels": dummy_target, "max_lines": 4}).encode("utf-8"),
                    headers=auth_headers,
                    method="POST",
                )
                with urllib.request.urlopen(req_a) as r:
                    out_a = json.loads(r.read())
                self.assertEqual(out_a["schemaVersion"], SCHEMA_ALIGNED)
                self.assertEqual(out_a["sample_id"], "test-page-1")
                self.assertIn("aligned_lines", out_a)

                # Chunked Transfer-Encoding request body with valid Bearer token
                import http.client
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    conn.putrequest("POST", "/v1/cutouts")
                    conn.putheader("Content-Type", "application/json")
                    conn.putheader("Authorization", f"Bearer {test_key}")
                    conn.putheader("Transfer-Encoding", "chunked")
                    conn.endheaders()
                    mid = len(cutouts_payload) // 2
                    for part in (cutouts_payload[:mid], cutouts_payload[mid:]):
                        conn.send(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                    conn.send(b"0\r\n\r\n")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    out_chunked = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(out_chunked["schemaVersion"], SCHEMA_CUTOUTS)
                finally:
                    conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_orient_heb_pre_stage_bundling_and_output_contract(self):
        import base64
        import io
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        import numpy as np
        from PIL import Image

        from orient_heb.model import OrientHebConfig, OrientHebModel, apply_cw_rotation_pil
        from orli_ft.model import OrliConfig, OrliModel
        from orli_ft.package import package_artifact
        from orli_ft.pipeline import (
            OrliPipeline,
            SCHEMA_ALIGNED,
            SCHEMA_CUTOUTS,
            apply_rotation,
            ccw_to_cw,
            cw_to_ccw,
        )
        from orli_ft.server import create_server

        # 1. Exact pixel-for-pixel parity between CW rotation and pipeline PIL CCW rotation
        im_asym = Image.new("RGB", (120, 80), (240, 240, 240))
        arr = np.array(im_asym)
        arr[0:20, 0:40] = [255, 0, 0]    # top-left red marker
        arr[60:80, 90:120] = [0, 0, 255]  # bottom-right blue marker
        im_asym = Image.fromarray(arr, mode="RGB")
        for cw in (0, 90, 180, 270):
            ccw = cw_to_ccw(cw)
            self.assertEqual(ccw_to_cw(ccw), cw)
            im_cw = apply_cw_rotation_pil(im_asym, cw)
            im_ccw = apply_rotation(im_asym, ccw)
            self.assertEqual(im_cw.size, im_ccw.size)
            self.assertTrue(np.array_equal(np.asarray(im_cw), np.asarray(im_ccw)))

        # 2. Bundle pico ORLI + lightweight v4 OrientHebModel into one artifact and verify auto-discovery + server outputs
        orli_cfg = OrliConfig(
            model_variant="pico",
            image_size=(320, 256),
            max_predicted_lines=8,
            enable_ink_mask=True,
            encoder_input_mode="rlum9ch",
            mask_stem_mode="rlum_ms",
        )
        orli_m = OrliModel(orli_cfg, pretrained_backbone=False)
        orient_cfg = OrientHebConfig(
            glance_size=256,
            crop_size=96,
            backbone_name="convnextv2_atto",
            detail_backbone_name="convnextv2_atto",
            detail_only_orient=True,
            multiscale_crops=True,
            use_detail_s3=True,
            use_char_aux=True,
            scale_group_dropout=True,
        )
        orient_m = OrientHebModel(orient_cfg, pretrained_backbone=False)

        with tempfile.TemporaryDirectory() as tmp:
            raw_orli = orli_m.save_pretrained(Path(tmp) / "raw_orli", filename="best.safetensors")
            raw_orient = orient_m.save_pretrained(Path(tmp) / "raw_orient")
            art_dir = Path(tmp) / "artifact"
            manifest = package_artifact(
                raw_orli,
                art_dir,
                dtype="bf16",
                image_size=(320, 256),
                orient_checkpoint=raw_orient,
                orient_artifact_id="orient-heb-test-v4",
                orient_tta_mode="off",
            )
            self.assertIn("orient_heb", manifest)
            self.assertEqual(manifest["orient_heb"]["artifact_id"], "orient-heb-test-v4")
            self.assertTrue((art_dir / "orient_heb" / "model.safetensors").is_file())
            self.assertTrue((art_dir / "orient_heb" / "config.json").is_file())

            # Auto-discovers bundled orient_heb/ without needing orient_checkpoint arg
            pipe = OrliPipeline(art_dir, device="cpu", precision="fp32", image_size=(320, 256), max_lines=4)
            self.assertTrue(pipe.has_orient_heb)
            self.assertEqual(pipe.orient_model_id, "orient-heb-test-v4")
            self.assertEqual(pipe.orient_tta_mode, "off")
            self.assertGreaterEqual(pipe.warmup(), 0.0)

            srv = create_server(pipe, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
                    health = json.loads(r.read())
                self.assertTrue(health["has_orient_heb"])
                self.assertEqual(health["orient_model_id"], "orient-heb-test-v4")

                im_rect = Image.new("RGB", (300, 200), (245, 245, 240))
                buf = io.BytesIO()
                im_rect.save(buf, format="JPEG", quality=85)
                img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                # Auto-orient cutouts
                req_c = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/cutouts",
                    data=json.dumps({"image_base64": img_b64, "max_lines": 4}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_c) as r:
                    out_c = json.loads(r.read())
                self.assertEqual(out_c["schemaVersion"], SCHEMA_CUTOUTS)
                self.assertIn("rot_cw_deg", out_c)
                self.assertIn("orientation", out_c)
                om = out_c["orientation"]
                self.assertEqual(om["source"], "orient_heb")
                self.assertEqual(om["rot_cw_deg"], out_c["rot_cw_deg"])
                self.assertEqual(om["rot_ccw_deg"], out_c["rot_deg"])
                self.assertEqual(om["rot_ccw_deg"], cw_to_ccw(om["rot_cw_deg"]))
                self.assertTrue(om["applied_to_output_coords"])
                self.assertEqual(om["input_size"], [300, 200])
                self.assertEqual(om["output_size"], out_c["image_size"])
                # Consumer rotating input clockwise by rot_cw_deg must match image_size!
                rot_consumer = apply_cw_rotation_pil(im_rect, out_c["rot_cw_deg"])
                self.assertEqual(list(rot_consumer.size), out_c["image_size"])
                self.assertIsNotNone(out_c["timing_ms"]["orient"])

                # Manual rot_cw_deg=90 override in /v1/align (300x200 rotated 90° CW -> 200x300, PIL CCW = 270)
                dummy_target = {
                    "schemaVersion": "sample-page/1.0",
                    "id": "orient-test-page",
                    "page": {"type": "note", "widthMm": 148, "heightMm": 210},
                    "render": {"fontMm": 7.0, "lineStepMm": 10.0},
                    "regions": [
                        {
                            "id": "r1",
                            "order": 0,
                            "lines": [{"id": "l1", "order": 0, "text": "שלום", "baseline": [[10, 20], [90, 20]]}],
                        }
                    ],
                }
                req_a = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/align",
                    data=json.dumps({
                        "image_base64": img_b64,
                        "target_labels": dummy_target,
                        "rot_cw_deg": 90,
                        "max_lines": 4,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_a) as r:
                    out_a = json.loads(r.read())
                self.assertEqual(out_a["schemaVersion"], SCHEMA_ALIGNED)
                self.assertEqual(out_a["rot_cw_deg"], 90)
                self.assertEqual(out_a["rot_deg"], 270)
                self.assertEqual(out_a["image_size"], [200, 300])
                self.assertEqual(out_a["orientation"]["source"], "manual")
                self.assertEqual(out_a["orientation"]["rot_cw_deg"], 90)
                self.assertEqual(out_a["orientation"]["rot_ccw_deg"], 270)

                # Conflicting rot_deg + rot_cw_deg must return HTTP 400
                req_bad = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/cutouts",
                    data=json.dumps({"image_base64": img_b64, "rot_deg": 90, "rot_cw_deg": 90}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_bad)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
