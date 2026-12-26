"""Unit tests for ink_sep synthetic generator and feedback storage."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from ink_sep.synth import CLUTTERS, DEGRADES, DOMAINS, EXOTIC_FONT_DIR, PENS, RULINGS, STROKE_SCALES, SynthConfig, _apply_printed_furniture, _exotic_font_catalog, _photo_surround, _render_surround_overlay, _system_font_catalog, _texture_paths, generate_full_page, generate_patch
from ink_sep.viewer import (
    build_sample_payload,
    delete_feedback_item,
    get_feedback_item,
    list_feedback,
    save_feedback,
)


def _require_asset_manifest(test: unittest.TestCase, directory: Path) -> list[dict]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    present = [entry["file"] for entry in manifest if (directory / entry["file"]).is_file()]
    if not present:
        test.skipTest(f"Local assets in {directory} are not installed")
    test.assertEqual(len(present), len(manifest), f"Incomplete asset pack in {directory}")
    return manifest


class SynthTests(unittest.TestCase):
    def test_real_baseline_and_wild_directory_are_discovered_without_duplicates(self):
        import document_synth.synth as synth

        with tempfile.TemporaryDirectory() as temp:
            wild = Path(temp)
            baseline = wild / "0_p1.jpg"
            extra = wild / "new_example.png"
            baseline.touch()
            extra.touch()
            (wild / "manifest.json").write_text(json.dumps({"samples": [
                {"id": "baseline", "filename": baseline.name},
            ]}), encoding="utf-8")
            with patch.object(synth, "REAL_PAGE", baseline):
                wild_samples = synth.list_in_the_wild_samples(wild)
                sources = synth.list_real_sources(wild)

            self.assertEqual([item["filename"] for item in wild_samples], [extra.name])
            self.assertEqual([item["filename"] for item in sources], [baseline.name, extra.name])
            self.assertEqual(sources[0]["id"], "0_p1")

    def test_photo_texture_split_and_determinism(self):
        from document_synth.synth import TEXTURE_DIR
        _require_asset_manifest(self, TEXTURE_DIR)
        train = set(_texture_paths("train"))
        holdout = set(_texture_paths("holdout"))
        self.assertTrue(train)
        self.assertTrue(holdout)
        self.assertFalse(train & holdout)
        self.assertEqual(_texture_paths("off"), [])
        first = _photo_surround(np.random.default_rng(321), 128, 96, "train")
        second = _photo_surround(np.random.default_rng(321), 128, 96, "train")
        self.assertEqual(first.shape, (128, 96, 3))
        self.assertTrue(np.array_equal(first, second))

    def test_photo_surround_preserves_page_and_distractor_masks(self):
        photo = np.full((96, 128, 3), 0.42, dtype=np.float32)
        called = False
        for seed in range(20):
            with patch("ink_sep.synth._photo_surround", return_value=photo) as mocked:
                page, surface, distractor = _render_surround_overlay(
                    np.random.default_rng(seed), 96, 128, style="woven_fabric",
                    page_box=(0.25, 0.25, 0.2, 0.2), texture_split="train",
                )
            if mocked.called:
                called = True
                original_page, _, original_distractor = _render_surround_overlay(
                    np.random.default_rng(seed), 96, 128, style="woven_fabric",
                    page_box=(0.25, 0.25, 0.2, 0.2), texture_split="off",
                )
                self.assertTrue(np.array_equal(page, original_page))
                self.assertTrue(np.array_equal(distractor, original_distractor))
                self.assertAlmostEqual(float(surface[0, 0, 0]), 0.42, delta=0.02)
                break
        self.assertTrue(called)

    def test_determinism_and_shapes(self):
        cfg = SynthConfig(
            seed=123,
            size=256,
            domain="hebrew_hand",
            pen="ballpoint",
            stroke_scale="fine",
            ruling="ruled_hanging",
            bleed="light",
            curl="mild",
            clutter="floral_desk",
            annotations="on",
            degrade="mild",
        )
        a = generate_patch(cfg)
        b = generate_patch(cfg)
        self.assertEqual(a["raster"].size, (256, 256))
        self.assertEqual(a["alpha_gt"].shape, (256, 256))
        self.assertEqual(a["skel_gt"].shape, (256, 256))
        self.assertEqual(a["distractor_gt"].shape, (256, 256))
        self.assertTrue(np.array_equal(np.asarray(a["raster"]), np.asarray(b["raster"])))
        self.assertTrue(np.allclose(a["alpha_gt"], b["alpha_gt"]))
        self.assertGreater(float(a["alpha_gt"].max()), 0.5)
        self.assertGreater(float(a["skel_gt"].max()), 0.5)
        self.assertGreater(float(a["distractor_gt"].max()), 0.5)

    def test_pure_negative_has_zero_ink(self):
        cfg = SynthConfig(
            seed=77,
            size=256,
            domain="pure_negative",
            ruling="ruled_hard",
            bleed="strong",
            curl="strong",
            clutter="all_clutter",
            degrade="heavy",
        )
        res = generate_patch(cfg)
        self.assertEqual(float(res["alpha_gt"].max()), 0.0)
        self.assertEqual(float(res["skel_gt"].max()), 0.0)
        self.assertGreater(float(res["distractor_gt"].mean()), 0.15)

    def test_all_domains_generate_cleanly(self):
        from ink_sep.math_render import MATH_FONT_DIR
        _require_asset_manifest(self, MATH_FONT_DIR)
        for i, domain in enumerate(DOMAINS):
            cfg = SynthConfig(seed=10 + i, size=256, domain=domain, degrade="off")
            res = generate_patch(cfg)
            self.assertEqual(res["raster"].size, (256, 256))
            self.assertGreaterEqual(float(res["alpha_gt"].min()), 0.0)
            self.assertLessEqual(float(res["alpha_gt"].max()), 1.0)
            if res["resolved"]["domain"] != "pure_negative":
                self.assertGreater(float(res["alpha_gt"].max()), 0.3, f"Empty ink for {domain}")

    def test_v2_augmentations_generate_cleanly(self):
        v2_configs = [
            SynthConfig(seed=301, size=256, domain="hebrew_hand", pen="faint_pencil", ruling="dense_grid", clutter="woven_fabric", degrade="mild"),
            SynthConfig(seed=302, size=256, domain="hebrew_hand", pen="ballpoint", ruling="printed_table", clutter="printed_furniture", annotations="on", degrade="mild"),
            SynthConfig(seed=303, size=256, domain="hebrew_hand", pen="ballpoint", ruling="index_card", clutter="binder_stacked", degrade="mild"),
            SynthConfig(seed=304, size=256, domain="digital_notes", pen="stylus", ruling="blank", clutter="ui_chrome", annotations="on", degrade="clean_digital"),
            SynthConfig(seed=305, size=256, domain="hebrew_hand", pen="graphite", ruling="shaded_bands", clutter="printed_furniture", degrade="mild"),
            SynthConfig(seed=306, size=256, domain="pure_negative", ruling="printed_table", clutter="all_clutter", degrade="heavy"),
            SynthConfig(seed=307, size=256, domain="hebrew_hand", pen="ballpoint", stroke_scale="micro", ruling="printed_table", clutter="binder_stacked", degrade="mild"),
            SynthConfig(seed=308, size=256, domain="hebrew_hand", pen="ballpoint", stroke_scale="micro", ruling="blank", clutter="floral_desk", degrade="mild"),
        ]
        for cfg in v2_configs:
            res = generate_patch(cfg)
            self.assertEqual(res["raster"].size, (256, 256))
            self.assertGreater(float(res["distractor_gt"].max()), 0.5)
            if cfg.domain == "pure_negative":
                self.assertEqual(float(res["alpha_gt"].max()), 0.0)
            else:
                self.assertGreater(float(res["alpha_gt"].max()), 0.3)
        self.assertIn("dense_grid", RULINGS)
        self.assertIn("printed_table", RULINGS)
        self.assertIn("woven_fabric", CLUTTERS)
        self.assertIn("faint_pencil", PENS)
        self.assertIn("clean_digital", DEGRADES)
        self.assertIn("crisp_scan", DEGRADES)
        crisp = generate_patch(
            SynthConfig(
                seed=399,
                size=256,
                domain="hebrew_all",
                stroke_scale="micro",
                ruling="ruled",
                degrade="crisp_scan",
                texture_split="off",
            )
        )
        self.assertEqual(crisp["resolved"]["degrade"], "crisp_scan")
        self.assertGreater(float(crisp["alpha_gt"].max()), 0.5)
        self.assertGreater(float(crisp["skel_gt"].max()), 0.5)

        # Verify no Georgian-only font leaks into cyrillic/greek/latin_serif (prevents .notdef tofu boxes)
        cat = _system_font_catalog()
        for bucket in ("latin_serif", "cyrillic", "greek"):
            for p in cat.get(bucket, []):
                self.assertNotIn("georgian", Path(p).name.lower())
        self.assertIn("micro", STROKE_SCALES)

    def test_legibility_floor_and_unbroken_skeleton(self):
        # Regression test for user feedback: faint_pencil / heavy degrade stay legible, and fine strokes keep solid alpha_gt + intact skel_gt
        hard_cfgs = [
            SynthConfig(seed=289917, size=256, domain="hebrew_hand", pen="faint_pencil", stroke_scale="medium", ruling="blank", curl="strong", degrade="mild"),
            SynthConfig(seed=3746, size=256, domain="hebrew_hand", pen="faint_pencil", stroke_scale="medium", ruling="ruled", curl="strong", degrade="heavy"),
            SynthConfig(seed=184059, size=256, domain="casia_online", pen="faint_pencil", stroke_scale="thick", ruling="grid", bleed="strong", curl="mild", degrade="heavy"),
            SynthConfig(seed=39393, size=256, domain="hebrew_hand", pen="ballpoint", stroke_scale="fine", ruling="index_card", bleed="strong", curl="mild", degrade="mild"),
        ]
        for cfg in hard_cfgs:
            res = generate_patch(cfg)
            a = res["alpha_gt"]
            s = res["skel_gt"]
            rgb = np.asarray(res["raster"], dtype=np.float32) / 255.0
            ink_m = a > 0.45
            bg_m = (a < 0.02) & (res["distractor_gt"] < 0.05)
            self.assertTrue(bool(ink_m.any()), f"No solid stroke cores for seed {cfg.seed}")
            self.assertTrue(bool(bg_m.any()), f"No clean paper pixels for seed {cfg.seed}")
            # Solid stroke core distribution: majority of visible ink > 0.30 (no hairline collapse!)
            sub30 = float(((a > 0.08) & (a <= 0.30)).sum() / max(1, (a > 0.08).sum()))
            self.assertLess(sub30, 0.50, f"Too many collapsed alpha pixels ({sub30:.2f}) for seed {cfg.seed}")
            # Skeleton should cover strokes continuously
            self.assertGreater(float((s > 0.30).mean()), 0.015, f"Sparse broken skeleton for seed {cfg.seed}")
            # Perceptual sRGB max-channel contrast between clean paper and stroke cores stays human-legible
            delta_srgb = float(np.max(np.median(rgb[bg_m], axis=0) - np.median(rgb[ink_m], axis=0)))
            self.assertGreater(delta_srgb, 0.10, f"Ink too faint/illegible ({delta_srgb:.3f}) for seed {cfg.seed}")

    def test_exotic_fonts_split_and_rendering(self):
        manifest = _require_asset_manifest(self, EXOTIC_FONT_DIR)
        train_fonts = _exotic_font_catalog("train")
        holdout_fonts = _exotic_font_catalog("holdout")
        self.assertGreaterEqual(len(train_fonts), 10)
        self.assertGreaterEqual(len(holdout_fonts), 4)
        # Disjoint scripts and files between train and holdout
        train_scripts = {e["script"] for e in train_fonts}
        holdout_scripts = {e["script"] for e in holdout_fonts}
        self.assertTrue(train_scripts.isdisjoint(holdout_scripts))
        train_files = {e["file"] for e in train_fonts}
        holdout_files = {e["file"] for e in holdout_fonts}
        self.assertTrue(train_files.isdisjoint(holdout_files))
        # Verify SHA-256 hashes match manifest
        for item in manifest:
            fp = EXOTIC_FONT_DIR / item["file"]
            self.assertTrue(fp.is_file(), f"Missing exotic font {item['file']}")
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), item["sha256"])

        # Both train and holdout exotic domains render clean non-empty ink & skeleton
        for split in ("train", "holdout"):
            allowed_files = train_files if split == "train" else holdout_files
            for seed in (701, 702, 703):
                res = generate_patch(
                    SynthConfig(
                        seed=seed,
                        size=256,
                        domain="exotic_scripts",
                        stroke_scale="medium",
                        degrade="crisp_scan",
                        texture_split="off",
                        exotic_split=split,
                    )
                )
                self.assertEqual(res["resolved"]["domain"], "exotic_scripts")
                src = res["resolved"]["source"]
                self.assertTrue(src.startswith("exotic:"), f"Unexpected source {src}")
                self.assertTrue(any(f in src for f in allowed_files), f"Font {src} leaked across {split} split")
                self.assertGreater(float(res["alpha_gt"].max()), 0.5)
                self.assertGreater(float(res["skel_gt"].max()), 0.5)

        # exotic_split="off" keeps mixed stream free of exotic_scripts
        for seed in range(800, 840):
            res = generate_patch(SynthConfig(seed=seed, size=256, domain="mixed", texture_split="off", exotic_split="off"))
            self.assertNotEqual(res["resolved"]["domain"], "exotic_scripts")

    def test_math_notes_generation_and_fonts(self):
        from ink_sep.math_render import MATH_FONT_DIR

        manifest = _require_asset_manifest(self, MATH_FONT_DIR)
        self.assertGreaterEqual(len(manifest), 10)
        for item in manifest:
            fp = MATH_FONT_DIR / item["file"]
            self.assertTrue(fp.is_file(), f"Missing math font {item['file']}")
            self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), item["sha256"])

        seen_modes = set()
        for seed in range(6100, 6125):
            ruling = "blank" if seed % 3 == 0 else ("grid" if seed % 3 == 1 else "ruled")
            res = generate_patch(
                SynthConfig(
                    seed=seed,
                    size=256,
                    domain="math_notes",
                    ruling=ruling,
                    stroke_scale="fine",
                    degrade="mild",
                    texture_split="off",
                )
            )
            self.assertEqual(res["resolved"]["domain"], "math_notes")
            src = res["resolved"]["source"]
            self.assertTrue(src.startswith("math_"), f"Unexpected math source {src}")
            seen_modes.add(src.split(":")[0])
            self.assertGreater(float(res["alpha_gt"].max()), 0.5)
            self.assertGreater(float(res["skel_gt"].max()), 0.5)
        self.assertTrue({"math_hand_en", "math_hand_hebrew", "math_typeset"}.issubset(seen_modes), f"Missing modes: {seen_modes}")

    def test_printed_furniture_handles_out_of_bounds_word_boxes(self):
        rng = np.random.default_rng(7)
        R = np.full((128, 128, 3), 0.8, dtype=np.float32)
        a = np.zeros((128, 128), dtype=np.float32)
        d = np.zeros((128, 128), dtype=np.float32)
        bad_boxes = [(-20, -15, 40, -5), (10, 130, 80, 145), (20, 20, 60, 20), (10, 10, 15, 30)]
        R_out, a_out, d_out = _apply_printed_furniture(rng, R, a, d, bad_boxes, pad=16, strong_mode=True)
        self.assertEqual(R_out.shape, (128, 128, 3))
        self.assertEqual(a_out.shape, (128, 128))
        self.assertEqual(d_out.shape, (128, 128))

    def test_option_a_printed_text_kept_and_media_removed(self):
        from ink_sep.math_render import MATH_FONT_DIR
        _require_asset_manifest(self, MATH_FONT_DIR)
        # With allow_text=True, printed headers / stamp words enter alpha_ink while rules/frames/QR enter distractor
        rng = np.random.default_rng(42)
        R = np.ones((288, 288, 3), dtype=np.float32) * 0.9
        a = np.zeros((288, 288), dtype=np.float32)
        d = np.zeros((288, 288), dtype=np.float32)
        _, a_yes, d_yes = _apply_printed_furniture(rng, R.copy(), a.copy(), d.copy(), [], pad=16, strong_mode=True, allow_text=True)
        self.assertGreater(float(a_yes.max()), 0.5, "Option A must keep printed header/stamp words in alpha_ink")
        self.assertGreater(float(d_yes.max()), 0.5, "Option A must keep non-text furniture media in distractor")

        # With allow_text=False (pure_negative), no printed text is added to alpha_ink
        rng2 = np.random.default_rng(42)
        _, a_no, d_no = _apply_printed_furniture(rng2, R.copy(), a.copy(), d.copy(), [], pad=16, strong_mode=True, allow_text=False)
        self.assertEqual(float(a_no.max()), 0.0, "pure_negative must keep alpha_ink strictly zero")
        self.assertGreater(float(d_no.max()), 0.5, "pure_negative still marks non-text media in distractor")

    def test_payload_and_feedback_roundtrip(self):
        cfg = SynthConfig(seed=202, size=256, domain="hebrew_hand", ruling="ruled_hard", clutter="floral_desk")
        payload = build_sample_payload(cfg)
        for key in ("raster", "alpha_overlay", "alpha_gray", "skel_overlay", "distractor_overlay"):
            self.assertTrue(payload[key].startswith("data:image/png;base64,"))

        with tempfile.TemporaryDirectory() as td:
            fb_dir = Path(td)
            rec = save_feedback(
                {
                    "config": payload["config"],
                    "general_remark": "Ruled line looks slightly too faint at left edge",
                    "boxes": [
                        {"x0": 20, "y0": 40, "x1": 120, "y1": 110, "tag": "Unrealistic", "remark": "Floral petals look repetitive"},
                    ],
                },
                feedback_dir=fb_dir,
            )
            sid = rec["id"]
            self.assertEqual(len(rec["boxes"]), 1)
            self.assertAlmostEqual(rec["boxes"][0]["x0_norm"], round(20 / 256, 4))
            for rel in rec["files"].values():
                self.assertTrue((fb_dir / rel).is_file(), f"Missing {rel}")

            items = list_feedback(fb_dir)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["id"], sid)
            loaded = get_feedback_item(sid, fb_dir)
            self.assertEqual(loaded["general_remark"], rec["general_remark"])

            self.assertTrue(delete_feedback_item(sid, fb_dir))
            self.assertEqual(list_feedback(fb_dir), [])
            self.assertFalse((fb_dir / "samples" / sid).exists())

    def test_v4_full_page_and_stratified_tile_slicing(self):
        from ink_sep.synth import generate_full_page, slice_page_tiles

        for i, comp in enumerate(("page_on_surround", "sparse_partial", "full_dense", "two_page_spread", "digital_screen")):
            cfg = SynthConfig(seed=5100 + i, size=256, domain="hebrew_hand", composition=comp)
            page = generate_full_page(cfg, page_w=512, page_h=640)
            self.assertEqual(page["raster"].size, (512, 640))
            self.assertEqual(page["alpha_gt"].shape, (640, 512))
            self.assertEqual(page["skel_gt"].shape, (640, 512))
            self.assertEqual(page["distractor_gt"].shape, (640, 512))
            tiles = slice_page_tiles(page, tile_size=256, n_tiles=6, seed=5100 + i)
            self.assertEqual(len(tiles), 6)
            for t in tiles:
                self.assertEqual(t["raster"].size, (256, 256))
                self.assertEqual(t["alpha_gt"].shape, (256, 256))
                self.assertEqual(t["skel_gt"].shape, (256, 256))
                self.assertEqual(t["distractor_gt"].shape, (256, 256))
                self.assertGreaterEqual(float(t["alpha_gt"].min()), 0.0)
                self.assertLessEqual(float(t["alpha_gt"].max()), 1.0)
                self.assertIn("crop_role", t["resolved"])

        # Direct generate_patch with full-page composition produces a valid tile
        tile = generate_patch(SynthConfig(seed=5201, size=256, domain="hebrew_hand", clutter="woven_fabric", composition="page_on_surround"))
        self.assertEqual(tile["raster"].size, (256, 256))
        self.assertEqual(tile["resolved"]["composition"], "page_on_surround")
        self.assertGreater(tile["resolved"]["distractor_coverage_pct"], 5.0)

    def test_stationery_cover_surround(self):
        from document_synth.synth import _BASE_HEBREW_WORDS
        # Preserve the historical seeded stationery fixtures.
        self.enterContext(patch("document_synth.synth.HEBREW_WORDS", _BASE_HEBREW_WORDS))
        # Patterned stationery cover produces high-frequency distractor surround with zero ink leakage outside page
        for seed in (7101, 7102, 7103, 7104):
            res = generate_patch(
                SynthConfig(
                    seed=seed,
                    size=256,
                    domain="hebrew_hand",
                    ruling="ruled_hanging",
                    clutter="stationery_cover",
                    degrade="mild",
                    texture_split="train",
                )
            )
            self.assertEqual(res["resolved"]["clutter"], "stationery_cover")
            self.assertGreater(res["resolved"]["distractor_coverage_pct"], 10.0)
            # Distractor region has strictly zero foreground ink GT
            dist_region = res["distractor_gt"] > 0.85
            self.assertTrue(bool(dist_region.any()))
            self.assertLessEqual(float(res["alpha_gt"][dist_region].max()), 0.08)

    def test_page_3d_geometries_determinism_and_backface_occlusion(self):
        # Determinism & valid masks across all 3D page geometry modes and background depths
        for idx, (mode, bg) in enumerate(
            [
                ("arch", "table"),
                ("unfolded_fold", "table_and_floor"),
                ("rolled_corner", "table"),
                ("crumpled_wave", "far_floor"),
                ("flat_tilted", "table_and_floor"),
                ("combo", "auto"),
            ]
        ):
            cfg = SynthConfig(
                seed=8800 + idx,
                size=256,
                domain="hebrew_hand",
                ruling="ruled",
                clutter="woven_fabric",
                degrade="mild",
                texture_split="off",
                page_3d=mode,
                bg_depth=bg,
            )
            a = generate_patch(cfg)
            b = generate_patch(cfg)
            self.assertEqual(a["resolved"]["page_3d"], mode)
            self.assertEqual(a["raster"].size, (256, 256))
            np.testing.assert_array_equal(np.asarray(a["raster"]), np.asarray(b["raster"]))
            np.testing.assert_allclose(a["alpha_gt"], b["alpha_gt"], atol=1e-6)
            self.assertGreater(float(a["alpha_gt"].max()), 0.5)
            # Distractor region (surround & rolled back-faces) never leaks foreground ink GT
            dist_high = a["distractor_gt"] > 0.85
            if dist_high.any():
                self.assertLessEqual(float(a["alpha_gt"][dist_high].max()), 0.08)

        # Verify rolled-over >90 deg back-face strictly sets alpha_gt == 0 and distractor_gt == 1
        found_backface = False
        for seed in (3103, 3107, 3110, 3112, 3115):
            res = generate_full_page(
                SynthConfig(
                    seed=seed,
                    size=256,
                    domain="hebrew_hand",
                    ruling="ruled",
                    clutter="stationery_cover",
                    degrade="mild",
                    texture_split="off",
                    page_3d="rolled_corner",
                    bg_depth="table",
                ),
                page_w=320,
                page_h=420,
            )
            meta = res["resolved"]["page_3d_meta"]
            if meta and meta.get("has_rolled_backface"):
                found_backface = True
                # Outside visible front page (background + curled-back flap), alpha_gt must be zero
                non_front = res["page_mask"] < 0.5
                self.assertTrue(bool(non_front.any()))
                self.assertEqual(float(res["alpha_gt"][non_front].max()), 0.0)
                break
        self.assertTrue(found_backface, "Expected at least one rolled_corner seed to curl >90 deg")

    def test_reject_empty_feedback_and_invalid_config(self):
        with self.assertRaises(ValueError):
            SynthConfig(size=300).validate()
        with self.assertRaises(ValueError):
            SynthConfig(domain="bogus").validate()
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                save_feedback({"config": {"seed": 1, "size": 256}, "general_remark": "   ", "boxes": []}, feedback_dir=Path(td))


if __name__ == "__main__":
    unittest.main()
