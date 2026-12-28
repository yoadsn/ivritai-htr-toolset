"""Unit tests for document_synth.htr_lines and exact-GT HTR hooks in document_synth.synth."""
from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from document_synth.crossouts import CROSSOUT_STYLES, _wavy_scribble_path, draw_crossout, plan_crossout
from document_synth.disfluencies import Correction, _directional_fade, _partial_reink, render_font_correction
from document_synth.htr_lines import (
    HEBREW_LETTER_SET,
    HebrewTextSampler,
    _resolve_overcrop_rate,
    build_qa_html,
    build_qa_sheet,
    clean_hebrew_token,
    eligible_hebrew_fonts,
    extract_clean_hebrew_spans,
    extract_line_cutout,
    generate_shard_tar,
    generate_split,
    mixed_token_spec,
    split_writer_fonts,
)
from document_synth.overcrops import DEFAULT_OVERCROP_RATE, measure_overcrop
from document_synth.second_baseline import _insertion_mark, place_second_baseline
from document_synth.synth import (
    SynthConfig, _apply_pen_physics, _hebrew_font_bytes, _htr_word_to_visual, _load_pil_font,
    _sample_mixed_htr_token, generate_full_page,
)


class TestHtrLines(unittest.TestCase):
    def test_ramp_rises_left_from_gap_without_returning_to_the_row(self):
        mask, x0, _ = _insertion_mark(np.random.default_rng(44), "ramp", (300, 120), 310, 36, 24, 3)
        rows, cols = np.nonzero(np.asarray(mask))
        upper = cols[rows <= rows.min() + 2] + x0
        foot = cols[rows >= rows.max() - 2] + x0
        self.assertLess(upper.max(), 285)
        self.assertLessEqual(abs(float(np.median(foot)) - 300), 2)
        self.assertGreater(rows.max() - rows.min(), 24)

    def test_long_insertion_keeps_a_local_mark_close_to_the_writing(self):
        ss = 2
        font = _load_pil_font(
            _hebrew_font_bytes(eligible_hebrew_fonts()[0]["path"]), 60, layout_engine=ImageFont.Layout.BASIC,
        )
        text = "הילדים התעכבו בדרך לבית הספר"
        for style in ("caret", "wedge", "arrow"):
            with self.subTest(style=style):
                tiles = place_second_baseline(
                    np.random.default_rng(44), Image.new("L", (1200, 200)), text, font, _htr_word_to_visual, ss,
                    x_limits=(10, 590), y_limits=(12, 88), anchor_x=300, stroke_px=1.5, mark=style,
                )
                self.assertIsNotNone(tiles)
                _, _, (left, _, right, phrase_bottom) = tiles[0][1:]
                _, _, (mark_left, mark_top, mark_right, mark_bottom) = tiles[1][1:]
                self.assertLess(mark_right - mark_left, (right - left) * 0.40)
                self.assertLess(mark_left, 300)
                self.assertGreater(mark_right, 300)
                self.assertLess(abs(mark_top - phrase_bottom), 3)
                self.assertLess(88 - mark_bottom, 2)

    def test_partial_reink_samples_a_new_gradient_for_each_letter(self):
        font = _load_pil_font(
            _hebrew_font_bytes(eligible_hebrew_fonts()[0]["path"]), 54, layout_engine=ImageFont.Layout.BASIC,
        )
        word = "זכות"
        visual_word = _htr_word_to_visual(word)
        original = Image.new("L", (256, 128))
        origin = (24, 24)
        ImageDraw.Draw(original).text(origin, visual_word, font=font, fill=255)
        with patch("document_synth.disfluencies._directional_fade", wraps=_directional_fade) as fade:
            result = render_font_correction(
                np.random.default_rng(44), Correction("reink_letters", 1, "כו"),
                visual_word, font, origin, 0, original, 2,
            )
        self.assertIsNotNone(result)
        self.assertEqual(fade.call_count, 2)
        first, second = (call.args for call in fade.call_args_list)
        self.assertNotEqual(first[1], second[1])  # anchor
        self.assertNotEqual(first[2], second[2])  # direction
        self.assertNotEqual(first[3], second[3])  # fade length

    def test_htr_graphite_softens_blotchiness_without_changing_the_ink_mask(self):
        ink = np.ones((96, 96), dtype=np.float32)
        old_mask, old_ink = _apply_pen_physics(np.random.default_rng(44), ink, "graphite", "thick")
        new_mask, new_ink = _apply_pen_physics(
            np.random.default_rng(44), ink, "graphite", "thick", preserve_gaps=True,
        )
        np.testing.assert_array_equal(old_mask, new_mask)
        self.assertLess(float(new_ink.std()), 0.42 * float(old_ink.std()))

    def test_retouch_fade_can_start_off_center_and_run_diagonally(self):
        direction = np.sqrt(0.5)
        fade = _directional_fade((8, 12), (3, 5), (direction, -direction), 6)
        self.assertAlmostEqual(float(fade[5, 3]), 0.5)
        self.assertEqual(float(fade[0, 11]), 0)
        self.assertEqual(float(fade[7, 0]), 1)
        self.assertGreater(fade[6, 3], fade[5, 3])
        self.assertLess(fade[5, 4], fade[5, 3])

    def test_reink_fade_drop_uses_visible_glyph_height_and_can_be_abrupt(self):
        hard_edge = _directional_fade((1, 5), (2, 0), (1, 0), 0)
        np.testing.assert_array_equal(hard_edge, [[1, 1, 1, 0, 0]])

        tile = Image.new("L", (30, 120))
        ImageDraw.Draw(tile).rectangle((8, 40, 21, 59), fill=255)
        rng = np.random.default_rng(44)
        with patch("document_synth.disfluencies._directional_fade", wraps=_directional_fade) as fade:
            for _ in range(500):
                _partial_reink(rng, tile)
        widths = np.array([call.args[3] for call in fade.call_args_list])
        self.assertGreater(np.count_nonzero(widths == 0), 0)
        self.assertLessEqual(widths.max(), 10)  # Half of the 20 pixels of ink, excluding padding.
        self.assertAlmostEqual(widths.mean() / 20, 0.20, delta=0.02)

    def test_thick_htr_pen_preserves_narrow_ink_gaps(self):
        ink = np.zeros((24, 24), dtype=np.float32)
        ink[3:21, [10, 13]] = 1
        ordinary, _ = _apply_pen_physics(np.random.default_rng(44), ink, "ballpoint", "thick")
        htr, _ = _apply_pen_physics(
            np.random.default_rng(44), ink, "ballpoint", "thick", preserve_gaps=True,
        )
        self.assertGreater(float(ordinary[12, 11:13].min()), 0.5)
        self.assertLess(float(htr[12, 11:13].max()), 0.35)
        np.testing.assert_array_equal(htr[3:21, [10, 13]], ink[3:21, [10, 13]])

    def test_overcrop_defaults_apply_only_to_training(self):
        self.assertEqual(_resolve_overcrop_rate(None, "train"), DEFAULT_OVERCROP_RATE)
        self.assertEqual(_resolve_overcrop_rate(None, "holdout"), 0)
        self.assertEqual(_resolve_overcrop_rate(0, "train"), 0)
        with self.assertRaises(ValueError):
            _resolve_overcrop_rate(float("nan"), "train")

    def test_no_forbidden_imports(self):
        path = Path(__file__).with_name("htr_lines.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".", 1)[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".", 1)[0])
        self.assertFalse(mods & {"ink_sep", "orli_ft", "workbench", "alignheb"})

    def test_writer_split_matches_alignheb(self):
        from alignheb.encoder import split_fonts as alignheb_split_fonts

        tr, vl = split_writer_fonts(seed=731, heldout_count=20)
        atr, avl = alignheb_split_fonts()
        self.assertEqual([f["path"] for f in tr], [f["path"] for f in atr])
        self.assertEqual([f["path"] for f in vl], [f["path"] for f in avl])
        self.assertFalse({f["writer"] for f in tr} & {f["writer"] for f in vl})
        self.assertEqual(len(vl), 20)
        self.assertGreaterEqual(len(tr), 90)

    def test_rtl_token_hygiene_and_visual_order(self):
        self.assertEqual(clean_hebrew_token("שלום"), "שלום")
        self.assertEqual(clean_hebrew_token("שָׁלוֹם,"), "שלום,")
        self.assertEqual(clean_hebrew_token('צה״ל'), 'צה"ל')
        self.assertEqual(clean_hebrew_token("(דוגמה)"), "(דוגמה)")
        self.assertEqual(clean_hebrew_token("בית-ספר"), "בית-ספר")
        self.assertIsNone(clean_hebrew_token("1948"))
        self.assertIsNone(clean_hebrew_token("hello"))
        self.assertIsNone(clean_hebrew_token("ב-1948"))
        self.assertIsNone(clean_hebrew_token("(לא-מאוזן"))

        self.assertEqual(_htr_word_to_visual("שלום"), "םולש")
        self.assertEqual(_htr_word_to_visual("שלום."), ".םולש")
        self.assertEqual(_htr_word_to_visual("(שלום)"), "(םולש)")
        self.assertEqual(_htr_word_to_visual('צה"ל'), 'ל"הצ')
        self.assertEqual(_htr_word_to_visual("2א"), "א2")
        self.assertEqual(_htr_word_to_visual("5מ׳"), "׳מ5")
        self.assertEqual(_htr_word_to_visual("472-א"), "א-472")
        self.assertEqual(_htr_word_to_visual("56ר2"), "2ר56")
        self.assertEqual(_htr_word_to_visual("4.9"), "4.9")

        spans = extract_clean_hebrew_spans("שָׁלוֹם עולם טוב מאוד היום. English 123 כאן נבדוק משפט שני ארוך יותר.")
        self.assertGreaterEqual(len(spans), 2)
        for sp in spans:
            self.assertNotRegex(sp, r"[0-9A-Za-z\u0591-\u05c7]")

    def test_mixed_token_font_coverage_and_full_targets(self):
        extras = "0123456789-׳"
        rng = np.random.default_rng(17)
        self.assertIsNone(_sample_mixed_htr_token(rng, "-׳"))
        kinds = set()
        for _ in range(30):
            _, token, kind = _sample_mixed_htr_token(rng, extras)
            self.assertRegex(token, r"[0-9]")
            self.assertRegex(token, r"[א-ת]")
            self.assertLessEqual(set(token) - HEBREW_LETTER_SET, set(extras))
            kinds.add(kind)
        self.assertEqual(kinds, {"section", "unit", "hyphenated_id", "alphanumeric_id"})

        font = next(f for f in eligible_hebrew_fonts() if set(extras) <= set(f["mixed_token_chars"]))
        words = "שלום עולם היום מחר דוגמה סיפור מסיבה אחרת כתיבה עברית עכשיו".split()
        page = generate_full_page(
            SynthConfig(seed=44, domain="hebrew_hand", composition="full_dense", curl="off",
                        page_3d="off", clutter="off", allow_surround=False),
            page_w=768, page_h=960,
            htr_spec={"font_archive_path": font["path"], "sample_words_fn": lambda r, n: (words, "test"),
                      **mixed_token_spec(font, 1.0)},
        )
        self.assertIsNotNone(page["transcript"])
        mixed_lines = [line for line in page["htr_lines"] if "mixed_token" in line]
        self.assertGreater(len(mixed_lines), 0)
        for line in mixed_lines:
            self.assertIn(line["mixed_token"]["token"], line["text"].split())
            self.assertIn(line["text"], page["transcript"].splitlines())

    def test_external_corpora_read_forward_without_splicing(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / f"{name}.txt" for name in ("first", "second"))
            first.write_text("שָׁלוֹם\nעולם 472-א.\n\nכאן סוף English מדלגים\n", encoding="utf-8-sig")
            second.write_text("מחר נצא מבית־הספר\n", encoding="utf-8")
            sampler = HebrewTextSampler.from_corpus_files((first, second))
            rng = np.random.default_rng(789)
            punct = frozenset(".-")
            digits = frozenset("0123456789")
            seen = set()
            for _ in range(80):
                words, source = sampler.sample_words(rng, 80, punct, digits)
                seen.add((source, " ".join(words)))
            self.assertEqual(seen, {
                ("external_corpus:1", "שלום עולם 472-א."),
                ("external_corpus:1", "עולם 472-א."),
                ("external_corpus:1", "כאן סוף"),
                ("external_corpus:2", "מחר נצא מבית-הספר"),
            })
            with self.assertRaisesRegex(ValueError, "missing.txt"):
                HebrewTextSampler.from_corpus_files((first.with_name("missing.txt"),))
            first.write_text("English only\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no usable Hebrew lines"):
                HebrewTextSampler.from_corpus_files((first,))

    def test_external_corpus_reaches_both_exporters(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "source.txt"
            first_line = "אחרי הגשם הילדים מצאו שלולית גדולה ליד הכניסה"
            second_line = "הם קפצו מעל המים והמשיכו יחד לבית הספר"
            source.write_text(f"{first_line}\n{second_line}\n", encoding="utf-8")
            options = dict(
                target_lines=8, fonts=list(eligible_hebrew_fonts()[:2]), corpus_paths=(source,),
                base_seed=1205, texture_split="train", img_subdir="images", verbose=False,
            )
            local, _ = generate_split(out_dir=out, jsonl_name="local.jsonl", workers=1, **options)
            sharded, _ = generate_shard_tar(
                tar_path=out / "shard.tar", jsonl_path=out / "shard.jsonl", file_prefix="sample_",
                primary_jsonl_in_tar="train.jsonl", workers=2, **options,
            )
            self.assertEqual(
                [(r["text"], r["source"]) for r in local],
                [(r["text"], r["source"]) for r in sharded],
            )
            for row in local:
                self.assertEqual(row["source"], "external_corpus:1")
                self.assertIn(f" {row['text']} ", f" {first_line} {second_line} ")

    def test_full_page_htr_lines_2d_and_3d(self):
        fonts = eligible_hebrew_fonts()
        self.assertGreater(len(fonts), 50)
        font_entry = fonts[0]
        supported_punct = frozenset(font_entry["supported_punct"])
        sampler = HebrewTextSampler()

        for page_3d, curl in (("off", "mild"), ("flat_tilted", "off")):
            cfg = SynthConfig(
                seed=777 if page_3d == "off" else 888,
                size=512,
                domain="hebrew_hand",
                pen="ballpoint",
                ruling="ruled",
                bleed="heavy",
                curl=curl,
                page_3d=page_3d,
                clutter="off",
                annotations="off",
                degrade="mild",
                composition="full_dense",
                allow_curl_rot90=False,
            )
            htr_spec = {
                "font_archive_path": font_entry["path"],
                "sample_words_fn": lambda r, tc: sampler.sample_words(r, tc, supported_punct),
                "skip_skeleton": True,
                "overcrop_rate": 1.0,
            }
            page = generate_full_page(cfg, page_w=960, page_h=1152, htr_spec=htr_spec)
            lines = page.get("htr_lines", [])
            self.assertGreaterEqual(len(lines), 3, f"Expected >=3 HTR lines for page_3d={page_3d}")
            rng = np.random.default_rng(42)
            extracted = 0
            clipped = 0
            for ln in lines:
                self.assertTrue(any(c in HEBREW_LETTER_SET for c in ln["text"]))
                self.assertEqual(len(ln["polygon_px"]), 32)
                crop_info = {}
                out = extract_line_cutout(
                    page["raster"], page["alpha_gt"], ln, rng, overcrop_info=crop_info, overcrop_seed=42,
                )
                if out is not None:
                    crop, style = out
                    self.assertIsInstance(crop, Image.Image)
                    self.assertIn(style, ("raw_rect", "clean_white"))
                    self.assertGreaterEqual(crop.width, 48)
                    self.assertGreaterEqual(crop.height, 16 if crop_info else 24)
                    extracted += 1
                    if crop_info:
                        self.assertGreaterEqual(crop_info["retained_ink_fraction"], 0.72)
                        self.assertLessEqual(crop_info["inset_fraction"][1], 0.30)
                        clipped += 1
            self.assertGreaterEqual(extracted, 3)
            self.assertGreaterEqual(clipped, 1, f"No crops track ink through page_3d={page_3d}")

    def test_side_overcrop_preserves_a_narrow_terminal_glyph(self):
        alpha = np.zeros((40, 160), dtype=np.float32)
        alpha[8:28, 8:12] = 1.0
        alpha[6:34, 18:145] = 1.0
        terminal_x, terminal_y = np.meshgrid(np.arange(8, 12), np.arange(8, 20))
        body_x, body_y = np.meshgrid(np.arange(25, 37), np.arange(10, 14))
        glyphs = np.array([
            np.column_stack([terminal_x.ravel(), terminal_y.ravel()]),
            np.column_stack([body_x.ravel(), body_y.ravel()]),
        ])
        box, info = measure_overcrop(alpha, glyphs, 40, np.random.default_rng(44), "left")
        # Losing the tiny letter would pass the total-ink check; the glyph guard
        # allows only one column of it to be clipped.
        self.assertEqual(box[0], 9)
        self.assertEqual(info["inset_px"], [1, 0, 0, 0])
        self.assertEqual(info["min_glyph_ink_fraction"], 0.75)

    def test_crossout_targets_and_cutout_geometry(self):
        words = "שלום עולם היום מחר דוגמה סיפור מסיבה אחרת כתיבה עברית עכשיו".split()
        spec = {
            "font_archive_path": eligible_hebrew_fonts()[0]["path"],
            "sample_words_fn": lambda rng, chars: (words, "fixture"),
            "line_spacing_range": (59, 60),
        }
        base = SynthConfig(
            seed=44, size=512, domain="hebrew_hand", composition="full_dense",
            pen="ballpoint", ruling="ruled", bleed="off", curl="off", page_3d="off",
            clutter="off", annotations="off", degrade="off", allow_surround=False,
        )

        for mode in ("word", "phrase", "false_start", "replacement", "full_line"):
            with self.subTest(mode=mode):
                style = "wavy_scribble" if mode in ("word", "full_line") else "single"
                cfg = replace(base, crossouts=mode, crossout_rate=0.5, crossout_style=style)
                page = generate_full_page(cfg, page_w=768, page_h=960, htr_spec=spec)
                lines = page["htr_lines"]
                self.assertEqual(page["transcript"], "\n".join(line["text"] for line in lines if line["text"]))
                edited = [line for line in lines if "artifact" in line]
                self.assertTrue(edited)
                for line in edited:
                    artifact = line["artifact"]
                    self.assertEqual(artifact["case"], mode)
                    self.assertEqual(artifact["style"], style)
                    at = artifact["word_index"]
                    target = line["text"].split()
                    deleted = artifact["deleted"].split()
                    replacement = artifact["replacement"].split()
                    if mode == "full_line":
                        self.assertEqual(line["text"], "")
                        self.assertEqual(deleted, words[:len(deleted)])
                    elif mode == "false_start":
                        self.assertEqual(target, words[:len(target)])
                        self.assertTrue(target[at].startswith(deleted[0]))
                        self.assertNotEqual(target[at], deleted[0])
                    else:
                        self.assertEqual(target[at:at + len(replacement)], replacement)
                        self.assertEqual(
                            target[:at] + deleted + target[at + len(replacement):],
                            words[:len(target) + len(deleted) - len(replacement)],
                        )
                        self.assertEqual(bool(replacement), mode == "replacement")
                self.assertTrue(any(
                    extract_line_cutout(page["raster"], page["alpha_gt"], line, np.random.default_rng(9),
                                        clean_white_prob=1.0) is not None
                    for line in edited
                ))

    def test_crossouts_reach_ink_centers_and_reject_printed_faces(self):
        # The middle word sits well below the others, as can happen with hand drift
        # and long ascenders. A single line based on the span's bounding box misses it.
        words = []
        for x, y in ((110, 25), (60, 43), (10, 22)):
            glyph = Image.new("L", (34, 14), 255)
            words.append((glyph, x, y, x, y, x + glyph.width, y + glyph.height, y + glyph.height))
        for style in CROSSOUT_STYLES[1:]:
            with self.subTest(style=style):
                ink = Image.new("L", (160, 75))
                draw_crossout(np.random.default_rng(8), ink, (10, 22, 144, 57), words, style, 3, 1)
                for _, _, _, left, top, right, bottom, _ in words:
                    middle = (top + bottom) // 2
                    for cx in (left + 5, (left + right) // 2, right - 5):
                        self.assertIsNotNone(ink.crop((cx - 2, middle - 3, cx + 3, middle + 4)).getbbox())

        with self.assertRaisesRegex(ValueError, "handwriting face"):
            generate_full_page(
                SynthConfig(domain="hebrew_hand", crossouts="word"),
                htr_spec={"font_archive_path": "fonts/oheitanrosenzweig/OHEitanRosenzweig-StamKav.otf"},
            )

    def test_crossout_width_follows_rendered_handwriting(self):
        widths = []
        for glyph_width in (3, 7):
            # Two stems with identical extents and pen settings, differing only in weight.
            glyph = Image.new("L", (40, 30))
            glyph.paste(255, (0, 0, glyph_width, 30))
            glyph.paste(255, (40 - glyph_width, 0, 40, 30))
            words = [(glyph, 10, 10, 10, 10, 50, 40, 40)]
            ink = Image.new("L", (64, 54))
            draw_crossout(np.random.default_rng(8), ink, (10, 10, 50, 40), words, "single", 2, 1)
            widths.append(np.count_nonzero(np.asarray(ink)[:, 30]))
        self.assertGreaterEqual(widths[1], widths[0] + 3)

    def test_wavy_scribble_moves_vertically_and_doubles_back(self):
        x = np.linspace(10, 85, 32)
        baseline = np.full_like(x, 40)
        path = _wavy_scribble_path(np.random.default_rng(44), x, baseline, body_height=24)
        dx, dy = np.diff(path, axis=0).T
        self.assertGreater(np.sum(dx[dx > 0]), 5)
        self.assertGreater(np.sum(np.abs(dy)), np.sum(np.abs(dx)))
        self.assertGreater(np.ptp(path[:, 1]), 14)

    def test_false_start_leaves_more_clearance_in_dense_ink(self):
        font = ImageFont.load_default()
        words = ["first", "second", "third"]
        fitted = [(word, word[::-1], font.getbbox(word[::-1]), 10.0) for word in words]
        gaps = []
        for dense in (False, True):
            edited, _, stop, _, _ = plan_crossout(
                np.random.default_rng(5), "false_start", fitted, words, font,
                lambda word: word[::-1], 10.0, 300.0, dense_ink=dense,
            )
            gaps.append(edited[stop][3])
        self.assertLessEqual(gaps[0], 3.4)
        self.assertGreaterEqual(gaps[1], 5.2)

    def test_generate_split_and_qa_sheet_smoke(self):
        _, val_fonts = split_writer_fonts(seed=731, heldout_count=20)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            recs, stats = generate_split(
                out_dir=out_dir,
                jsonl_name="val_heldout_writers.jsonl",
                img_subdir="val_images",
                target_lines=8,
                fonts=val_fonts,
                corpus_path=None,
                base_seed=12345,
                texture_split="holdout",
                workers=1,
                verbose=False,
            )
            self.assertEqual(len(recs), 8)
            self.assertEqual(stats["num_samples"], 8)
            self.assertEqual(stats["overcrop_count"], 0)
            rows = [json.loads(ln) for ln in (out_dir / "val_heldout_writers.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 8)
            required_keys = {"image", "text", "font_id", "writer", "pen", "ruling", "bleed", "source"}
            for row in rows:
                self.assertTrue(required_keys <= set(row.keys()))
                self.assertTrue((out_dir / row["image"]).is_file())
            qa_png = build_qa_sheet(out_dir, recs, out_dir / "qa_sheet.png", num_samples=6)
            self.assertTrue(qa_png.is_file())

    def test_generate_shard_tar_streaming_and_embedded_qa(self):
        train_fonts, val_fonts = split_writer_fonts(seed=731, heldout_count=20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_p = root / "train_0000.tar"
            jsonl_p = root / "train_0000.jsonl"
            recs, stats = generate_shard_tar(
                tar_path=tar_p,
                jsonl_path=jsonl_p,
                img_subdir="train_images",
                file_prefix="s0000_",
                primary_jsonl_in_tar="train.jsonl",
                alias_jsonls_in_tar=("shard_0000.jsonl",),
                target_lines=6,
                fonts=train_fonts,
                corpus_path=None,
                base_seed=54321,
                texture_split="train",
                writer_offset=0,
                shard_id="train_0000",
                workers=1,
                verbose=False,
                overcrop_rate=1.0,
            )
            self.assertEqual(len(recs), 6)
            self.assertEqual(stats["num_samples"], 6)
            self.assertGreater(stats["overcrop_count"], 0)
            self.assertGreater(stats["tar_bytes"], 1000)
            self.assertEqual(len(stats["tar_sha256"]), 64)

            extract_dir = root / "extracted"
            with tarfile.open(tar_p, "r:*") as tf:
                names = set(tf.getnames())
                self.assertIn("train.jsonl", names)
                self.assertIn("shard_0000.jsonl", names)
                embedded = [json.loads(row) for row in tf.extractfile("train.jsonl")]
                self.assertEqual(embedded, recs)
                tf.extractall(extract_dir)
            for row in recs:
                self.assertTrue(row["image"].startswith("train_images/s0000_"))
                self.assertTrue((extract_dir / row["image"]).is_file())

            # Test standalone base64-embedded QA HTML
            qa_html = build_qa_html(extract_dir, recs, [], root / "qa.html", n_train=4, n_val=0, embed_images=True)
            html_txt = qa_html.read_text(encoding="utf-8")
            self.assertIn("data:image/jpeg;base64,", html_txt)


if __name__ == "__main__":
    unittest.main()
