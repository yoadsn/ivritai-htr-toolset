"""Unit tests for document_synth.htr_lines and exact-GT HTR hooks in document_synth.synth."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image

from document_synth.htr_lines import (
    HEBREW_LETTER_SET,
    HebrewTextSampler,
    build_qa_html,
    build_qa_sheet,
    clean_hebrew_token,
    eligible_hebrew_fonts,
    extract_clean_hebrew_spans,
    extract_line_cutout,
    generate_shard_tar,
    generate_split,
    split_writer_fonts,
)
from document_synth.synth import SynthConfig, _htr_word_to_visual, generate_full_page


class TestHtrLines(unittest.TestCase):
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

        spans = extract_clean_hebrew_spans("שָׁלוֹם עולם טוב מאוד היום. English 123 כאן נבדוק משפט שני ארוך יותר.")
        self.assertGreaterEqual(len(spans), 2)
        for sp in spans:
            self.assertNotRegex(sp, r"[0-9A-Za-z\u0591-\u05c7]")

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
            }
            page = generate_full_page(cfg, page_w=960, page_h=1152, htr_spec=htr_spec)
            lines = page.get("htr_lines", [])
            self.assertGreaterEqual(len(lines), 3, f"Expected >=3 HTR lines for page_3d={page_3d}")
            rng = np.random.default_rng(42)
            extracted = 0
            for ln in lines:
                self.assertTrue(any(c in HEBREW_LETTER_SET for c in ln["text"]))
                self.assertEqual(len(ln["polygon_px"]), 32)
                out = extract_line_cutout(page["raster"], page["alpha_gt"], ln, rng)
                if out is not None:
                    crop, style = out
                    self.assertIsInstance(crop, Image.Image)
                    self.assertIn(style, ("raw_rect", "clean_white"))
                    self.assertGreaterEqual(crop.width, 48)
                    self.assertGreaterEqual(crop.height, 24)
                    extracted += 1
            self.assertGreaterEqual(extracted, 3)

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
            )
            self.assertEqual(len(recs), 6)
            self.assertEqual(stats["num_samples"], 6)
            self.assertGreater(stats["tar_bytes"], 1000)
            self.assertEqual(len(stats["tar_sha256"]), 64)

            extract_dir = root / "extracted"
            with tarfile.open(tar_p, "r:*") as tf:
                names = set(tf.getnames())
                self.assertIn("train.jsonl", names)
                self.assertIn("shard_0000.jsonl", names)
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
