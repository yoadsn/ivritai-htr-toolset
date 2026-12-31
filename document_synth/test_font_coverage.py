import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from document_synth.font_coverage import EXPECTED_CHARS, audit_fonts, inspect_font
from document_synth.htr_font import draw_htr_text
from document_synth.htr_lines import (
    HebrewTextSampler, _glyph_donors, _usable_htr_glyphs,
    htr_font_with_fallback, split_writer_fonts,
)
from document_synth.overcrops import word_ink_points
from document_synth.synth import SynthConfig, _hebrew_font_bytes, _hebrew_font_catalog, generate_full_page


class FontCoverageTests(unittest.TestCase):
    def test_expected_character_range(self):
        self.assertTrue(set('אבגךםןףץת0123456789.,?!:-"\'()׳״') <= set(EXPECTED_CHARS))
        self.assertEqual(len(EXPECTED_CHARS), len(set(EXPECTED_CHARS)))

    def test_real_font_reports_missing_and_blacklisted_characters(self):
        hand, _ = _hebrew_font_catalog()
        if not hand:
            self.skipTest("Hebrew handwriting archive unavailable")
        data = _hebrew_font_bytes(hand[0])
        font = ImageFont.truetype(io.BytesIO(data), 48, layout_engine=ImageFont.Layout.BASIC)
        self.assertIsNotNone(font.getmask("א").getbbox())
        issues = inspect_font(data, frozenset("א"), "א\U0010ffff")
        self.assertEqual(issues, {"א": "blacklisted", "\U0010ffff": "missing"})

    def test_audit_keeps_unreadable_fonts_in_report(self):
        with patch("document_synth.font_coverage._hebrew_font_catalog", return_value=(["bad"], [])), \
             patch("document_synth.font_coverage.eligible_hebrew_fonts", return_value=()), \
             patch("document_synth.font_coverage._hebrew_font_bytes", side_effect=ValueError("bad font")):
            self.assertEqual(audit_fonts()["fonts"], [
                {"path": "bad", "eligible": False, "error": "bad font"},
            ])

    def test_donor_selection_prefers_training_and_only_uses_heldout_for_gaps(self):
        coverage = {"a-heldout": frozenset('",'), "b-train": frozenset('"'), "c-train": frozenset('"')}
        with patch("document_synth.htr_lines._usable_htr_glyphs", side_effect=coverage.__getitem__):
            donors = _glyph_donors(("c-train", "b-train"), ("a-heldout",))
        self.assertEqual(donors, {'"': "b-train", ",": "a-heldout"})

    def test_default_donors_cover_the_expected_range_from_training(self):
        if not _hebrew_font_catalog()[0]:
            self.skipTest("Hebrew handwriting archive unavailable")
        train, heldout = split_writer_fonts()
        training_paths = {f["path"] for f in train}
        donors = train[0]["glyph_donors"]
        self.assertEqual(set(donors), set(EXPECTED_CHARS))
        self.assertLessEqual(set(donors.values()), training_paths)
        self.assertTrue(all(f["glyph_donors"] == donors for f in train + heldout))
        for char, path in donors.items():
            self.assertIn(char, _usable_htr_glyphs(path))

    def test_quote_fallback_preserves_ink_geometry_and_page_text(self):
        if not _hebrew_font_catalog()[0]:
            self.skipTest("Hebrew handwriting archive unavailable")
        train, heldout = split_writer_fonts()
        entry = next(f for f in train + heldout if '"' not in _usable_htr_glyphs(f["path"]))
        primary = ImageFont.truetype(io.BytesIO(_hebrew_font_bytes(entry["path"])), 72,
                                     layout_engine=ImageFont.Layout.BASIC)
        font = htr_font_with_fallback(primary, entry["path"], entry["glyph_donors"])
        self.assertIn('"', font.donors)
        self.assertEqual(font.getbbox("ליכ"), primary.getbbox("ליכ"))
        visual = 'ל"יכ'
        image = Image.new("L", (320, 160))
        origin = (12, 12)
        draw_htr_text(ImageDraw.Draw(image), origin, visual, font, stroke_width=1)
        points = word_ink_points(font, visual, origin, image, 1, 0, (0, 0), 1)
        self.assertIsNotNone(points)
        self.assertEqual(len(points), len(visual))

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("חברת כי״ל העסיקה עובדים רבים אתמול " * 20, encoding="utf-8")
            sampler = HebrewTextSampler.from_corpus_files((corpus,))
        page = generate_full_page(
            SynthConfig(seed=44, domain="hebrew_hand", composition="full_dense", curl="off",
                        page_3d="off", clutter="off", allow_surround=False),
            page_w=768, page_h=960,
            htr_spec={"font_archive_path": entry["path"], "include_transcript": True,
                      **sampler.render_text_spec(entry)},
        )
        self.assertIn('כי"ל', page["transcript"])


if __name__ == "__main__":
    unittest.main()
