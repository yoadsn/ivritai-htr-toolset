import unittest

from alignheb.fonts import font_bytes, font_info, handwriting_fonts


class HandwritingFontTests(unittest.TestCase):
    def test_catalog_and_glyph_metadata(self):
        fonts = handwriting_fonts()
        if not fonts:
            self.skipTest("Hebrew handwriting archive unavailable")
        item = fonts[0]
        info = font_info(item["id"])
        self.assertTrue(font_bytes(item["id"]))
        self.assertEqual(info["archive_path"], item["path"])
        self.assertEqual(len(info["sha256"]), 64)
        self.assertIn(ord("א"), info["codepoints"])

    def test_reject_invalid_ids(self):
        for value in ("-1", "not-a-font", "01", "99999999"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                font_bytes(value)


if __name__ == "__main__":
    unittest.main()
