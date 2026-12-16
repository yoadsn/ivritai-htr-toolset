"""Fast checks for cloud-run resume and cross-platform font selection."""
import io
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ink_sep.synth import (
    CYRILLIC_WORDS,
    GREEK_WORDS,
    HEBREW_WORDS,
    LATIN_WORDS,
    PRINTED_HEBREW_HEADERS,
    PRINTED_LATIN_HEADERS,
    _exotic_font_catalog,
    _font_char_blacklist,
    _hebrew_font_bytes,
    _hebrew_font_catalog,
    _printed_hebrew_fonts,
    _sample_hebrew_line,
    _system_font_catalog,
)
from ink_sep.train import _resolve_resume_checkpoint


def _render_glyph(font: ImageFont.FreeTypeFont, ch: str) -> np.ndarray | None:
    im = Image.new("L", (48, 48), 0)
    try:
        ImageDraw.Draw(im).text((6, 6), ch, font=font, fill=255)
    except Exception:
        return None
    arr = np.asarray(im, dtype=np.uint8)
    ys, xs = np.where(arr > 16)
    if ys.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    return arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _find_tofu_or_blank(font_src: str | bytes, chars: str) -> tuple[list[str], list[str]]:
    font = ImageFont.truetype(font_src, 28) if isinstance(font_src, str) else ImageFont.truetype(io.BytesIO(font_src), 28)
    notdefs = [g for p in ("\ufffd", "\ue999", "\u0378") if (g := _render_glyph(font, p)) is not None and g.size > 1]
    tofu: list[str] = []
    blank: list[str] = []
    for ch in sorted(set(chars)):
        if ch.isspace():
            continue
        g = _render_glyph(font, ch)
        if g is None or g.size <= 1:
            blank.append(ch)
        elif any(g.shape == nd.shape and np.array_equal(g, nd) for nd in notdefs):
            tofu.append(ch)
    return tofu, blank


class CloudTrainTests(unittest.TestCase):
    def test_immutable_checkpoint_precedes_mutable_latest(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            checkpoints = run / "checkpoints"
            checkpoints.mkdir()
            latest = checkpoints / "latest.pt"
            latest.write_bytes(b"mutable")
            self.assertEqual(_resolve_resume_checkpoint(run), latest)
            older = checkpoints / "step_000050.pt"
            older.write_bytes(b"50")
            newer = checkpoints / "step_000100.pt"
            newer.write_bytes(b"100")
            self.assertEqual(_resolve_resume_checkpoint(run), newer)
            self.assertEqual(_resolve_resume_checkpoint(older), older)

    def test_catalog_never_reads_host_fonts(self):
        catalog = _system_font_catalog()
        fonts_root = (Path(__file__).resolve().parent.parent / "document_synth" / "fonts").resolve()
        self.assertFalse(set(catalog["latin_hand"]) & set(catalog["latin_sans"]))
        for group in catalog.values():
            for font in group:
                self.assertTrue(Path(font).resolve().is_relative_to(fonts_root))
        if not any(catalog.values()):
            self.skipTest("Project font binaries are not installed")
        self.assertTrue(catalog["latin_hand"])

    def test_printed_font_pool_excludes_unrenderable_display_faces(self):
        pool = _printed_hebrew_fonts()
        if not (Path(__file__).resolve().parent.parent / "hebrew-fonts.zip").is_file():
            self.skipTest("Hebrew font archive is not installed")
        self.assertTrue(pool)
        self.assertFalse(any("rubik80sfade" in p.lower() or "rubikglitchpop" in p.lower()
                             or "rubikpixels" in p.lower() for p in pool))
        hand, _ = _hebrew_font_catalog()
        # Exclude only the corrupt OTF duplicate that crashes Linux Pillow; keep the clean TTF + all other Hebrew hand faces
        self.assertFalse(any("oh_alemnewemanuelfeleke" in p.lower() for p in hand))
        self.assertTrue(any("oh alemnewemanuelfeleke" in p.lower() for p in hand))
        self.assertTrue(any("ohmattyweiss" in p.lower() for p in hand))
        self.assertTrue(any("ohnivraviv" in p.lower() for p in hand))
        self.assertEqual(_font_char_blacklist("DanaYadAlefAlefAlef-Normal.otf"), frozenset())
        self.assertIn("0", _font_char_blacklist("Oh AlemnewEmanuelFeleke-Regular.ttf"))

    def test_packaged_fonts_render_without_tofu_or_missing_glyphs(self):
        fonts_root = Path(__file__).resolve().parent.parent / "document_synth" / "fonts"
        if not any(fonts_root.rglob("*.ttf")) and not any(fonts_root.rglob("*.otf")):
            self.skipTest("Project font binaries are not installed")
        catalog = _system_font_catalog()
        checks = {
            "latin_hand": "".join(LATIN_WORDS) + "0123456789.,!?-:()/",
            "latin_serif": "".join(LATIN_WORDS + PRINTED_LATIN_HEADERS) + "0123456789.,!?-:()/",
            "cyrillic": "".join(CYRILLIC_WORDS) + "0123456789.,!?",
            "greek": "".join(GREEK_WORDS) + "0123456789.,!?",
        }
        for grp, chars in checks.items():
            self.assertTrue(catalog[grp], f"Empty bundled font group: {grp}")
            for font_path in catalog[grp]:
                bl = _font_char_blacklist(font_path)
                allowed = "".join(c for c in chars if c not in bl)
                tofu, blank = _find_tofu_or_blank(font_path, allowed)
                self.assertEqual((tofu, blank), ([], []), f"{grp} {Path(font_path).name}: tofu={tofu} blank={blank}")

        for split in ("train", "holdout"):
            for entry in _exotic_font_catalog(split):
                tofu, blank = _find_tofu_or_blank(entry["path"], "".join(entry.get("words", [])))
                self.assertEqual((tofu, blank), ([], []), f"exotic {entry['script']}: tofu={tofu} blank={blank}")

        hand_heb, _ = _hebrew_font_catalog()
        heb_chars = "".join(HEBREW_WORDS) + "0123456789.,!?:-\"'()/"
        rng = np.random.default_rng(7)
        for name in hand_heb:
            bl = _font_char_blacklist(name)
            allowed = "".join(c for c in heb_chars if c not in bl)
            tofu, blank = _find_tofu_or_blank(_hebrew_font_bytes(name), allowed)
            self.assertEqual((tofu, blank), ([], []), f"Hebrew hand issue in {name}: tofu={tofu} blank={blank}")
            if bl:
                sampled = _sample_hebrew_line(rng, target_chars=24, blacklist=bl)
                self.assertTrue(sampled.strip(), f"Empty sampled Hebrew line for {name}")
                self.assertFalse(any(c in bl for c in sampled), f"Blacklisted char leaked in {name}: {sampled!r}")

        for name in _printed_hebrew_fonts():
            tofu, blank = _find_tofu_or_blank(_hebrew_font_bytes(name), "".join(PRINTED_HEBREW_HEADERS) + "0123456789.,!?:-")
            self.assertEqual((tofu, blank), ([], []), f"Hebrew printed issue in {name}: tofu={tofu} blank={blank}")


if __name__ == "__main__":
    unittest.main()
