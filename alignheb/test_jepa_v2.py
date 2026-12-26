import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from alignheb import jepa_v2_data as data
from alignheb import jepa_v2_review as review


class JepaV2Tests(unittest.TestCase):
    def test_no_upsample_and_float_window_exact(self):
        image = Image.new("L", (140, 55), 230)
        draw = ImageDraw.Draw(image)
        draw.line((12, 12, 12, 41), fill=100, width=1)
        draw.line((28, 12, 28, 41), fill=180, width=1)
        points = np.array([[5, 5], [100, 5], [100, 48], [5, 48]])
        strip, raw, mask, meta = data.prepare_line(image, points)
        self.assertEqual(meta["scale_requested"], 1)
        self.assertEqual(strip.shape, (192, raw.width))
        self.assertEqual(strip.dtype, np.float32)
        self.assertTrue(np.any((strip > 0) & (strip < 1)))
        window = data.training_window(strip, 0)
        self.assertEqual(window.shape, (1, 192, 384))
        np.testing.assert_array_equal(window[0, :, :strip.shape[1]], strip)
        self.assertFalse(window[0, :, strip.shape[1]:].any())
        np.testing.assert_array_equal(np.asarray(data.tensor_png(window)),
                                      np.rint((1 - window[0]) * 255).astype(np.uint8))
        self.assertEqual(mask.size, raw.size)
        self.assertGreater(meta["body_px_actual_output"], 0)

    def test_full_height_fits_without_crop(self):
        image = Image.new("L", (220, 350), 245)
        ImageDraw.Draw(image).line((40, 12, 40, 330), fill=30, width=3)
        points = np.array([[10, 5], [200, 5], [200, 340], [10, 340]])
        strip, _, _, meta = data.prepare_line(image, points)
        self.assertEqual(strip.shape[0], 192)
        self.assertLess(meta["scale_requested"], 1)
        rows = np.flatnonzero(strip.max(axis=1) > .1)
        self.assertGreaterEqual(rows[-1] - rows[0], 315 * meta["scale_xy"][1])
        with self.assertRaises(ValueError):
            data.training_window(strip, -1)

    def test_review_uses_only_page_polygons(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            image = Image.new("L", (100, 80), 240)
            ImageDraw.Draw(image).line((20, 15, 20, 40), fill=30, width=2)
            image.save(tmp_path / "a.jpg")
            (tmp_path / "a.xml").write_text('''<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
    <Page imageFilename="a.jpg" imageWidth="100" imageHeight="80">
    <TextRegion><TextLine id="l"><Coords points="5,5 90,5 90,50 5,50"/>
    <TextEquiv><Unicode>SECRET_TRANSCRIPT</Unicode></TextEquiv></TextLine></TextRegion>
    </Page></PcGts>''')
            out = tmp_path / "out"
            manifest = review.build(tmp_path, out, 1, 1)
            entry = manifest["entries"][0]
            self.assertTrue(entry["low_resolution_example"])
            self.assertEqual(entry["tensor_shape"], [1, 192, 384])
            self.assertNotIn("SECRET_TRANSCRIPT", (out / "metadata.json").read_text())
            self.assertEqual(json.loads((out / "metadata.json").read_text()), manifest)
            for filename in entry["files"].values():
                self.assertTrue((out / filename).is_file())
            with Image.open(out / entry["files"]["tensor"]) as tensor:
                self.assertEqual(tensor.size, (384, 192))

    def test_default_review_includes_first_middle_last_and_extra_low_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            Image.new("L", (200, 100), 240).save(tmp_path / "a.jpg")
            lines = []
            for i in range(5):
                y = i * 18
                height = 4 if i == 1 else 12
                lines.append(f'<TextLine id="l{i}"><Coords points="5,{y} 180,{y} '
                             f'180,{y + height} 5,{y + height}"/></TextLine>')
            (tmp_path / "a.xml").write_text(
                '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
                '<Page imageFilename="a.jpg" imageWidth="200" imageHeight="100"><TextRegion>'
                + "".join(lines) + '</TextRegion></Page></PcGts>')
            result = review.build(tmp_path, tmp_path / "out", pages=1)
            self.assertEqual([e["line_index"] for e in result["entries"]], [0, 1, 2, 4])
            self.assertEqual([e["line_index"] for e in result["entries"]
                              if e["low_resolution_example"]], [1])
