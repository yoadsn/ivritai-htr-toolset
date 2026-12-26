import base64
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from alignheb.preprocess import make_strip


def decode(url):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))


class StripTests(unittest.TestCase):
    def test_rtl_order_no_mirror_and_clean_polygon(self):
        im = Image.new("L", (100, 60), 255)
        draw = ImageDraw.Draw(im)
        draw.rectangle((15, 16, 20, 24), fill=0)
        draw.rectangle((65, 36, 70, 44), fill=0)
        # A dark page mark outside the polygon must not leak into either tile.
        draw.rectangle((10, 8, 90, 9), fill=0)
        lines = [
            {"line_id": "one", "order": 1, "baseline_px": [[10, 20], [40, 20]],
             "polygon_px": [[10, 10], [40, 10], [40, 30], [10, 30]]},
            {"line_id": "two", "order": 2, "baseline_px": [[90, 40], [60, 40]],
             "polygon_px": [[60, 30], [90, 30], [90, 50], [60, 50]]},
        ]
        result = make_strip(im, lines, height=25, gap=7)
        a, b = result["lines"]
        self.assertGreater(a["x"], b["x"])
        self.assertEqual(a["x"], b["width"] + 7)
        self.assertEqual(result["height"], 25)
        self.assertIn("grayscale", result["ink_source"])
        for tile in (a, b):
            pixels = decode(tile["gray"])
            # Both marks are toward the left in the source; neither is mirrored.
            self.assertLess(np.argwhere(pixels < 100)[:, 1].mean(), pixels.shape[1] / 2)
            self.assertEqual(int(pixels[0].min()), 255)
        strip = decode(result["gray"])
        self.assertTrue(np.all(strip[:, b["width"]:a["x"]] == 255))

    def test_predicted_alpha_and_empty_page(self):
        im = Image.new("L", (40, 40), 255)
        line = {"line_id": "one", "order": 1, "baseline_px": [[5, 20], [35, 20]],
                "polygon_px": [[5, 10], [35, 10], [35, 30], [5, 30]]}
        alpha = np.ones((20, 20), dtype=np.float32)
        result = make_strip(im, [line], alpha, height=32)
        self.assertIn("predicted", result["ink_source"])
        self.assertLess(decode(result["ink"]).mean(), 50)
        empty = make_strip(im, [], height=25)
        self.assertEqual((empty["width"], empty["height"]), (1, 25))


if __name__ == "__main__":
    unittest.main()
