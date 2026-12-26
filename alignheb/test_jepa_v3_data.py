import json
import unittest
from unittest.mock import patch

import numpy as np

from alignheb.jepa_v2_cache import CACHE
from alignheb.jepa_v3_data import normalize


class NormalizeTests(unittest.TestCase):
    def test_alignment_and_preservation(self):
        a = np.zeros((192, 120), np.float32)
        a[50:110, 15:40] = .7
        a[55:105, 70:95] = .45
        a[35, 20] = .3  # ascender
        a[125, 80] = .4  # descender
        a[115, :] = .15  # ruling, including spaces
        result, meta = normalize(a)
        self.assertEqual(result.shape[0], 96)
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(meta["body_top"], 24)
        self.assertAlmostEqual(meta["baseline"], 71)
        self.assertEqual(meta["baseline_source"], "fallback")
        self.assertAlmostEqual(meta["scale_x"], result.shape[1] / 120)
        self.assertGreater(result[:3].max(), 0)
        self.assertGreater(result[-3:].max(), 0)
        self.assertGreater(result[:, result.shape[1] // 2].max(), 0)
        self.assertGreater(len(np.unique(result)), 10)
        json.dumps(meta, allow_nan=False)

    def test_blank_skew_and_validation(self):
        blank, meta = normalize(np.zeros((192, 80), np.float32))
        self.assertEqual(blank.shape, (96, 40))
        self.assertFalse(blank.any())
        self.assertEqual(meta["scale_x"], .5)
        skew = np.zeros((192, 80), np.float32)
        for x in range(80):
            skew[35 + x // 4:45 + x // 4, x] = .6
        out, meta = normalize(skew)
        self.assertEqual(out.shape[0], 96)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(meta["body_top"], meta["baseline"])
        for bad in (np.zeros((0, 4)), np.array([[np.nan]]), np.array([[1.1]])):
            with self.assertRaises(ValueError):
                normalize(bad)

    def test_real_cached_strips(self):
        if not (CACHE / "cache.json").is_file() or not (CACHE / "ink.f32").is_file():
            self.skipTest("v2 cache not present")
        metadata = json.loads((CACHE / "cache.json").read_text())
        ink = np.memmap(CACHE / "ink.f32", dtype=np.float32, mode="r")
        lines = metadata["lines"]
        self.assertTrue(lines)
        for index in np.linspace(0, len(lines) - 1, min(8, len(lines)), dtype=int):
            line = lines[index]
            width = line["width"]
            start = line["offset"]
            source = ink[start:start + metadata["height"] * width].reshape(
                metadata["height"], width)
            out, info = normalize(source, line["page"], line["id"])
            self.assertEqual(out.shape[0], 96)
            self.assertGreater(out.shape[1], 0)
            self.assertTrue(np.isfinite(out).all())
            self.assertGreater(out.max(), 0)
            self.assertGreater(info["scale_x"], 0)
            self.assertEqual(info["baseline_source"], "page")
            self.assertEqual(info["baseline"], 71)
            json.dumps(info, allow_nan=False)

    def test_page_baseline_flattens_skew(self):
        image = np.zeros((100, 80), np.float32)
        baseline = 60 + np.arange(80) * .15
        for x, y in enumerate(baseline):
            y = int(round(y))
            image[y - 20:y + 1, x] = .5
            image[y - 1:y + 2, x] = 1
        with patch("alignheb.jepa_v3_data._baseline", return_value=baseline):
            out, info = normalize(image, "page", "line")
        self.assertEqual(info["baseline_source"], "page")
        for x in np.linspace(5, out.shape[1] - 6, 10, dtype=int):
            self.assertGreater(out[71, x], .8)
            self.assertLess(out[50, x], .7)


if __name__ == "__main__":
    unittest.main()
