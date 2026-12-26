import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch

from alignheb import jepa_align, jepa_v3
from alignheb.benchmark_jepa_scale_stress import conditions, warp


class ScaleStressTests(unittest.TestCase):
    def test_identity_and_horizontal_canvas(self):
        ink = np.zeros((96, 40), np.float32)
        ink[40:70, 0:3] = 1
        ink[40:70, -3:] = 1
        identity, info = warp(ink, 1, 1)
        np.testing.assert_array_equal(identity, ink)
        self.assertEqual(info['clipped_ink'], 0)
        for scale in (.75, 1.25):
            result, info = warp(ink, scale, 1)
            self.assertEqual(result.shape, (96, round(40 * scale)))
            self.assertGreater(result[:, 0].max(), 0)
            self.assertGreater(result[:, -1].max(), 0)
            self.assertEqual(info['clipped_ink'], 0)

    def test_clipping_is_measured(self):
        ink = np.ones((96, 10), np.float32)
        result, info = warp(ink, 1, 1.25)
        self.assertEqual(result.shape, ink.shape)
        self.assertGreater(info['clipped_pixels'], 0)
        self.assertAlmostEqual(info['expanded_ink'],
                               float(result.sum()) + info['clipped_ink'])

    def test_describe_normalized_matches_historical_entry(self):
        image = Image.new('L', (90, 50), 'white')
        ImageDraw.Draw(image).rectangle((10, 12, 75, 35), fill=0)
        torch.manual_seed(1)
        model = jepa_v3.build_model().eval()
        direct = jepa_align.describe_rows(image, model, height=96)
        normalized = jepa_align.describe_ink_rows(jepa_align.normalize96(image), model)
        np.testing.assert_array_equal(direct, normalized)

    def test_balanced_conditions(self):
        variants = conditions([.125, .25])
        self.assertEqual(len(variants), 13)
        for _, x, y in variants:
            self.assertTrue(any(abs(a - (2 - x)) < 1e-9 and abs(b - (2 - y)) < 1e-9
                                for _, a, b in variants))


if __name__ == '__main__':
    unittest.main()
