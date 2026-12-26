import unittest

import numpy as np
import torch

from alignheb.jepa import FLANK, PATCH, WIDTHS, StrokeEncoder, parts, split


class StrokeTests(unittest.TestCase):
    def test_target_pixels_cannot_reach_context(self):
        for width in WIDTHS:
            x = np.zeros((2, 32, (2*FLANK + width)*PATCH), np.uint8)
            x[1, :, FLANK*PATCH:(FLANK+width)*PATCH] = 255
            context, hidden = parts(x, width, "cpu")
            self.assertTrue(torch.equal(context[0], context[1]))
            self.assertTrue(torch.all(hidden[0] == 0))
            self.assertTrue(torch.all(hidden[1] == 1))

    def test_target_has_no_context_or_batch_statistics(self):
        encoder = StrokeEncoder().train()
        x = torch.randn(2, 5, 32, PATCH)
        x[1, 1] = x[0, 2]
        z = encoder(x)
        torch.testing.assert_close(z[0, 2], z[1, 1])

    def test_holdout_series(self):
        self.assertEqual(split("0102_let7"), "other")
        self.assertEqual(split("0081_IMG"), "later")
        self.assertEqual(split("0001_IMG"), "train")
