import unittest

import numpy as np
from PIL import Image

from alignheb import encoder, visual
from alignheb.transfer import localization


class EncoderTests(unittest.TestCase):
    def test_pairing_changes_reference_only(self):
        train, held = encoder.split_fonts()
        self.assertFalse({f["path"] for f in train} & {f["path"] for f in held})
        same, cross = [visual.experiment_page(42, 0, 2.5, .2, pairing) for pairing in ("same", "held")]
        for key in ("source_font", "transcript", "lines", "gt_spans"):
            self.assertEqual(same[key], cross[key])
        self.assertEqual(same["reference_font"], same["source_font"])
        self.assertNotEqual(cross["reference_font"], cross["source_font"])
        if encoder.CHECKPOINT.exists():
            self.assertIn("paired_dtw", cross["results"])

    @unittest.skipUnless(encoder.CHECKPOINT.exists(), "Train the paired encoder first")
    def test_dense_local_descriptors(self):
        im = np.full((24, 160), 255, np.uint8)
        original = encoder.describe(Image.fromarray(im))
        im[:, -12:] = 0
        changed = encoder.describe(Image.fromarray(im))
        self.assertEqual(changed.shape, (40, 64))
        np.testing.assert_allclose(np.linalg.norm(changed, axis=1), 1, atol=1e-5)
        self.assertGreater(np.linalg.norm(original[0]-changed[0]), .1)
        np.testing.assert_allclose(original[10:], changed[10:], atol=1e-6)

    def test_localization_uses_row_minima_and_excludes_unmatched(self):
        result = {"nearest": [0, 3, 2, 3], "seams": [.5], "word_edges": [0, .5, 1]}
        self.assertEqual(localization(result, [[0, 1], None]), {"hits": 1, "rows": 2})
