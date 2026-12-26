import unittest

import numpy as np

from alignheb import control
from alignheb.encoder import split_fonts
from alignheb.jepa_scale_data import ALPHABET, Synthetic


class SyntheticTests(unittest.TestCase):
    def test_writer_split_matches_encoder(self):
        train, held = split_fonts()
        a, b = Synthetic("train"), Synthetic("heldout")
        self.assertEqual(a.writers, [f["id"] for f in train])
        self.assertEqual(b.writers, [f["id"] for f in held])
        self.assertEqual((len(a.writers), len(b.writers)), (92, 20))
        self.assertFalse(set(a.writers) & set(b.writers))
        self.assertEqual(set(ALPHABET), control.LETTERS)

    def test_deterministic_batches_and_writer_tracking(self):
        for split in ("train", "heldout"):
            a, b = Synthetic(split), Synthetic(split)
            x = a.batch(12, np.random.default_rng(9))
            y = b.batch(12, np.random.default_rng(9))
            np.testing.assert_array_equal(x, y)
            self.assertEqual(a.last_writers, b.last_writers)
            self.assertEqual(len(a.last_writers), 12)
            self.assertTrue(set(a.last_writers) <= set(a.writers))
            self.assertEqual(x.shape, (12, 1, 96, 384))
            self.assertEqual(x.dtype, np.float32)
            self.assertTrue(np.isfinite(x).all())
            self.assertGreaterEqual(x.min(), 0)
            self.assertLessEqual(x.max(), 1)
            self.assertTrue((x.sum(axis=(1, 2, 3)) > 0).all())
            self.assertEqual(a.batch(0, np.random.default_rng(1)).shape, (0, 1, 96, 384))
            self.assertEqual(a.last_writers, [])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Synthetic("test")
        with self.assertRaises(ValueError):
            Synthetic("train").batch(-1, np.random.default_rng(1))


if __name__ == "__main__":
    unittest.main()
