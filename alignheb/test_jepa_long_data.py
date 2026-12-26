import unittest
from unittest.mock import patch

import numpy as np

from alignheb import jepa_long_data as long
from alignheb import jepa_scale_data as scale


class StrongSyntheticTests(unittest.TestCase):
    def test_overlap_preserves_both_glyphs_and_clips(self):
        canvas = np.zeros((3, 4), dtype=np.uint8)
        long._composite(canvas, np.full((3, 3), 200, np.uint8), -1, 0)
        self.assertTrue(long._composite(canvas, np.full((2, 3), 100, np.uint8), 1, 1))
        np.testing.assert_array_equal(canvas, [[200, 200, 0, 0],
                                               [200, 200, 100, 100],
                                               [200, 200, 100, 100]])

    def test_contract_splits_and_reproducibility(self):
        train = long.StrongSynthetic("train")
        heldout = long.StrongSynthetic("heldout")
        self.assertEqual(train.writers, scale.Synthetic("train").writers)
        self.assertEqual(heldout.writers, scale.Synthetic("heldout").writers)
        self.assertFalse(set(train.writers) & set(heldout.writers))
        a = train.batch(32, np.random.default_rng(345))
        writers, flags = train.last_writers[:], train.last_flags[:]
        b = train.batch(32, np.random.default_rng(345))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(writers, train.last_writers)
        self.assertEqual(flags, train.last_flags)
        self.assertEqual(a.shape, (32, 1, 96, 384))
        self.assertEqual(a.dtype, np.float32)
        self.assertGreater(a.max(), 0)
        self.assertGreaterEqual(a.min(), 0)
        self.assertLessEqual(a.max(), 1)
        self.assertEqual(train.batch(0, np.random.default_rng()).shape, (0, 1, 96, 384))
        self.assertEqual(train.last_writers, [])
        self.assertEqual(train.last_flags, [])
        for n in (-1, 1.5):
            with self.assertRaises(ValueError):
                train.batch(n, np.random.default_rng())
        with self.assertRaises(ValueError):
            long.StrongSynthetic("invalid")

    def test_composites_overlap_and_tracks_diversity(self):
        # Deliberately wide glyphs make actual intersecting pixels inevitable;
        # max composition must preserve existing ink rather than overwrite it.
        glyphs = {c: (np.full((20, 25), 200, np.uint8), 0, -20, 10)
                  for c in long.ALPHABET}
        with patch.object(long, "_glyphs", return_value=glyphs):
            generator = long.StrongSynthetic("train")
            images = generator.batch(120, np.random.default_rng(91))
        flags = generator.last_flags
        self.assertTrue(any(f["overlap"] for f in flags))
        self.assertTrue(any(f["clean"] for f in flags))
        self.assertTrue(any(f["strikeover"] for f in flags))
        self.assertEqual({f["strike_style"] for f in flags if f["strikeover"]},
                         {"single", "double", "scribble"})
        self.assertTrue(all(not f["strikeover"] and not f["noise"] for f in flags if f["clean"]))
        self.assertTrue(np.isfinite(images).all())


if __name__ == "__main__":
    unittest.main()
