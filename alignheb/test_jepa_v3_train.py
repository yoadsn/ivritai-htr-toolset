import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from alignheb import jepa_v3_train as train


class FakeSource:
    def __init__(self, split):
        self.lines = [
            {'page': split, 'id': 'long', 'width': 400, 'offset': 0},
            {'page': split, 'id': 'short', 'width': 100, 'offset': 192 * 400},
        ]
        self.ink = np.arange(192 * 500, dtype=np.float32) / (192 * 500)

    def __len__(self):
        return len(self.lines)


def fake_normalize(strip, page=None, line_id=None):
    return strip[:96].copy(), {'page': page, 'line_id': line_id}


class TrainingTest(unittest.TestCase):
    @unittest.skipUnless((train.OUTPUT / 'cache.json').exists(), 'real v3 cache unavailable')
    def test_real_cache_isolation_and_count(self):
        metadata = __import__('json').loads((train.OUTPUT / 'cache.json').read_text())
        windows = [train.Windows(split) for split in train.SPLITS]
        self.assertEqual(sum(map(len, windows)), len(metadata['lines']))
        pages = [set(w.pages) for w in windows]
        for i in range(len(pages)):
            for j in range(i):
                self.assertFalse(pages[i] & pages[j])
        for w in windows:
            self.assertGreater(len(w), 0)
            self.assertTrue(np.isfinite(w.batch(2, np.random.default_rng(731))).all())

    def test_cache_counts_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(train, 'V2Windows', FakeSource), patch.object(train, 'normalize', fake_normalize):
                metadata = train.build_cache(tmp)
            self.assertEqual(metadata['skipped'], dict.fromkeys(train.SPLITS, 1))
            self.assertEqual(len(metadata['lines']), 3)
            for split in train.SPLITS:
                windows = train.Windows(split, tmp)
                self.assertEqual(len(windows), 1)
                self.assertEqual(windows.pages.tolist(), [split])
                image = windows.window(0, np.random.default_rng(1))
                self.assertEqual(image.shape, (1, 96, 384))
                self.assertEqual(image.dtype, np.float32)
                np.testing.assert_array_equal(image[0], FakeSource(split).ink[:192 * 400].reshape(192, 400)[:96, 8:392])
                self.assertEqual(windows.batch(2, np.random.default_rng(2)).shape, (2, 1, 96, 384))

    def test_actual_training_finite_and_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(train, 'V2Windows', FakeSource), patch.object(train, 'normalize', fake_normalize):
                train.build_cache(tmp)
            windows = train.Windows('train', tmp)
            torch.set_num_threads(2)
            results = [train.train(windows, mode, steps=1, batch_size=2, device='cpu')
                       for mode in ('ema', 'sphere', 'sphere_ema')]
            for result in results:
                self.assertTrue(np.isfinite(result['history'][0]['loss']))
                self.assertTrue(all(torch.isfinite(t).all() for t in result['model'].values()))
                self.assertTrue(all(torch.isfinite(t).all() for t in result['teacher'].values()))
            self.assertEqual(results[0]['mask_audit'], results[1]['mask_audit'])
            self.assertEqual(results[1]['mask_audit'], results[2]['mask_audit'])
            self.assertTrue(all(torch.equal(results[1]['model'][k], results[1]['teacher'][k])
                                for k in results[1]['model']))
            self.assertTrue(any(not torch.equal(results[0]['model'][k], results[0]['teacher'][k])
                                for k in results[0]['model']))


if __name__ == '__main__':
    unittest.main()
