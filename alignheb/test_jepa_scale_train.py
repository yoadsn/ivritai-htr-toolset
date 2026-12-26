import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from alignheb import jepa_scale_train as scale
from alignheb import jepa_v3_train as original


class Windows:
    def _batch(self, n, rng):
        values = rng.random(n, dtype=np.float32)
        images = np.broadcast_to(values[:, None, None, None], (n, 1, 96, 384)).copy()
        return images, [{} for _ in range(n)]


class Synthetic:
    def batch(self, n, rng):
        return np.broadcast_to(rng.random(n, dtype=np.float32)[:, None, None, None],
                               (n, 1, 96, 384)).copy()


def masks(images, rng):
    return rng.integers(0, 56, size=(len(images), 3), dtype=np.int64)


def objective(model, teacher, x, hidden, mode, generator, reg_weight):
    assert teacher is None and mode == 'sphere'
    reg = torch.rand((), generator=generator)
    prediction = (model.weight.flatten()[0] - x.mean() - hidden.float().mean() / 100).square()
    return prediction + reg_weight * reg, prediction.detach(), reg.detach()


class ScaleTrainTest(unittest.TestCase):
    def test_real_matches_original_and_continues_at_milestone(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(scale.v3, 'build_model', lambda: torch.nn.Linear(1, 1)), \
             patch.object(scale.v3, 'sample_masks', masks), \
             patch.object(scale, 'objective', objective), \
             patch.object(original, 'objective', objective), \
             patch.object(scale, 'MILESTONES', (2,)):
            reference = original.train(Windows(), 'sphere', steps=3, device='cpu')
            summary = scale.train(Windows(), 'real', steps=3, device='cpu',
                                  output=tmp, summary_dir=tmp)
            checkpoint = torch.load(Path(tmp) / 'real-731-3.pt', weights_only=True)
            for key in reference['model']:
                self.assertTrue(torch.equal(reference['model'][key], checkpoint['model'][key]))
                self.assertTrue(torch.equal(checkpoint['model'][key], checkpoint['teacher'][key]))
            self.assertTrue((Path(tmp) / 'real-731-2.pt').exists())
            self.assertEqual(summary['source_counts'], {'real': 24, 'synthetic': 0})
            self.assertEqual(checkpoint['config']['steps'], 3)

    def test_mixed_and_synthetic_counts(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(scale.v3, 'build_model', lambda: torch.nn.Linear(1, 1)), \
             patch.object(scale.v3, 'sample_masks', masks), \
             patch.object(scale, 'objective', objective):
            for arm, counts in [('mixed', {'real': 4, 'synthetic': 4}),
                                ('synthetic', {'real': 0, 'synthetic': 8})]:
                result = scale.train(Windows(), arm, steps=1, device='cpu',
                                     synthetic=Synthetic(), output=tmp, summary_dir=tmp)
                self.assertEqual(result['source_counts'], counts)
                self.assertTrue((Path(tmp) / f'{arm}-731-1.pt').exists())
                self.assertTrue(all(result['finite_checks'].values()))


if __name__ == '__main__':
    unittest.main()
