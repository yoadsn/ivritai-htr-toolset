import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from alignheb import jepa_long_train as long
from alignheb.jepa_scale_augment import scale_windows


class Windows:
    def _batch(self, n, rng):
        return rng.random((n, 1, long.v3.HEIGHT, long.v3.WIDTH), dtype=np.float32), []


class Synthetic:
    def batch(self, n, rng):
        return rng.random((n, 1, long.v3.HEIGHT, long.v3.WIDTH), dtype=np.float32)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(272))

    def predict(self, x, hidden):
        return self.weight.expand(x.shape[0], hidden.shape[1], -1) * x.mean((1, 2, 3))[:, None, None]


def objective(model, teacher, x, hidden, mode, rng, weight):
    value = model.predict(x, hidden).square().mean()
    return value, value, value.new_zeros(())


def masks(images, rng):
    return rng.integers(0, long.v3.TOKENS, (len(images), 3))


class ScaleAugmentTests(unittest.TestCase):
    def test_baseline_anchor_and_no_wrap(self):
        class Fixed:
            def __init__(self):
                self.values = iter([1.1, .8])

            def normal(self, *_):
                return next(self.values)

        image = np.zeros((1, 1, 96, 384), dtype=np.float32)
        image[0, 0, 71, :] = 1
        image[0, 0, 10, 0] = 1
        out = scale_windows(image, .125, Fixed())
        self.assertEqual(out[0, 0, :, 192].argmax(), 71)
        self.assertEqual(out[0, 0, 22, -1], 0)
        self.assertTrue(0 <= out.min() <= out.max() <= 1)

    def test_scaled_resume_and_warm_start_guard(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(long.v3, 'build_model', Tiny), \
             patch.object(long.v3, 'sample_masks', masks), \
             patch.object(long, 'objective', objective):
            root = Path(tmp)
            callbacks = []

            def run(folder, steps, **kwargs):
                path = root / folder
                return long.train(Windows(), 'jepa', steps=steps, device='cpu', synthetic=Synthetic(),
                                  output=path, summary_dir=path, **kwargs)

            def callback(step, latest, milestone, summary):
                self.assertTrue(latest.exists() and summary.exists())
                self.assertTrue(milestone is None or milestone.exists())
                callbacks.append(step)

            run('source', 1)
            source = root / 'source' / 'jepa-731-1.pt'
            run('full', 2, scale_sigma=.125, warm_start=source, on_checkpoint=callback)
            run('resume', 1, scale_sigma=.125, warm_start=source)
            run('resume', 2, scale_sigma=.125, warm_start=source)
            a = torch.load(root / 'full' / 'jepa-731-latest.pt', weights_only=False)
            b = torch.load(root / 'resume' / 'jepa-731-latest.pt', weights_only=False)
            self.assertEqual(callbacks, [1, 2])
            self.assertEqual(a['digest'], b['digest'])
            self.assertEqual(a['augmentation_rng'], b['augmentation_rng'])
            self.assertTrue(all(torch.equal(a['model'][k], b['model'][k]) for k in a['model']))
            with self.assertRaisesRegex(ValueError, 'warm_start_sha256'):
                run('resume', 2, scale_sigma=.125)

    def test_old_checkpoint_resumes_without_augmentation(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(long.v3, 'build_model', Tiny), \
             patch.object(long.v3, 'sample_masks', masks), \
             patch.object(long, 'objective', objective):
            root = Path(tmp)
            kwargs = dict(device='cpu', synthetic=Synthetic(), output=root, summary_dir=root)
            long.train(Windows(), 'jepa', steps=1, **kwargs)
            path = root / 'jepa-731-latest.pt'
            state = torch.load(path, weights_only=False)
            for key in ('scale_sigma', 'augmentation_seed', 'checkpoint_every', 'warm_start_sha256'):
                del state['config'][key]
            del state['augmentation_rng']
            torch.save(state, path)
            self.assertEqual(long.train(Windows(), 'jepa', steps=2, **kwargs)['config']['steps'], 2)

    def test_explicit_missing_cache_is_not_built(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(long, 'build_cache', side_effect=AssertionError('unexpected cache build')):
            with self.assertRaises(FileNotFoundError):
                long.main(['--arm', 'jepa', '--cache-dir', str(Path(tmp) / 'missing')])

    def test_invalid_sigma_rejected(self):
        image = np.zeros((1, 1, 96, 384), dtype=np.float32)
        for sigma in (-1, 1.01, float('nan'), float('inf')):
            with self.subTest(sigma=sigma):
                with self.assertRaises(ValueError):
                    scale_windows(image, sigma, np.random.default_rng(1))
                with self.assertRaises(ValueError):
                    long.train(Windows(), 'jepa', scale_sigma=sigma)
                with self.assertRaises(SystemExit):
                    long.main(['--arm', 'jepa', '--scale-sigma', str(sigma)])
