import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from alignheb import jepa_scale_eval as scale
from alignheb import jepa_v3_eval as ev


class ScaleEvalTests(unittest.TestCase):
    def test_panel_seed_streams(self):
        class Windows:
            def __init__(self, split):
                self.split = split

        seen = {}
        class Synthetic:
            def __init__(self, split):
                self.last_writers = ['a', 'b']
                self.split = split

            def batch(self, count, rng):
                seen['synthetic'] = (self.split, rng.integers(2**32))
                return np.zeros((count, 1, ev.HEIGHT, ev.WIDTH), np.float32)

        def sample(windows, count, rng):
            seen[windows.split] = rng.integers(2**32)
            return np.zeros((count, 1, ev.HEIGHT, ev.WIDTH), np.float32), np.array(['a', 'b'])

        with patch('alignheb.jepa_v3_train.Windows', Windows), \
             patch('alignheb.jepa_scale_data.Synthetic', Synthetic), \
             patch.object(ev, 'sample_windows', side_effect=sample), \
             patch.object(ev, 'make_data', side_effect=lambda images, pages, seed: (images, pages, seed)):
            panels, _, unit = scale.panel_data(2, 731)
        real_rng = np.random.default_rng(731)
        self.assertEqual(seen['later'], real_rng.integers(2**32))
        self.assertEqual(seen['other'], real_rng.integers(2**32))
        self.assertEqual(seen['synthetic'], ('heldout', np.random.default_rng(10734).integers(2**32)))
        self.assertEqual([panels[x][2] for x in ('later', 'other', 'synthetic')], [732, 733, 734])
        self.assertEqual(unit, 'writer')

    def test_local_targets_and_probe_fit_train_only(self):
        rng = np.random.default_rng(4)
        images = rng.random((5, 1, ev.HEIGHT, ev.WIDTH), dtype=np.float32)
        targets, ink = scale.local_targets(images)
        self.assertEqual(targets.shape, (5, ev.TOKENS, 49))
        self.assertTrue(ink.all())
        features = targets.copy()
        probe = scale.fit_probe(features[:3], images[:3], ridge=.00001)
        result = scale.probe_score(probe, features[3:], images[3:])
        self.assertGreater(result['r2'], .9)
        self.assertEqual(result['ink_patches'], 2 * ev.TOKENS)
        zero = np.zeros_like(images[:1])
        self.assertIsNone(scale.probe_score(probe, features[:1], zero)['r2'])

    def test_paired_comparisons_match_units(self):
        units = np.array(['a', 'a', 'b'])
        raw = {('real', 731, 500, 'other'): (np.array([0., 1., 0.]), units),
               ('mixed', 731, 500, 'other'): (np.array([1., 1., 1.]), units),
               ('mixed', 731, 1000, 'other'): (np.array([1., 1., 0.]), units)}
        comp = scale.comparisons(raw, 731)
        self.assertEqual(comp['mixed-731-500']['other']['real_matched_step']['mean'], .75)
        self.assertEqual(comp['mixed-731-1000']['other']['step_500']['mean'], -.5)
        raw[('mixed', 731, 500, 'other')] = (np.zeros(3), np.array(['x', 'x', 'x']))
        with self.assertRaises(ValueError):
            scale.comparisons(raw, 731)

    def test_incremental_reports_preserve_other_runs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'out.json'
            scale.write_report(path, {'run_id': 'a', 'models': {'one': 1}})
            scale.write_report(path, {'run_id': 'b', 'models': {}})
            scale.write_report(path, {'run_id': 'a', 'models': {'one': 2}})
            runs = json.loads(path.read_text())['runs']
            self.assertEqual(runs['a']['models']['one'], 2)
            self.assertIn('b', runs)

    def test_default_lock_in_ignored_cache(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                path = Path('alignheb/jepa-scale-eval.json')
                scale.write_report(path, {'run_id': 'a'})
                self.assertTrue(Path('alignheb/.jepa/jepa-scale-eval.json.lock').exists())
                self.assertFalse(Path('alignheb/jepa-scale-eval.json.lock').exists())
            finally:
                os.chdir(previous)

    def test_evaluate_reuses_v3_scoring(self):
        class Dummy(torch.nn.Module):
            def encode(self, x):
                value = x.mean(dim=(1, 2, 3))
                return torch.stack((value, value + 1), -1)[:, None, :].expand(-1, ev.TOKENS, -1)
            def predict(self, x, hidden):
                return self.encode(x)[:, :hidden.shape[1]]
        rng = np.random.default_rng(8)
        images = rng.random((12, 1, ev.HEIGHT, ev.WIDTH), dtype=np.float32)
        data = ev.make_data(images, np.arange(12).astype(str), 4)
        features = ev.run_batches(Dummy(), 'encode', images, None, 'cpu', 4)
        probe = scale.fit_probe(features, images)
        actual, raw = scale.evaluate(Dummy(), Dummy(), data, 'cpu', 4, 5, probe)
        expected = ev.evaluate(Dummy(), Dummy(), data, 'cpu', 4, 5)
        self.assertEqual(actual['retrieval'], expected['retrieval'])
        self.assertEqual(actual['contextual_teacher_cosine'], expected['contextual_teacher_cosine'])
        self.assertEqual(len(raw[0]), actual['retrieval']['n'])

    def test_checkpoint_names_and_states(self):
        model = torch.nn.Linear(2, 2)
        checkpoint = {'model': model.state_dict(), 'teacher': model.state_dict()}
        with patch.object(scale.v3, 'build_model', side_effect=lambda: torch.nn.Linear(2, 2)), \
             patch.object(scale.torch, 'load', return_value=checkpoint) as load:
            student, teacher = scale.load_models('mixed', 731, 500)
        self.assertEqual(load.call_args.args[0], scale.CHECKPOINTS / 'mixed-731-500.pt')
        self.assertTrue(torch.equal(student.weight, teacher.weight))


if __name__ == '__main__':
    unittest.main()
