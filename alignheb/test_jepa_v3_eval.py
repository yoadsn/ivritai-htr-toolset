import unittest
from unittest.mock import patch

import numpy as np
import torch

from alignheb import jepa_v3_eval as ev


class EvaluationTests(unittest.TestCase):
    def test_isolation_and_matched_choices(self):
        images = np.zeros((5, 1, ev.HEIGHT, ev.WIDTH), np.float32)
        pos = ev.COLS + 3
        y0, y1, x0, x1 = ev.patch_bounds(pos)
        for i in range(5):
            images[i, 0, y0:y1, x0:x1] = (i + 1) / 10
            images[i, 0, 0, 0] = 1
        records = [(i, 0, pos, (i + 1) / 10) for i in range(5)]
        isolated = ev.isolated(images, records)
        self.assertTrue(np.all(isolated[:, :, 0, 0] == 0))
        np.testing.assert_array_equal(isolated[:, :, y0:y1, x0:x1], images[:, :, y0:y1, x0:x1])

    def test_interpolation_cannot_read_any_hidden_patch(self):
        images = np.random.default_rng(2).random((1, 1, ev.HEIGHT, ev.WIDTH), dtype=np.float32)
        masks = np.array([[ev.COLS + 4, ev.COLS + 5, 2 * ev.COLS + 4]])
        rec = [(0, 0, masks[0, 0], .5)]
        expected = ev.interpolate(images, masks, rec)[0]
        changed = images.copy()
        for pos in masks[0]:
            y0, y1, x0, x1 = ev.patch_bounds(pos)
            changed[0, 0, y0:y1, x0:x1] = 100
        np.testing.assert_array_equal(expected, ev.interpolate(changed, masks, rec)[0])

    def test_ties_and_page_bootstrap(self):
        np.testing.assert_allclose(ev.accuracy([[1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1]]), [.5, 0, .25])
        summary = ev.page_summary([0, 1, 1], ['a', 'a', 'b'], 1)
        self.assertEqual(summary['mean'], .75)
        self.assertEqual(summary, ev.page_summary([0, 1, 1], ['a', 'a', 'b'], 1))

    def test_sampler_shapes_and_ink_candidates(self):
        rng = np.random.default_rng(123)
        images = rng.random((12, 1, ev.HEIGHT, ev.WIDTH), dtype=np.float32)
        pages = np.arange(len(images)).astype(str)
        masks, records, valid, choices = ev.prepare(images, pages, rng)
        self.assertEqual(masks.shape, (12, 3))
        self.assertGreater(len(valid), 0)
        for index, choice in zip(valid, choices):
            self.assertEqual(index, choice[0])
            self.assertEqual(len({records[j][0] for j in choice}), 4)
            self.assertEqual(len({records[j][2] for j in choice}), 1)

    def test_collapse_constant(self):
        x = np.ones((5, ev.TOKENS, 3))
        result = ev.collapse(x)
        self.assertEqual(result['effective_rank_mean'], 0.)
        self.assertAlmostEqual(result['same_position_cosine_mean'], 1.)

    def test_evaluate_with_frozen_dummy_models(self):
        class Dummy(torch.nn.Module):
            def encode(self, x):
                value = x.mean(dim=(1, 2, 3))
                return torch.stack((value, value + 1), dim=-1)[:, None, :].expand(-1, ev.TOKENS, -1)

            def predict(self, x, hidden):
                return self.encode(x)[:, :hidden.shape[1]]

        rng = np.random.default_rng(8)
        images = rng.random((12, 1, ev.HEIGHT, ev.WIDTH), dtype=np.float32)
        pages = np.arange(12).astype(str)
        data = ev.make_data(images, pages, 4)
        report = ev.evaluate(Dummy(), Dummy(), data, 'cpu', 6, 5)
        self.assertGreater(report['retrieval']['n'], 0)
        self.assertEqual(report['retrieval']['candidates'], 4)
        self.assertIn('shuffled_context', report['retrieval']['paired_model_minus'])
        self.assertNotIn('random', report['retrieval']['scores'])

    def test_random_model_is_seeded_independent_teacher_without_checkpoint(self):
        with patch.object(ev.torch, 'load', side_effect=AssertionError('checkpoint accessed')):
            model, teacher = ev.load_models('random')
            other, _ = ev.load_models('random')
        for a, b, c in zip(model.parameters(), teacher.parameters(), other.parameters()):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a, c))
            self.assertNotEqual(a.data_ptr(), b.data_ptr())


if __name__ == '__main__':
    unittest.main()
