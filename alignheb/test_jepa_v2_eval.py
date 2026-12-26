import unittest

import numpy as np
import torch

from alignheb import jepa_v2_eval as ev


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoded = []
        self.hidden = []

    def encode(self, x):
        self.encoded.append(x.detach().cpu().numpy().copy())
        p = torch.nn.functional.avg_pool2d(x, 16, 16).flatten(2).transpose(1, 2)
        return torch.cat((p, p * 2), dim=-1)

    def predict(self, x, hidden):
        self.hidden.append(hidden.detach().cpu().numpy().copy())
        return torch.ones((len(x), hidden.shape[1], 2), device=x.device)


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.images = np.zeros((4, 1, 192, 384), np.float32)
        for i in range(4):
            self.images[i, 0, 96:112, 96:112] = .1 * (i + 1)
            self.images[i, 0, 96:112, 79] = i / 10
            self.images[i, 0, 96:112, 128] = i / 10
        self.widths = np.full(4, 384)
        self.pages = ["a", "a", "b", "c"]

    def test_ruling_is_only_added_and_respects_width(self):
        widths = np.array([120] * 4)
        ruled = ev.add_ruling(self.images, widths, self.rng)
        self.assertTrue(np.all(ruled >= self.images))
        np.testing.assert_array_equal(ruled[..., 120:], self.images[..., 120:])
        self.assertTrue(np.any(ruled > self.images))

    def test_candidate_encoding_has_identical_neutral_surround(self):
        model = FakeModel()
        result = ev.continuation(model, self.images, self.widths, self.pages, "cpu", 2, self.rng)
        self.assertEqual(result["n"], 4)
        expected = [r * 24 + c for r in (5, 6, 7) for c in (5, 6, 7)]
        for hidden in model.hidden:
            np.testing.assert_array_equal(hidden, np.tile(expected, (len(hidden), 1)))
        candidate_inputs = np.concatenate(model.encoded)
        surround = candidate_inputs.copy()
        surround[:, :, 96:112, 96:112] = 0
        self.assertFalse(surround.any())
        np.testing.assert_array_equal(candidate_inputs[:, :, 96:112, 96:112],
                                      self.images[:, :, 96:112, 96:112])

    def test_blank_targets_are_excluded(self):
        images = self.images.copy()
        images[0, :, 96:112, 96:112] = 0
        result = ev.continuation(FakeModel(), images, self.widths, self.pages, "cpu", 4, self.rng)
        self.assertEqual(result["n"], 3)

    def test_page_bootstrap_weights_pages_equally(self):
        result = ev.page_summary([1, 1, 0], ["a", "a", "b"], self.rng)
        self.assertEqual(result["mean"], .5)
        self.assertEqual(result["pages"], 2)

    def test_rank_across_images_not_positions(self):
        features = np.tile(np.arange(288)[None, :, None], (4, 1, 2)).astype(float)
        result = ev.effective_rank(features, self.widths)
        self.assertEqual(result["mean"], 0)

    def test_retrieval_ties_fractional(self):
        x = np.ones((4, 2))
        result = ev.retrieval(x, x, self.pages, self.rng)
        self.assertEqual(result["mean"], .25)

    def test_geometry_probe_and_width_mask(self):
        features = ev.patch_pixels(self.images)
        weights = ev.fit_probe(features, self.images, self.widths)
        score = ev.score_probe(weights, features, self.images, self.widths, self.pages, self.rng)
        self.assertTrue(np.isfinite(score["overall"]["mean"]))
        self.assertEqual(len(score["components"]), 5)
        self.assertEqual(ev.valid_positions(np.array([16])).sum(), 12)

    def test_ruling_affected_and_blank_skipped(self):
        images = self.images.copy()
        images[0] = 0
        ruled, affected = ev.add_ruling(images, self.widths, self.rng, return_affected=True)
        self.assertFalse(affected[0].any())
        np.testing.assert_array_equal(ruled[0], images[0])
        self.assertTrue(affected[1:].any())
        result = ev.ruling_displacement(ev.patch_pixels(images), ev.patch_pixels(ruled),
                                        affected, self.widths, self.pages, self.rng)
        self.assertGreater(result["n"], 0)


if __name__ == "__main__":
    unittest.main()
