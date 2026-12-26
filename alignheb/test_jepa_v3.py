import copy
import unittest

import numpy as np
import torch

from alignheb import jepa_v3 as v3
from alignheb import jepa_v3_review as review


class MaskTests(unittest.TestCase):
    def test_grid_geometry(self):
        self.assertEqual((v3.HEIGHT, v3.WIDTH, v3.PATCH, v3.ROWS, v3.COLS),
                         (96, 384, 28, 4, 14))
        self.assertEqual(v3.TARGETS, 3)

    def test_groups_and_ink(self):
        images = np.zeros((50, 1, 96, 384), np.float32)
        # Every patch has just one ink pixel, including low-total-mass patches.
        images[:, :, ::v3.PATCH, ::v3.PATCH] = .21
        masks = v3.sample_masks(images, np.random.default_rng(4))
        self.assertEqual(masks.shape, (50, 3))
        self.assertEqual(masks.dtype, np.int64)
        self.assertTrue(np.array_equal(masks, v3.sample_masks(images, np.random.default_rng(4))))
        found_domino = False
        for row in masks:
            self.assertEqual(len(set(row)), 3)
            for i in row:
                r, c = divmod(int(i), v3.COLS)
                y, x = r * v3.PATCH - v3.PAD_Y, c * v3.PATCH - v3.PAD_X
                self.assertGreaterEqual(y, 0)
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(y + v3.PATCH, v3.HEIGHT)
                self.assertLessEqual(x + v3.PATCH, v3.WIDTH)
            points = {(int(i) // v3.COLS, int(i) % v3.COLS) for i in row}
            while points:
                stack = [points.pop()]
                component = []
                while stack:
                    p = stack.pop()
                    component.append(p)
                    adjacent = {q for q in points if max(abs(p[0]-q[0]), abs(p[1]-q[1])) <= 1}
                    points -= adjacent
                    stack.extend(adjacent)
                self.assertLessEqual(len(component), 2)
                if len(component) == 2:
                    found_domino = True
                    self.assertEqual(sum(abs(a-b) for a, b in zip(*component)), 1)
        self.assertTrue(found_domino)

    def test_stochastic_ink_quota_and_boundary(self):
        x = np.zeros((400, 1, v3.HEIGHT, v3.WIDTH), np.float32)
        x[:, 0, v3.PATCH-v3.PAD_Y:2*v3.PATCH-v3.PAD_Y, :] = .3
        masks = v3.sample_masks(x, np.random.default_rng(8))
        counts = (masks // v3.COLS < 2).sum(axis=1)
        self.assertEqual(set(counts), {2, 3})
        self.assertAlmostEqual(counts.mean() / 3, .85, delta=.04)
        for mask, count in zip(masks, counts):
            if count == 2:
                self.assertTrue(np.all(mask[mask // v3.COLS >= 2] // v3.COLS == 2))

    def test_sparse_ink_and_blank(self):
        x = np.zeros((2, 1, 96, 384), np.float32)
        x[0, 0, ::16, ::16] = .21
        masks = v3.sample_masks(x, np.random.default_rng(8))
        padded = np.pad(x[0, 0], ((v3.PAD_Y, v3.PAD_Y), (v3.PAD_X, v3.PAD_X)))
        ink = (padded.reshape(v3.ROWS, v3.PATCH, v3.COLS, v3.PATCH).max((1, 3)) > .2).ravel()
        self.assertGreaterEqual(ink[masks[0]].sum(), 2)
        self.assertEqual(len(set(masks[1])), 3)

    def test_review_stats_use_actual_patch_geometry(self):
        image = np.zeros((v3.HEIGHT, v3.WIDTH), np.float32)
        image[20:48, 24:52] = 1
        stats = review.mask_stats(image, [v3.COLS + 1, v3.COLS + 3, 2 * v3.COLS + 5],
                                  v3.PATCH, v3.COLS, v3.PAD_Y, v3.PAD_X)
        self.assertEqual(stats['ink_patches'], 1)
        self.assertEqual(stats['ink_fraction'], 1)

    def test_unpadded_24_option(self):
        image = np.ones((1, 1, 96, 384), np.float32)
        hidden = v3.sample_masks(image, np.random.default_rng(12), patch=24)
        self.assertEqual(hidden.shape, (1, 3))
        self.assertTrue(np.all(hidden < 64))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(2)
        self.model = v3.ContextJEPA(dim=32, depth=1, heads=4).eval()

    def test_isolation_and_teacher(self):
        x = torch.randn(1, 1, 96, 384)
        hidden = torch.tensor([[v3.COLS + 3, 2 * v3.COLS + 10]])
        altered = x.clone()
        for i in hidden[0]:
            r, c = divmod(int(i), v3.COLS)
            y, x0 = r*v3.PATCH-v3.PAD_Y, c*v3.PATCH-v3.PAD_X
            altered[:, :, y:y+v3.PATCH, x0:x0+v3.PATCH] += 100
        torch.testing.assert_close(self.model.predict(x, hidden), self.model.predict(altered, hidden))
        self.assertEqual(tuple(self.model.encode(x).shape), (1, 56, 32))
        self.assertEqual(tuple(self.model.predict(x, hidden).shape), (1, 2, 32))
        self.assertFalse(torch.allclose(self.model.encode(x), self.model.encode(altered)))

    def test_projection_uses_only_internal_padding(self):
        x = torch.randn(1, 1, 96, 384)
        projected = self.model.patch(x)
        expected = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, (4, 4, 8, 8)),
            self.model.patch.weight, self.model.patch.bias, stride=28)
        self.assertEqual(tuple(projected.shape), (1, 32, 4, 14))
        torch.testing.assert_close(projected, expected)

    def test_relative_translation_and_query_communication(self):
        ids = torch.tensor([[v3.COLS + 4, v3.COLS + 8, 2 * v3.COLS + 5]])
        tokens = torch.randn(1, 3, 32)
        torch.testing.assert_close(self.model._encode(tokens, ids),
                                   self.model._encode(tokens, ids + 3))
        q = torch.randn(1, 3, 32, requires_grad=True)
        out = self.model.query_block(q, ids)
        grad = torch.autograd.grad(out[0, 0, 0], q)[0]
        self.assertGreater(grad[0, 1].abs().sum().item(), 0)
        cross = self.model.cross
        torch.testing.assert_close(cross(q, tokens, ids, ids),
                                   cross(q, tokens, ids + 3, ids + 3))

    def test_baseline_and_predictor_order(self):
        positions = []
        handle = self.model.vertical.register_forward_pre_hook(
            lambda module, args: positions.append(args[0].detach().clone()))
        self.model._position(torch.tensor([[0, 2 * v3.COLS + 3]]))
        handle.remove()
        torch.testing.assert_close(positions[0].squeeze(-1),
                                   torch.tensor([[(5.5 - 71) / 96, (61.5 - 71) / 96]]))
        calls = []
        cross = self.model.cross.register_forward_hook(lambda *args: calls.append('cross'))
        query = self.model.query_block.register_forward_hook(lambda *args: calls.append('query'))
        self.model.predict(torch.randn(1, 1, 96, 384), torch.tensor([[1, 20]]))
        cross.remove()
        query.remove()
        self.assertEqual(calls, ['cross', 'query'])

    def test_objective_backward(self):
        # SUSReg's Gaussian approximation requires the v2 default dimension.
        model = v3.ContextJEPA(dim=272, depth=1, heads=8)
        teacher = copy.deepcopy(model).requires_grad_(False)
        x = torch.rand(1, 1, 96, 384)
        hidden = torch.tensor([[15, 20, 33]])
        for mode in ('ema', 'sphere', 'sphere_ema'):
            model.zero_grad()
            loss, prediction, reg = v3.objective(model, teacher, x, hidden, mode,
                                                 torch.Generator().manual_seed(1))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(model.patch.weight.grad)
            self.assertIsNone(teacher.patch.weight.grad)
            self.assertTrue(torch.isfinite(prediction))
            self.assertTrue(torch.isfinite(reg))


if __name__ == '__main__':
    unittest.main()
