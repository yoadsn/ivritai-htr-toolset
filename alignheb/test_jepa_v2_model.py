import copy
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from alignheb import jepa_v2 as j


torch.set_num_threads(2)


class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = j.build_model().eval()
        self.x = torch.rand(1, 1, j.HEIGHT, j.WIDTH)
        self.hidden = torch.tensor([[3 * j.COLS + 4, 3 * j.COLS + 5]])

    def test_isolation_and_contextual_teacher(self):
        changed = self.x.clone()
        changed[:, :, 48:64, 64:96] = 1 - changed[:, :, 48:64, 64:96]
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model.predict(self.x, self.hidden),
                                           self.model.predict(changed, self.hidden), atol=1e-6))
            self.assertFalse(torch.allclose(j.gather(self.model.encode(self.x), self.hidden),
                                            j.gather(self.model.encode(changed), self.hidden)))
            changed = self.x.clone()
            changed[:, :, :16, :16] = 1 - changed[:, :, :16, :16]
            self.assertFalse(torch.allclose(j.gather(self.model.encode(self.x), self.hidden),
                                            j.gather(self.model.encode(changed), self.hidden), atol=1e-6))
            self.assertEqual(self.model.encode(self.x).shape, (1, 288, self.model.dim))
            self.assertEqual(self.model.predict(self.x, self.hidden).shape, (1, 2, self.model.dim))

    def test_objectives_and_ema(self):
        teacher = copy.deepcopy(self.model).requires_grad_(False)
        for mode in ('ema', 'sphere', 'sphere_ema'):
            self.model.zero_grad(set_to_none=True)
            loss, prediction, reg = j.objective(self.model, teacher, self.x, self.hidden, mode,
                                                 torch.Generator().manual_seed(1))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(self.model.patch.weight.grad.norm().item(), 0)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            self.assertEqual(reg.item() == 0, mode == 'ema')
            self.assertGreaterEqual(prediction.item(), 0)
        old = next(teacher.parameters()).detach().clone()
        with torch.no_grad():
            next(self.model.parameters()).add_(2)
        source = next(self.model.parameters()).detach().clone()
        j.update_ema(teacher, self.model, .75)
        self.assertTrue(torch.allclose(next(teacher.parameters()), .75 * old + .25 * source))

    def test_susreg_spread(self):
        torch.manual_seed(20)
        uniform = F.normalize(torch.randn(300, 272), dim=-1).requires_grad_()
        collapsed = torch.ones(300, 272, requires_grad=True)
        good = j.susreg(uniform, torch.Generator().manual_seed(8))
        bad = j.susreg(collapsed, torch.Generator().manual_seed(8))
        self.assertLess(good.item(), bad.item())
        bad.backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())

    def test_invalid_masks(self):
        with self.assertRaises(ValueError):
            self.model.predict(self.x, torch.tensor([[1, 1]]))

    def test_loss_uses_only_selected_teacher_tokens(self):
        class Teacher:
            def __init__(self, tokens):
                self.tokens = tokens

            def encode(self, x):
                return self.tokens

        with torch.no_grad():
            tokens = self.model.encode(self.x)
            changed = tokens.clone()
            changed[:, 20] += 100
        seed = lambda: torch.Generator().manual_seed(5)
        a = j.objective(self.model, Teacher(tokens), self.x, self.hidden, 'ema', seed())[0]
        b = j.objective(self.model, Teacher(changed), self.x, self.hidden, 'ema', seed())[0]
        self.assertTrue(torch.equal(a, b))
        changed[:, self.hidden[0, 0]] += 100
        c = j.objective(self.model, Teacher(changed), self.x, self.hidden, 'ema', seed())[0]
        self.assertFalse(torch.allclose(a, c))


class MaskTests(unittest.TestCase):
    def test_rectangles_valid_and_reproducible(self):
        body = np.array([64, 70, 80])
        widths = np.array([384, 160, 81])
        a = np.random.default_rng(55)
        b = np.random.default_rng(55)
        heights = set()
        for _ in range(60):
            masks = j.sample_masks(body, widths, a)
            np.testing.assert_array_equal(masks, j.sample_masks(body, widths, b))
            for indices, width in zip(masks, widths):
                rows, cols = indices // j.COLS, indices % j.COLS
                self.assertLess(cols.max() * j.PATCH, width)
                self.assertEqual(len(indices), len(set(indices)))
                self.assertEqual(len(indices), (rows.max()-rows.min()+1)*(cols.max()-cols.min()+1))
                heights.add(rows.max()-rows.min()+1)
        self.assertIn(j.ROWS, heights)
        self.assertTrue(any(h < j.ROWS for h in heights))

    def test_no_padding_only(self):
        mask = j.sample_masks([80], [1], np.random.default_rng(1))
        self.assertTrue(np.all(mask % j.COLS == 0))


if __name__ == '__main__':
    unittest.main()
