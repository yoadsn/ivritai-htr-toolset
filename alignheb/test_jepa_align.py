import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
import torch

from alignheb import jepa_align
from alignheb import jepa_v3 as v3
from alignheb import jepa_v3_data


def image(width=100):
    im = Image.new('L', (width, 30), 255)
    draw = ImageDraw.Draw(im)
    draw.rectangle((2, 3, width - 3, 26), outline=0, width=2)
    draw.rectangle((width - 16, 7, width - 10, 20), fill=0)
    return im


class TestJepaAlign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.threads))
        cls.model = jepa_align._model(731, 25000, 'cpu', True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_descriptors_and_self_cost(self):
        a = jepa_align.describe(image(), self.model)
        self.assertEqual(a.shape[1], 3 * 272)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=1e-6)
        cost, cuts = jepa_align.solve([image()], image(), [0., 1.], random=True)
        self.assertFalse(cuts)
        np.testing.assert_allclose(np.diag(cost), 0, atol=1e-6)

    def test_rectangular_cost_and_independent_cutouts(self):
        a, b = image(50), image(80)
        da = jepa_align.describe(a, self.model)
        db = jepa_align.describe(b, self.model)
        cost, cuts = jepa_align.solve([a, b], image(160), [0., .5, 1.], random=True)
        self.assertEqual(cost.shape[0], len(da) + len(db))
        self.assertNotEqual(cost.shape[0], cost.shape[1])
        self.assertEqual(cuts, [len(da) / (len(da) + len(db))])
        expected = np.maximum(0, np.concatenate([da, db]) @ jepa_align.describe(image(160), self.model).T * -1 + 1)
        np.testing.assert_allclose(cost, expected, atol=1e-6)

    def test_context_and_rtl(self):
        a = image(160)
        b = a.copy()
        ImageDraw.Draw(b).rectangle((110, 8, 120, 20), fill=0)
        da, db = jepa_align.describe(a, self.model), jepa_align.describe(b, self.model)
        # Rightmost sample has identical local pixels but sees changed context.
        self.assertFalse(np.allclose(da[0], db[0], atol=1e-7))
        flipped = jepa_align.describe(a.transpose(Image.Transpose.FLIP_LEFT_RIGHT), self.model)
        self.assertFalse(np.allclose(da, flipped[::-1]))

    def test_blank_and_stride(self):
        with self.assertRaisesRegex(ValueError, 'Empty ink'):
            jepa_align.describe(Image.new('L', (30, 30), 255), self.model)
        with self.assertRaisesRegex(ValueError, 'stride'):
            jepa_align.describe(image(), self.model, stride=7)

    def test_rows_pooling_and_solve(self):
        for height, nrows in ((84, 3), (96, 4)):
            rows = jepa_align.describe_rows(image(), self.model, height=height)
            self.assertEqual(rows.shape[1:], (nrows, 272))
            self.assertEqual(rows.dtype, np.float32)
            for pooling in ('mean', 'concat'):
                desc = jepa_align.describe(image(), self.model, height=height, pooling=pooling)
                np.testing.assert_array_equal(desc, jepa_align.pool_rows(rows, pooling))
                expected = rows.mean(axis=1) if pooling == 'mean' else rows.reshape(len(rows), -1)
                expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                np.testing.assert_allclose(desc, expected, atol=2e-7)
                cost, cuts = jepa_align.solve([image()], image(), [], random=True,
                                              height=height, pooling=pooling)
                self.assertEqual(cuts, [])
                np.testing.assert_allclose(np.diag(cost), 0, atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'pooling'):
            jepa_align.pool_rows(rows, 'bad')
        with self.assertRaisesRegex(ValueError, 'height'):
            jepa_align.describe_rows(image(), self.model, height=95)

    def test_96_native_v3_token_pass(self):
        # Place one sampled phase into native v3 patch columns, then compare
        # its full contextual token pass, including trained vertical positions.
        ink = np.random.default_rng(7).random((96, 100), dtype=np.float32)
        with mock.patch.object(jepa_v3_data, 'normalize', return_value=(ink, {})):
            actual = jepa_align.describe_rows(image(), self.model, height=96)[::-1].copy()
        count = len(actual)
        centers = (99 / 2 + (np.arange(count) - (count - 1) / 2) * 14)
        cx = torch.tensor(centers[::2], dtype=torch.float32)
        gx = (cx[:, None] + torch.arange(28) - 13.5 + .5) * (2. / 100) - 1
        gy = (torch.arange(96) + .5) * (2. / 96) - 1
        grid = torch.stack((gx[:, None, :].expand(-1, 96, -1),
                            gy[None, :, None].expand(len(cx), -1, 28)), dim=-1)
        patches = torch.nn.functional.grid_sample(
            torch.from_numpy(ink)[None, None].expand(len(cx), -1, -1, -1),
            grid, align_corners=False)
        native = torch.zeros(1, 1, v3.HEIGHT, v3.WIDTH)
        for j in range(len(cx)):
            native[0, 0, :, 24 + j * 28:52 + j * 28] = patches[j, 0]
        indices = (torch.arange(v3.ROWS)[:, None] * v3.COLS
                   + torch.arange(1, len(cx) + 1)).reshape(1, -1)
        with torch.inference_mode():
            embedded = self.model._embed(native)[:, indices[0]]
            expected = self.model._encode(embedded, indices).reshape(v3.ROWS, len(cx), -1)
        np.testing.assert_allclose(actual[::2], expected.permute(1, 0, 2).numpy(), atol=2e-6)

    def test_96_tight_crop_without_page_geometry(self):
        source = image()
        padded = Image.new('L', (source.width + 80, source.height + 60), 255)
        padded.paste(source, (31, 19))
        padded.info.update(page='some-page', line_id='some-line')
        with mock.patch.object(jepa_v3_data, '_page_geometry', side_effect=AssertionError):
            a = jepa_align.describe_rows(source, self.model, height=96)
            b = jepa_align.describe_rows(padded, self.model, height=96)
        np.testing.assert_array_equal(a, b)
