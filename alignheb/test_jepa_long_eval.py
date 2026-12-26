import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from alignheb import jepa_long_eval as long_eval
from alignheb import jepa_v3 as v3
from alignheb import jepa_v3_eval as ev


class LongEvalTest(unittest.TestCase):
    def test_checkpoint_directory(self):
        checkpoint = {'model': {}, 'config': {}, 'history': [], 'digest': 'x'}
        model = mock.Mock()
        with mock.patch.object(long_eval.torch, 'load', return_value=checkpoint) as load, \
                mock.patch.object(long_eval.v3, 'build_model', return_value=model):
            long_eval.load_checkpoint('jepa', 731, 30000, '/fresh')
            load.assert_called_once_with(Path('/fresh/jepa-731-30000.pt'),
                                         map_location='cpu', weights_only=True)
            load.reset_mock()
            long_eval.load_checkpoint('jepa', 731, 25000)
            self.assertEqual(load.call_args.args[0], long_eval.CHECKPOINTS / 'jepa-731-25000.pt')

    def test_cli_output_and_checkpoint_directory(self):
        model = mock.Mock()
        with mock.patch.object(long_eval.scale, 'panel_data', return_value=({'panel': ([],)}, [], 'writer')), \
                mock.patch.object(long_eval.v3, 'build_model', return_value=model), \
                mock.patch.object(long_eval.ev, 'run_batches', return_value=[]), \
                mock.patch.object(long_eval.scale, 'fit_probe'), \
                mock.patch.object(long_eval.scale, 'probe_score', return_value=0), \
                mock.patch.object(long_eval.scale, 'evaluate', return_value=({}, None)), \
                mock.patch.object(long_eval.scale, 'comparisons', return_value={}), \
                mock.patch.object(long_eval, 'write_report') as write, \
                mock.patch.object(long_eval, 'load_checkpoint', return_value=(model, None, {})) as load:
            long_eval.main(['--arm', 'jepa', '--device', 'cpu', '--steps', '25000',
                            '--checkpoint-dir', '/fresh', '--output', '/unused/report.json'])
            load.assert_called_once_with('jepa', 731, 25000, '/fresh')
            self.assertEqual(write.call_args.args[0], Path('/unused/report.json'))

    def test_crop_respects_padding(self):
        patch = np.arange(28 * 28).reshape(28, 28)
        for pos in (0, v3.COLS + 1, v3.TOKENS - 1):
            y0, y1, x0, x1 = ev.patch_bounds(pos)
            row, col = divmod(pos, v3.COLS)
            py, px = row * 28 - v3.PAD_Y, col * 28 - v3.PAD_X
            np.testing.assert_array_equal(long_eval.crop_prediction(patch, pos),
                                          patch[y0-py:y1-py, x0-px:x1-px])

    def test_pixel_retrieval_and_paired_mse(self):
        images = np.zeros((4, 1, v3.HEIGHT, v3.WIDTH), dtype=np.float32)
        pos = v3.COLS + 1
        y0, y1, x0, x1 = ev.patch_bounds(pos)
        for i in range(4):
            images[i, 0, y0:y1, x0:x1] = (i + 1) / 4
        records = [(i, 0, pos, float((i + 1) / 4)) for i in range(4)]
        choices = np.array([[i] + [j for j in range(4) if j != i] for i in range(4)])
        data = (images, np.array(['a', 'a', 'b', 'b']), np.full((4, 1), pos),
                records, np.arange(4), choices, np.full(4, .25), np.roll(np.arange(4), 1))
        pred = np.stack([np.full((1, 28, 28), (i + 1) / 4) for i in range(4)])
        scores, units, mse = long_eval.pixel_scores(
            data, {'model': pred, 'shuffled_context': np.roll(pred, 1, axis=0),
                   'blank_context': np.zeros_like(pred)}, 731)
        np.testing.assert_array_equal(scores['model'], np.ones(4))
        self.assertEqual(mse['full']['scores']['model']['mean'], 0.)
        self.assertLess(mse['interior']['paired_model_minus']['shuffled_context']['mean'], 0.)
        self.assertEqual(long_eval.per_unit(scores, units)['a']['model'], 1.)

    def test_head_sigmoid(self):
        class Model:
            def predict(self, x, hidden):
                return torch.zeros((len(x), hidden.shape[1], 272), device=x.device)
        head = torch.nn.Linear(272, 784)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        out = long_eval.pixel_predict(Model(), head, np.zeros((2, 1, 2, 2), np.float32),
                                      np.zeros((2, 1), int), 'cpu', 1)
        self.assertEqual(out.shape, (2, 1, 28, 28))
        np.testing.assert_array_equal(out, .5)

    def test_atomic_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            long_eval.write_report(path, {'value': 1})
            with mock.patch('alignheb.jepa_long_eval.os.replace', side_effect=OSError('failed')):
                with self.assertRaises(OSError):
                    long_eval.write_report(path, {'value': 2})
            self.assertIn('"value": 1', path.read_text())
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
