import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from alignheb import jepa_long_gallery as gallery


class ContinuationGalleryTest(unittest.TestCase):
    def test_complete_requires_all_checkpoints_and_cohorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'model.pt'
            checkpoint.touch()
            entry = {'checkpoint': {'path': str(checkpoint)},
                     'panels': {name: {'retrieval': {}} for name in ('later', 'other', 'synthetic')}}
            report = {'models': {'baseline': {'0': entry},
                                 'control': {str(s): entry for s in (5000, 15000, 25000)},
                                 'jitter': {str(s): entry for s in (5000, 15000, 25000)}}}
            self.assertTrue(gallery.continuation_complete(report))
            del report['models']['jitter']['15000']
            self.assertFalse(gallery.continuation_complete(report))
            self.assertEqual(len(gallery.continuation_models(report)), 6)

    def test_scores_use_same_checkpoint_and_selected_donor(self):
        images = np.arange(12, dtype=np.float32).reshape(12, 1, 1, 1)
        records = [(i, 0, 0, 1.) for i in range(12)]
        choices = np.array([[i, (i+1) % 12, (i+2) % 12, (i+3) % 12] for i in range(12)])
        donors = np.roll(np.arange(12), 1)
        panel = (images, np.arange(12), np.zeros((12, 1), int), records,
                 np.arange(12), choices, np.zeros(12), donors)
        examples = {'later': [{} for _ in range(12)]}
        report = {'models': {'baseline': {'0': {'checkpoint': {'path': 'saved.pt'}, 'panels': {}}}}}
        model = mock.MagicMock()
        model.to.return_value.eval.return_value = model

        def run(net, method, x, masks, device, batch_size):
            self.assertIs(net, model)
            if method == 'encode':
                return np.stack([np.cos(x[:, 0]), np.sin(x[:, 0])], axis=-1)[:, None, :]
            return np.stack([np.cos(x[:, 0, 0, 0]), np.sin(x[:, 0, 0, 0])], axis=-1)[:, None, :]

        def isolated(_, subset):
            return np.array([[r[0]] for r in subset], dtype=float)

        with mock.patch.object(gallery.v3, 'build_model', return_value=model), \
             mock.patch.object(gallery.torch, 'load', return_value={'model': {}}), \
             mock.patch.object(gallery.ev, 'run_batches', side_effect=run), \
             mock.patch.object(gallery.ev, 'isolated', side_effect=isolated):
            gallery.add_continuation(examples, {'later': panel}, report, 'cpu', 7)
        result = examples['later'][0]['continuation']['baseline:0']
        self.assertAlmostEqual(result['scores'][0], 1.)
        self.assertAlmostEqual(result['shuffled'][0], np.cos(11))
        self.assertEqual(result['accuracy'], 1.)


if __name__ == '__main__':
    unittest.main()
