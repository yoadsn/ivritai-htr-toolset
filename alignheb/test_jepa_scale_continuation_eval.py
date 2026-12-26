import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from alignheb import jepa_scale_continuation_eval as continuation


class ContinuationTests(unittest.TestCase):
    def test_checkpoint_paths(self):
        assert str(continuation.checkpoint_path('baseline', 0)).endswith('long/jepa-731-25000.pt')
        assert str(continuation.checkpoint_path('jitter', 5000)).endswith(
            'scale-continuation/jitter/jepa-10731-5000.pt')
        with self.assertRaises(ValueError):
            continuation.checkpoint_path('control', 0)


    def test_paired_comparisons_checks_units_and_uses_query_differences(self):
        units = np.array(['page-a', 'page-a', 'page-b'])
        raw = {
            ('control', 5000, 'other'): (np.array([0., 1., 0.]), units),
            ('jitter', 5000, 'other'): (np.array([1., 1., 1.]), units),
        }
        result = continuation.paired_comparisons(raw)['5000']['other']
        assert result['per_unit_jitter_minus_control'] == {'page-a': .5, 'page-b': 1.}
        raw[('control', 5000, 'other')] = (np.zeros(3), units[::-1])
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            continuation.paired_comparisons(raw)


    def test_main_exports_incrementally_with_historical_evaluator(self):
        class Model:
            def eval(self):
                return self

            def to(self, device):
                return self

        panels = {'later': (np.zeros((2, 1)),), 'synthetic': (np.zeros((2, 1)),)}
        calls = []

        def evaluate(model, teacher, data, device, batch_size, seed, probe):
            assert model is teacher and seed == 731 and probe == 'probe'
            calls.append(data)
            return {'retrieval': {'n': 2}}, (np.array([0., 1.]), np.array(['a', 'b']))

        writer = continuation.long.write_report
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(continuation.scale, 'panel_data', return_value=(panels, np.zeros((2, 1)), 'writer')), \
             mock.patch.object(continuation.v3, 'build_model', Model), \
             mock.patch.object(continuation.ev, 'run_batches', return_value=np.zeros((2, 1))), \
             mock.patch.object(continuation.scale, 'fit_probe', return_value='probe'), \
             mock.patch.object(continuation.scale, 'probe_score', return_value={'r2': 0.}), \
             mock.patch.object(continuation, 'load_checkpoint', side_effect=lambda path: (Model(), {'path': str(path)})), \
             mock.patch.object(continuation.scale, 'evaluate', side_effect=evaluate), \
             mock.patch.object(continuation.long, 'write_report', wraps=writer) as write:
            output = Path(tmp) / 'report.json'
            continuation.main(['--device', 'cpu', '--steps', '5000', '--output', str(output)])
            report = json.loads(output.read_text())
        assert list(report['models']['baseline']) == ['0']
        assert list(report['models']['control']) == ['5000']
        assert list(report['models']['jitter']) == ['5000']
        assert len(calls) == 6 and write.call_count > len(calls)
        assert set(report['comparisons']['5000']) == set(panels)
