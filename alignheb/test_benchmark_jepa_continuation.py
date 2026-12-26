import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from alignheb import benchmark_jepa_continuation as bench
from alignheb import benchmark_jepa_pool as pool


class ContinuationBenchmarkTest(unittest.TestCase):
    def test_extent_and_unmatched_exact(self):
        image = Image.fromarray(np.array([[255, 255], [0, 0], [0, 0], [255, 255]], np.uint8))
        ink = np.pad(np.ones((2, 2), np.float32), ((60, 34), (0, 0)))
        with patch.object(bench.jepa_align, 'normalize96', return_value=ink):
            self.assertEqual(bench.ink_extent(image), 2)
        self.assertEqual(bench.exact_flags({'baseline': [[0, 1], [1, 2]]}, [[0, 1], None]),
                         {'baseline': [True, None]})

    def test_guard_and_page_differences(self):
        counts = {'lines': 2, 'exact_spans': 1}
        row = {'group': 'synthetic', 'page': 1, 'seed': 731, 'length': 'long', 'mode': 'clean',
               'cutouts': 2, 'scoring_coverage': {'lines': 2}, 'source_font': 'a', 'reference_font': 'b',
               'counts': {'baseline': counts, 'control': {'lines': 2, 'exact_spans': 2}},
               'exact': {'baseline': [True, False], 'control': [True, True]}}
        previous = dict(row, counts={'96_mean': counts})
        cnn = dict(row, counts={'paired_gap': counts})
        key = pool.key(row)
        bench.guard_and_compare(row, {key: previous}, {key: cnn})
        self.assertEqual(row['paired_differences']['control_minus_baseline']['exact_spans'], 1)
        self.assertEqual(row['paired_differences']['control_minus_cnn']['exact_spans'], 1)
        previous['scoring_coverage'] = {'lines': 1}
        with self.assertRaisesRegex(ValueError, 'scoring_coverage'):
            bench.guard_and_compare(row, {key: previous}, {key: cnn})

    def test_quartile_ranks_before_match(self):
        row = {'group': 'sinai', 'page': 'a', 'counts': {}, 'vertical_extent_10_90': [1, 2, 3, 4],
               'exact': {'baseline': [None, True, False, False]}}
        report = {'protocol': {'group': 'sinai', 'checkpoints': {'baseline': {}}}, 'pages': [row]}
        bench.summarize(report)
        self.assertEqual(report['bottom_quartile']['counts']['baseline'], {'matched': 0, 'exact': 0})

    def test_milestones_load_distinct_models(self):
        class Model:
            def eval(self): return self
            def to(self, device): return self
            def requires_grad_(self, flag): return self
        with patch.object(bench.continuation, 'load_checkpoint', side_effect=lambda path: (Model(), {'path': str(path)})):
            models, _ = bench.load_models('cpu', [5000, 25000])
        self.assertEqual(set(models), {'baseline', 'control_5000', 'jitter_5000', 'control', 'jitter'})

    def test_clean_milestones_use_historical_baseline_and_fresh_paths(self):
        class Model:
            def eval(self): return self
            def to(self, device): return self
            def requires_grad_(self, flag): return self
        with patch.object(bench.continuation, 'load_checkpoint',
                          side_effect=lambda path: (Model(), {'path': str(path)})):
            models, metadata = bench.load_models('cpu', bench.CLEAN_STEPS, '/fresh')
        self.assertEqual(set(models), {'baseline', 'clean_25000', 'clean_30000',
                                       'clean_40000', 'clean_50000'})
        self.assertEqual(metadata['baseline']['path'], str(bench.continuation.BASELINE))
        for step in bench.CLEAN_STEPS:
            self.assertEqual(metadata[f'clean_{step}']['path'], f'/fresh/jepa-731-{step}.pt')

    def test_clean_cli_defaults_and_custom_steps(self):
        with patch.object(bench, 'run') as run:
            bench.main(['--group', 'sinai', '--clean-checkpoints', '/fresh'])
            self.assertIsNone(run.call_args.args[4])
            self.assertEqual(str(run.call_args.args[5]), '/fresh')
            bench.main(['--group', 'synthetic', '--clean-checkpoints', '/fresh', '--steps', '30000'])
            self.assertEqual(run.call_args.args[4], [30000])

    def test_clean_guard_and_cohort_summary(self):
        counts = {'lines': 2, 'exact_spans': 1}
        row = {'group': 'synthetic', 'page': 1, 'seed': 731, 'length': 'long', 'mode': 'mixed',
               'cutouts': 2, 'scoring_coverage': {'lines': 2}, 'source_font': 'a', 'reference_font': 'b',
               'counts': {'baseline': counts, 'clean_25000': {'lines': 2, 'exact_spans': 2}},
               'exact': {'baseline': [True, False], 'clean_25000': [True, True]}}
        key = pool.key(row)
        bench.guard_and_compare(row, {key: dict(row, counts={'96_mean': counts})},
                                {key: dict(row, counts={'paired_gap': counts})})
        self.assertEqual(row['paired_differences']['clean_25000_minus_baseline']['exact_spans'], 1)
        self.assertEqual(row['paired_differences']['clean_25000_minus_cnn']['exact_spans'], 1)
        report = {'protocol': {'group': 'synthetic'}, 'pages': [row]}
        bench.summarize(report)
        self.assertEqual(report['totals']['synthetic//long/mixed']['clean_25000']['exact_spans'], 2)


if __name__ == '__main__':
    unittest.main()
