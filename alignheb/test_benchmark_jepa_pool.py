import unittest
from unittest.mock import patch

import numpy as np

from alignheb import benchmark_jepa_pool as pool


class PoolBenchmarkTest(unittest.TestCase):
    def test_shared_features_and_random_control(self):
        calls = []

        def rows(image, model, **kwargs):
            calls.append((image, model, kwargs['height']))
            return np.ones((2, 3, 2))

        def pooled(value, mode):
            return np.ones((len(value), 2))

        with patch.object(pool.jepa_align, '_model', side_effect=lambda seed, step, dev, random: random), \
             patch.object(pool.jepa_align, 'describe_rows', side_effect=rows), \
             patch.object(pool.jepa_align, 'pool_rows', side_effect=pooled), \
             patch.object(pool.visual, 'render_reference', return_value=('ref', [])), \
             patch.object(pool.baseline, 'reference_edges', return_value=[0, 1]), \
             patch.object(pool.visual, 'gap_cost', side_effect=lambda x: x), \
             patch.object(pool.matching, 'align', return_value=([(0, 1), (1, 2)], None)):
            predictions = pool.predict(['a', 'b'], ['x'], 'font', 731)
        self.assertEqual(set(predictions), {'84_concat', '84_mean', '96_concat', '96_mean', '96_mean_random'})
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(set(calls)), 9)

    def test_scoring_and_discordance_mixed(self):
        truth = [(0, 2), (2, 4)]
        origins = [0, None, 1, 2, 3]
        predictions = {'84_concat': [(0, 3), (3, 5)], '96_mean': [(0, 2), (2, 5)]}
        counts, discordance = pool.score(predictions, truth, [0, 1], origins)
        self.assertEqual(counts['84_concat']['exact_spans'], 2)
        self.assertEqual(counts['96_mean']['correct_words'], 3)
        self.assertEqual(discordance['96_mean']['baseline_only'], 2)

    def test_guard_requires_exact_prior_scores(self):
        row = {'group': 'synthetic', 'page': 20, 'seed': 731, 'length': 'short', 'mode': 'mixed',
               'counts': {'84_concat': {'lines': 3}}}
        prior = {pool.key(row): {'counts': {'jepa_gap': {'lines': 3}}}}
        pool.guard(row, prior)
        self.assertTrue(row['reproducible_84_concat'])
        row['counts']['84_concat']['lines'] = 4
        with self.assertRaisesRegex(ValueError, 'differs'):
            pool.guard(row, prior)
        with self.assertRaisesRegex(ValueError, 'no prior'):
            pool.guard(row, {})

    def test_sinai_inputs_cached_across_seeds(self):
        page = {'lines': ['annotation']}
        with patch.object(pool.baseline, 'orli_inputs', return_value=(type('Image', (), {'size': (1, 1)})(),
                                                                        ['line'], ['ink'], [1], 'source')) as inputs, \
             patch.object(pool.sinai, 'read_page', return_value=page), \
             patch.object(pool.sinai, 'transcript_for', return_value=(['word'], [(0, 1)], [])), \
             patch.object(pool, 'predict', return_value={'84_concat': [(0, 1)]}), \
             patch.object(pool.sinai, 'match_cutouts', return_value=[{'page_index': 0, 'iou': 1.}]), \
             patch.object(pool, 'score', return_value=({}, {})), \
             patch.object(pool.baseline, 'split_page', return_value='later'):
            rows = list(pool.sinai_rows('page', [731, 1741, 2753], {'id': '7', 'path': 'font'}))
        inputs.assert_called_once_with('page')
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row['clean_ordered_subset'] for row in rows))


if __name__ == '__main__':
    unittest.main()
