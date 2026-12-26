"""Protocol-level tests; no models, inference, or benchmark runs."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from alignheb import benchmark_jepa_align as bench


class BenchmarkProtocolTests(unittest.TestCase):
    def test_synthetic_matches_visual_page_generation(self):
        fonts = [{'id': str(i), 'path': f'font-{i}'} for i in range(24)]
        held = fonts[:20]
        generated = []
        transcripts = []

        def synthesize(rng, font_id, words, *, line_width_factor, return_images):
            midpoint = len(words) // 2
            image = (rng.random(), font_id, tuple(words), line_width_factor)
            generated.append(image)
            return {'images': [image, image], 'widths': [10, 10],
                    'gt_spans': [[0, midpoint], [midpoint, len(words)]]}

        def spans(words):
            middle = len(words) // 2
            return {name: [[0, middle], [middle, len(words)]] for name in bench.METHODS}

        def predict(images, widths, words, font_id, seed):
            transcripts.append(list(words))
            return spans(words)

        with patch.object(bench.control, 'eligible_fonts', return_value=fonts), \
             patch.object(bench.encoder, 'split_fonts', return_value=(fonts[20:], held)), \
             patch.object(bench.control, 'synthesize', side_effect=synthesize), \
             patch.object(bench.visual, 'render_reference', return_value=(None, None)), \
             patch.object(bench.visual, '_solve', side_effect=lambda images, reference, intervals, widths, words, font_id, display: (spans(words), {})), \
             patch.object(bench, 'predict', side_effect=predict):
            for index, factor in ((0, 2.5), (19, 2.5), (20, 1.), (39, 1.)):
                for mode in ('clean', 'mixed'):
                    with self.subTest(index=index, mode=mode):
                        generated.clear()
                        historical = bench.visual._page(42, index, factor, 0, False, 'held',
                                                        'substitute' if mode == 'clean' else mode)
                        result = bench.synthetic_page(index, factor, mode, 731)
                        self.assertEqual(generated[0], generated[1])
                        self.assertEqual(transcripts[-1], historical['transcript'])
                        self.assertEqual(result['source_font'], historical['source_font'])
                        self.assertEqual(result['reference_font'], historical['reference_font'])
                        for name in bench.METHODS:
                            expected = historical['results'][name]['counts']
                            self.assertTrue(all(result['counts'][name][k] == v for k, v in expected.items()))

    def test_synthetic_indices_by_length_and_limit(self):
        fonts = [{'id': str(i), 'path': str(i)} for i in range(20)]
        calls = []
        def page(index, factor, mode, seed):
            calls.append((index, factor, mode))
            return {'group': 'synthetic', 'page': index, 'seed': seed, 'counts': {}}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(bench.sinai, 'catalog', return_value=[]), \
             patch.object(bench.encoder, 'split_fonts', return_value=([], fonts)), \
             patch.object(bench.control, 'eligible_fonts', return_value=fonts), \
             patch.object(bench, 'synthetic_page', side_effect=page):
            bench.run([731], 2, Path(tmp) / 'report.json', 'synthetic')
        self.assertEqual(calls, [(0, 2.5, 'clean'), (1, 2.5, 'clean'),
                                 (0, 2.5, 'mixed'), (1, 2.5, 'mixed'),
                                 (20, 1., 'clean'), (21, 1., 'clean'),
                                 (20, 1., 'mixed'), (21, 1., 'mixed')])

    def test_held_out_excludes_train(self):
        self.assertEqual(bench.held_pages(['80_a', '81_a', '96_a', '97_a', '98_a', '139_a', '140_a']),
                         ['81_a', '96_a', '98_a', '139_a'])

    def test_matched_only_and_discordance(self):
        predictions = {
            'paired_gap': [[0, 1], [1, 2], [2, 3]],
            'jepa_gap': [[0, 0], [0, 2], [2, 3]],
            'random_gap': [[0, 1], [1, 1], [1, 3]],
            'rendered_width': [[0, 1], [1, 2], [2, 3]],
        }
        counts, discordance = bench.score(predictions, [[0, 1], None, [2, 3]], [0, None, 2])
        self.assertEqual(counts['paired_gap']['lines'], 2)
        self.assertEqual(counts['paired_gap']['boundaries'], 0)
        self.assertEqual(counts['jepa_gap']['empty_spans'], 1)
        self.assertEqual(discordance['jepa_gap']['paired_only'], 1)
        self.assertEqual(discordance['random_gap']['paired_only'], 1)
        self.assertEqual(discordance['rendered_width']['both_exact'], 2)

    def test_mixed_scoring_ignores_inserted_words(self):
        predictions = {k: [[0, 2], [2, 3]] for k in bench.METHODS}
        counts, discordance = bench.score(predictions, [[0, 1], [1, 2]], [0, 1], [0, None, 1])
        self.assertEqual(counts['paired_gap']['exact_spans'], 2)
        self.assertEqual(discordance['jepa_gap']['both_exact'], 2)

    def test_sinai_scores_only_after_prediction(self):
        order = []
        page = {'lines': [{'text': 'א', 'id': 'a'}]}
        def predict(*args):
            order.append('predict')
            return {k: [[0, 1]] for k in bench.METHODS}
        def match(*args):
            order.append('match')
            return [{'page_index': 0, 'iou': .7}]
        with patch.object(bench, 'orli_inputs', return_value=(type('Image', (), {'size': (1, 1)})(), [{}], [object()], [1], 'orli')), \
             patch.object(bench.sinai, 'read_page', return_value=page), \
             patch.object(bench, 'predict', side_effect=predict), \
             patch.object(bench.sinai, 'match_cutouts', side_effect=match):
            result = bench.sinai_page('81_x', 731, {'id': '7', 'path': 'font'})
        self.assertEqual(order, ['predict', 'match'])
        self.assertTrue(result['clean_ordered_subset'])
        self.assertEqual(result['matched_iou'], [.7])


if __name__ == '__main__':
    unittest.main()
