import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from alignheb.control import (LETTERS, WORDS, corrupt, eligible_fonts, equal_partition,
                              measure_reference, partition, run, score, synthesize, visual_word)
from alignheb.fonts import font_info


class PartitionTests(unittest.TestCase):
    def test_ideal_scale_and_spaces(self):
        advances = [3, 12, 2, 9, 5, 6]
        expected = [[0, 2], [2, 3], [3, 6]]
        widths = [2 * (sum(advances[a:b]) + 4 * (b-a-1)) for a, b in expected]
        self.assertEqual(partition(widths, advances, 4), expected)
        self.assertEqual(partition([w*7 for w in widths], advances, 4), expected)

    def test_matches_exhaustive_objective(self):
        widths, adv, space = [11, 33, 17], [3, 5, 8, 2, 7, 4], 2
        result = partition(widths, adv, space)
        scale = sum(widths) / (sum(adv) + space * (len(adv)-len(widths)))
        def cost(spans):
            return sum(((w-scale*(sum(adv[a:b])+space*(b-a-1)))/w)**2
                       for w,(a,b) in zip(widths,spans))
        candidates = []
        for cuts in itertools.combinations(range(1, len(adv)), 2):
            ends = (0,) + cuts + (len(adv),)
            candidates.append(list(map(list, zip(ends, ends[1:]))))
        self.assertAlmostEqual(cost(result), min(map(cost, candidates)))

    def test_invalid_and_deterministic_ties(self):
        for args in [([], [1], 1), ([1, 1], [1], 1), ([0], [1], 1), ([1], [0], 1)]:
            with self.assertRaises(ValueError): partition(*args)
        self.assertEqual(partition([1, 1], [1, 1, 1], 0), partition([1, 1], [1, 1, 1], 0))
        self.assertEqual(equal_partition(5, 2), [[0, 2], [2, 5]])

    def test_metrics_count_displaced_words(self):
        result = score([[0, 3], [3, 5]], [[0, 2], [2, 5]])
        self.assertEqual((result['exact_spans'], result['exact_boundaries'], result['boundary_abs_error_sum'], result['correct_words']), (0, 0, 1, 4))


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fonts = eligible_fonts()
        if len(cls.fonts) < 2: raise unittest.SkipTest('OH font archive unavailable')

    def test_fonts_and_words(self):
        self.assertTrue(all(set(w) <= LETTERS for w in WORDS))
        self.assertGreater(len(set(map(len, WORDS))), 5)
        self.assertEqual(len({Path(f['path']).parent.name for f in self.fonts}), len(self.fonts))
        for f in self.fonts:
            self.assertIn('-regular.', f['path'].lower())
            self.assertTrue(set(map(ord, LETTERS)) <= set(font_info(f['id'])['codepoints']))
            self.assertFalse(set(font_info(f['id'])['blacklist']) & LETTERS)

    def test_rtl_pure_only(self):
        self.assertEqual(visual_word('שלום'), 'םולש')
        with self.assertRaises(ValueError): visual_word('aשלום')
        advances, space = measure_reference(['שלום', 'בית'], self.fonts[0]['id'])
        self.assertTrue(all(a > 0 for a in advances))
        self.assertGreater(space, 0)

    def test_generation_and_paired_corruption(self):
        words = list(WORDS[:50])
        a = synthesize(random.Random(3), self.fonts[0]['id'], words)
        b = synthesize(random.Random(3), self.fonts[0]['id'], words)
        self.assertEqual(a, b)
        self.assertEqual(a['gt_spans'][0][0], 0)
        self.assertEqual(a['gt_spans'][-1][1], len(words))
        self.assertTrue(all(w > 0 for w in a['widths']))
        altered, edits = corrupt(words, .2, random.Random(4))
        self.assertEqual(len(edits), 10)
        self.assertEqual(edits, [i for i, (x, y) in enumerate(zip(words, altered)) if x != y])

    def test_end_to_end_repeatable(self):
        with tempfile.TemporaryDirectory() as d:
            a = run(1, 11, Path(d)/'a', 1)
            b = run(1, 11, Path(d)/'b', 0)
            self.assertEqual(a['pages'], b['pages'])
            self.assertEqual(a['summary'], b['summary'])
            self.assertTrue((Path(d)/'a/samples/page_000/reference.png').exists())
            page = a['pages'][0]
            self.assertNotEqual(page['source_font_id'], page['different_reference_font_id'])
            self.assertEqual(len(page['cases']), 8)
            for case in page['cases']:
                self.assertEqual(len(case['changed_indices']), round(len(page['words'])*case['corruption_rate']))
                self.assertEqual(len(case['results']['rendered_width']['spans']), len(page['gt_spans']))

    def test_line_width_factor_preserves_inputs_and_changes_wrapping(self):
        with tempfile.TemporaryDirectory() as d:
            default = run(2, 42, Path(d)/'default', 0)
            explicit = run(2, 42, Path(d)/'explicit', 0, line_width_factor=1.0)
            wide = run(2, 42, Path(d)/'wide', 0, line_width_factor=2.5)
            self.assertEqual(default, explicit)
            self.assertEqual(wide['config']['line_width_factor'], 2.5)
            for original, changed in zip(default['pages'], wide['pages']):
                self.assertEqual(original['words'], changed['words'])
                self.assertEqual(original['source_font_id'], changed['source_font_id'])
                self.assertEqual(original['different_reference_font_id'], changed['different_reference_font_id'])
                self.assertAlmostEqual(changed['target_width'], 2.5 * original['target_width'])
                self.assertNotEqual(original['gt_spans'], changed['gt_spans'])

    def test_invalid_line_width_factor(self):
        for value in (0, -1, float('inf'), float('nan')):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    run(1, 42, Path(d), 0, line_width_factor=value)
                result = subprocess.run(
                    [sys.executable, '-m', 'alignheb.control', '--line-width-factor', str(value)],
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('positive and finite', result.stderr)


if __name__ == '__main__': unittest.main()
