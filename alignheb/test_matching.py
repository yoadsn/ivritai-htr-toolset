import unittest

import numpy as np

from alignheb.matching import align, _project


def _cost(source, reference):
    return (np.asarray(source)[:, None] - np.asarray(reference)[None, :]) ** 2


class MatchingTests(unittest.TestCase):
    def test_skipped_cutout_does_not_steal_a_word(self):
        # Date on 0102: nearly vertical path, then a three-word greeting.
        path = [(0, 0), (0, 12/540), (1/540, 13/540), (.07, .093), (1, 1)]
        self.assertEqual(_project(path, [13/540, .093], [0, .021, .044, .068, 1]),
                         [[0, 0], [0, 3], [3, 4]])

    def test_middle_and_final_skips_but_not_short_aligned_lines(self):
        edges = [0, .3, .6, 1]
        self.assertEqual(_project([(0, 0), (.3, .3), (.3, .6), (1, 1)], [.3, .6], edges),
                         [[0, 1], [1, 1], [1, 3]])
        self.assertEqual(_project([(0, 0), (1, .9), (1, 1)], [.9], edges), [[0, 3], [3, 3]])
        self.assertEqual(_project([(0, 0), (1, 1)], [.01], edges), [[0, 1], [1, 3]])

    def check_path(self, path):
        p = np.asarray(path)
        self.assertEqual(tuple(p[0]), (0, 0))
        self.assertEqual(tuple(p[-1]), (1, 1))
        self.assertTrue(np.all(np.diff(p, axis=0) >= 0))

    def test_clean_alignment_and_partition(self):
        x = np.arange(24, dtype=float)
        spans, path = align(_cost(x, x), [.25, .5, .75], [0, .25, .5, .75, 1])
        self.assertEqual(spans, [[0, 1], [1, 2], [2, 3], [3, 4]])
        self.check_path(path)

    def test_unmatched_runs_at_edges_and_inside(self):
        for start in (0, 8, 18):
            for axis in (0, 1):
                with self.subTest(start=start, axis=axis):
                    x = np.arange(24, dtype=float)
                    a, b = x.copy(), x.copy()
                    a[start:start + 4] = 1000 + np.arange(4)
                    b[12:16] = 2000 + np.arange(4)
                    cost = _cost(a, b)
                    _, path = align(cost.T if axis else cost, [.5], [0, .5, 1])
                    self.check_path(path)
                    steps = np.diff(path, axis=0)
                    self.assertTrue(np.any((steps[:, 0] == 0) & (steps[:, 1] > 0)))
                    self.assertTrue(np.any((steps[:, 1] == 0) & (steps[:, 0] > 0)))

    def test_short_and_ambiguous_inputs_still_partition(self):
        spans, path = align(np.zeros((1, 1)), [.3, .6], [0, .2, .5, 1])
        self.assertEqual(spans, [[0, 1], [1, 2], [2, 3]])
        self.check_path(path)
        self.assertEqual(align(np.zeros((2, 2)), [], [0, 1])[0], [[0, 1]])

    def test_offset_matches_move_boundary(self):
        # Source starts with four unmatched frames, reference ends with four.
        source = np.r_[np.arange(100, 104), np.arange(16)]
        reference = np.r_[np.arange(16), np.arange(200, 204)]
        spans, path = align(_cost(source, reference), [.6], [0, .4, .6, 1])
        self.assertEqual(spans, [[0, 1], [1, 3]])
        self.check_path(path)

    def test_weak_evidence_does_not_make_skipping_both_sides_cheaper(self):
        cost = np.full((80, 80), .03)
        for dtw_steps in (False, True):
            spans, path = align(cost, [.5], [0, .25, .5, .75, 1], dtw_steps=dtw_steps)
            self.assertEqual(spans, [[0, 2], [2, 4]])
            self.assertTrue(np.all(np.diff(path, axis=0) > 0))

    def test_invalid_inputs(self):
        cases = [
            (np.zeros((0, 0)), [], [0, 1]),
            (np.zeros((2, 3)), [], [0, 1]),
            (np.array([[np.nan]]), [], [0, 1]),
            (np.ones((2, 2)), [.5, .5], [0, .5, 1]),
            (np.ones((2, 2)), [.5], [0, 1]),
            (np.ones((2, 2)), [], [.1, 1]),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                align(*args)
