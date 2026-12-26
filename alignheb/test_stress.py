import unittest

from alignheb import control, stress


WORDS = ['מילה'] * 20
SPANS = [[0, 5], [5, 10], [10, 15], [15, 20]]


def _check_edit_deterministic_and_tracks_origins(mode):
    result = stress.edit(WORDS, SPANS, mode, 42)
    assert result == stress.edit(WORDS, SPANS, mode, 42)
    origins = result['origins']
    assert len(origins) == len(result['transcript'])
    assert result['deleted'] == [i for i in range(20) if i not in origins]
    assert all(any(i is not None and a <= i < b for i in origins) for a, b in SPANS)
    assert all(word == WORDS[i] for word, i in zip(result['transcript'], origins) if i is not None)
    assert all(word for word, i in zip(result['transcript'], origins) if i is None)
    if mode == 'edges':
        assert result['deleted'] == [0, 1, 18, 19]
    if mode in ('insert', 'mixed'):
        assert origins.count(None) == 3
        assert origins[0] is not None and origins[-1] is not None
    if mode in ('delete', 'mixed'):
        assert len(result['deleted']) == 3
        assert 0 not in result['deleted'] and 19 not in result['deleted']


def _check_short_lines_survive_and_small_pages_are_supported():
    result = stress.edit(['א', 'ב', 'ג'], [[0, 1], [1, 3]], 'edges', 1)
    assert result['deleted'] == [1]
    assert result['origins'] == [0, 2]
    assert stress.edit(['א'], [[0, 1]], 'mixed', 0)['origins'] == [0]


def _check_score_ignores_insertions_and_deletions():
    origins = [0, None, 2, None, 3, 5]
    truth = [[0, 3], [3, 6]]
    expected = {'exact_spans': 2, 'lines': 2, 'exact_boundaries': 1,
                'boundaries': 1, 'boundary_abs_error_sum': 0,
                'correct_words': 4, 'words': 4}
    assert stress.score([[0, 3], [3, 6]], truth, origins) == expected
    assert stress.score([[0, 4], [4, 6]], truth, origins) == expected
    wrong = stress.score([[0, 5], [5, 6]], truth, origins)
    assert wrong == dict(expected, exact_spans=0, exact_boundaries=0,
                         boundary_abs_error_sum=1, correct_words=3)


def _check_score_agrees_with_control_without_edits():
    pred = [[0, 4], [4, 12], [12, 15], [15, 20]]
    assert stress.score(pred, SPANS, list(range(20))) == control.score(pred, SPANS)


def _check_invalid_score_inputs(pred, truth, origins):
    with unittest.TestCase().assertRaises(ValueError):
        stress.score(pred, truth, origins)


def _check_invalid_edit_inputs():
    with unittest.TestCase().assertRaises(ValueError):
        stress.edit(WORDS, SPANS, 'unknown', 1)
    with unittest.TestCase().assertRaises(ValueError):
        stress.edit(['א'], [[0, 0], [0, 1]], 'edges', 1)


class StressTests(unittest.TestCase):
    def test_modes(self):
        for mode in ('edges', 'insert', 'delete', 'mixed'):
            with self.subTest(mode=mode):
                _check_edit_deterministic_and_tracks_origins(mode)

    def test_small(self):
        _check_short_lines_survive_and_small_pages_are_supported()

    def test_scoring(self):
        _check_score_ignores_insertions_and_deletions()
        _check_score_agrees_with_control_without_edits()

    def test_invalid(self):
        _check_invalid_edit_inputs()
        for case in [
            ([[0, 1]], [[0, 1], [1, 2]], [0]),
            ([[0, 2]], [[0, 2]], [1, 0]),
            ([[0, 1]], [[0, 2]], [2]),
            ([[1, 2]], [[0, 2]], [0, 1]),
        ]:
            with self.subTest(case=case):
                _check_invalid_score_inputs(*case)
