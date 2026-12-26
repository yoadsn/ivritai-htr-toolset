import json
import unittest

from alignheb.sinai import catalog, match_cutouts, read_page, sample_path, score_matched


def rectangle(x, y):
    return {"polygon_px": [[x, y], [x + 30, y], [x + 30, y + 8], [x, y + 8]]}


class SinaiTests(unittest.TestCase):
    def test_matches_follow_geometry_not_order(self):
        top, bottom, extra = rectangle(0, 0), rectangle(0, 20), rectangle(50, 0)
        self.assertEqual(match_cutouts([bottom, extra, top], [top, bottom], (100, 100)),
                         [{"page_index": 1, "iou": 1}, None, {"page_index": 0, "iou": 1}])

    def test_unmatched_lines_do_not_create_scored_boundaries(self):
        result = score_matched([[0, 2], [2, 4], [4, 6]], [[0, 2], None, [5, 6]], [0, None, 2])
        self.assertEqual(result, {"exact_spans": 1, "lines": 2, "exact_boundaries": 0,
                                  "boundaries": 0, "boundary_abs_error_sum": 0,
                                  "correct_words": 3, "words": 3})

    def test_checked_in_exports_match_page(self):
        if not catalog():
            self.skipTest("Sinai sample pairs unavailable")
        for sample in catalog():
            with self.subTest(sample=sample):
                page = read_page(sample)
                self.assertEqual(json.loads(sample_path(sample, ".json").read_text(encoding="utf-8")), page)
                self.assertEqual(sample_path(sample, ".txt").read_text(encoding="utf-8"),
                                 "\n".join(line["text"] for line in page["lines"]) + "\n")
