import base64
import json
import random
import sys
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import alignheb
from alignheb import control, visual


class VisualTests(unittest.TestCase):
    def test_gap_cost_matches_descriptor_length_normalization(self):
        a = np.arange(6, dtype=np.float32).reshape(3, 2)
        b = np.arange(10, dtype=np.float32).reshape(5, 2)
        raw = ((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2)
        np.testing.assert_allclose(visual.gap_cost(raw), visual.descriptor_dtw(a, b)[0])

    def test_jepa_opt_in_and_display(self):
        from alignheb import matching
        image = Image.new("L", (24, 24), 255)
        for x in range(4, 20):
            for y in range(4, 20):
                image.putpixel((x, y), 0)
        images = [image, image.copy()]
        raw = np.array([[.1, .4, .8], [.8, .4, .1]])
        calls = []
        def solve(*args, **kwargs):
            calls.append((args, kwargs))
            return raw, [.5]
        module = types.ModuleType("alignheb.jepa_align")
        module.solve = solve
        args = (images, image, [(0., .4), (.6, 1.)], [1, 1], ["א", "ב"], "font")
        with patch.dict(sys.modules, {"alignheb.jepa_align": module}), \
             patch.object(alignheb, "jepa_align", module, create=True), \
             patch.object(control, "measure_reference", return_value=([1, 1], 1)), \
             patch.object(visual.Path, "is_file", return_value=False):
            predictions, details = visual._solve(*args, True, jepa=True)
            self.assertIs(calls[0][0][0], images)
            self.assertIs(calls[0][0][1], image)
            edges = calls[0][0][2]
            self.assertEqual(calls[0][1], {"cap": False})
            self.assertEqual(calls[1][0], calls[0][0])
            self.assertEqual(calls[1][1], {"cap": False, "height": 96, "pooling": "mean"})
            expected, path = matching.align(visual.gap_cost(raw), [.5], edges)
            for name in ("jepa_gap", "jepa_pool_gap"):
                self.assertEqual(predictions[name], expected)
                self.assertEqual(details[name]["path"], [list(p) for p in path])
                self.assertTrue(details[name]["heatmap_png"].startswith("data:image/png;base64,"))
                self.assertEqual(details[name]["seams"], [.5])
                self.assertEqual(details[name]["word_edges"], edges)
                zoom = details[name]["closeup"]
                self.assertEqual(zoom["size"], 3)
                self.assertEqual(len(zoom["lines"]), 2)
                for i, part in enumerate(zoom["lines"]):
                    decoded = np.frombuffer(base64.b64decode(part["cost_u16"]), dtype="<u2")
                    matrix = decoded.reshape(part["y1"] - part["y0"], part["x1"] - part["x0"])
                    expected_cost = visual.gap_cost(raw)[part["y0"]:part["y1"], part["x0"]:part["x1"]]
                    np.testing.assert_allclose(matrix * (2 / 65535), expected_cost, atol=2 / 65535)
                    self.assertLessEqual(part["y0"], int(i * 1.5))
                self.assertEqual(zoom["reference_bbox"], [4, 4, 20, 20])
            for result in (visual._solve(*args, True)[0], visual._solve(*args, False, jepa=False)[0]):
                self.assertNotIn("jepa_gap", result)
                self.assertNotIn("jepa_pool_gap", result)
        with patch.dict(sys.modules, {"alignheb.jepa_align": module}), \
             patch.object(alignheb, "jepa_align", module, create=True), \
             patch.object(control, "measure_reference", return_value=([1, 1], 1)), \
             patch.object(visual.Path, "is_file", lambda p: p.name == "jepa-731-25000.pt"):
            for display, jepa, expected_present in ((True, None, True), (False, None, False),
                                                     (True, False, False), (False, True, True)):
                result = visual._solve(*args, display, jepa=jepa)[0]
                for name in ("jepa_gap", "jepa_pool_gap"):
                    self.assertEqual(name in result, expected_present)
        self.assertEqual(len(calls), 6)

    def test_jepa_closeup_handles_skipped_and_edge_spans(self):
        from alignheb import matching
        image = Image.new("L", (12, 12), 0)
        raw = np.arange(16, dtype=np.float32).reshape(4, 4) / 10
        module = types.ModuleType("alignheb.jepa_align")
        module.solve = lambda *args, **kwargs: (raw, [.25, .75])
        spans = [[0, 1], [1, 1], [1, 3]]
        args = ([image] * 3, image, [(0, .2), (.3, .5), (.6, .9)],
                [1] * 3, ["א", "ב", "ג"], "font")
        with patch.dict(sys.modules, {"alignheb.jepa_align": module}), \
             patch.object(alignheb, "jepa_align", module, create=True), \
             patch.object(control, "measure_reference", return_value=([1] * 3, 1)), \
             patch.object(visual.Path, "is_file", return_value=False), \
             patch.object(matching, "align", return_value=(spans, [(0., 0.), (1., 1.)])):
            _, details = visual._solve(*args, True, jepa=True)
        zoom = details["jepa_gap"]["closeup"]["lines"]
        self.assertEqual(zoom[0]["x0"], 0)
        self.assertEqual(zoom[2]["x1"], 4)
        self.assertEqual((zoom[1]["x0"], zoom[1]["x1"]), (0, 4))

    def test_rtl_features_do_not_mirror_image(self):
        image = Image.new("L", (20, 24), 255)
        for y in range(2, 10):
            for x in range(14, 19):
                image.putpixel((x, y), 0)
        before = image.tobytes()
        feature = visual.features(image, stride=1)
        self.assertEqual(image.tobytes(), before)
        self.assertGreater(feature[:5, :2].sum(), feature[-5:, :2].sum())

    def test_visual_closeups_encode_each_methods_actual_cost(self):
        from alignheb import matching
        image = Image.new("L", (24, 24), 255)
        image.paste(0, (4, 3, 19, 15))
        args = ([image, image.copy()], image, [(0, .4), (.6, 1)],
                [1, 1], ["א", "ב"], "font")
        frames = np.array([[0., 1.], [1., 0.]], dtype=np.float32)
        cost, _ = visual.descriptor_dtw(np.concatenate([frames, frames]), frames)
        with patch.object(control, "measure_reference", return_value=([1, 1], 1)), \
             patch.object(visual.Path, "is_file", lambda p: p.name == "paired.pt"), \
             patch("alignheb.encoder.describe", return_value=frames):
            predictions, details = visual._solve(*args, True, jepa=False)
            without_display, _ = visual._solve(*args, False, jepa=False)
        self.assertEqual(predictions, without_display)
        for name in ("projection_dtw", "gradient_dtw", "paired_dtw", "paired_gap", "paired_hybrid"):
            zoom = details[name]["closeup"]
            self.assertEqual(zoom["metric"], "mse")
            self.assertEqual(len(zoom["lines"]), 2)
            if name.startswith("paired"):
                for part in zoom["lines"]:
                    values = np.frombuffer(base64.b64decode(part["cost_u16"]), dtype="<u2")
                    values = values.reshape(part["y1"]-part["y0"], part["x1"]-part["x0"])
                    np.testing.assert_allclose(values * zoom["cost_scale"] / 65535,
                        cost[part["y0"]:part["y1"], part["x0"]:part["x1"]],
                        atol=zoom["cost_scale"] / 65535)

    def test_baseline_closeups_use_projection_cost_and_own_spans(self):
        image = Image.new("L", (24, 24), 255)
        image.paste(0, (3, 4, 20, 18))
        args = ([image] * 4, image, [(i / 8, (i + .5) / 8) for i in range(8)],
                [1] * 4, ["א"] * 8, "font")
        expected = {
            "equal_words": [[0, 2], [2, 4], [4, 6], [6, 8]],
            "characters": [[0, 1], [1, 2], [2, 5], [5, 8]],
            "rendered_width": [[0, 3], [3, 4], [4, 5], [5, 8]],
        }
        cost = np.arange(256, dtype=np.float32).reshape(16, 16) / 255
        path = [((i + .5) / 16, (i + .5) / 16) for i in range(16)]
        with patch.object(control, "measure_reference", return_value=([1] * 8, 1)), \
             patch.object(control, "equal_partition", return_value=expected["equal_words"]), \
             patch.object(control, "partition", side_effect=[expected["characters"], expected["rendered_width"]]), \
             patch.object(visual, "dtw", return_value=(cost, path)), \
             patch.object(visual.Path, "is_file", return_value=False):
            predictions, details = visual._solve(*args, True, jepa=False)
        projection = details["projection_dtw"]
        for name, spans in expected.items():
            self.assertEqual(predictions[name], spans)
            info = details[name]
            self.assertNotIn("heatmap_png", info)
            self.assertEqual(info["seams"], projection["seams"])
            self.assertEqual(info["word_edges"], projection["word_edges"])
            zoom = info["closeup"]
            self.assertTrue(zoom["diagnostic"])
            self.assertEqual(zoom["metric"], "mse")
            self.assertEqual(zoom["cost_scale"], projection["closeup"]["cost_scale"])
            for i, part in enumerate(zoom["lines"]):
                edges = info["word_edges"]
                self.assertEqual(part["x0"], int(edges[spans[max(0, i-1)][0]] * 16))
                self.assertEqual(part["x1"], int(np.ceil(edges[spans[min(3, i+1)][1]] * 16)))
                data = np.frombuffer(base64.b64decode(part["cost_u16"]), dtype="<u2")
                actual = data.reshape(part["y1"]-part["y0"], part["x1"]-part["x0"])
                np.testing.assert_allclose(actual * zoom["cost_scale"] / 65535,
                    cost[part["y0"]:part["y1"], part["x0"]:part["x1"]],
                    atol=zoom["cost_scale"] / 65535)

    def test_identity_path_and_seam_projection(self):
        rng = np.random.default_rng(42)
        x = rng.random((40, 8), dtype=np.float32)
        cost, path = visual.dtw(x, x, True)
        self.assertTrue(all(abs(a-b) < .03 for a, b in path))
        self.assertLess(float(np.diag(cost).max()), 1e-5)
        spans = visual.project_seams(path, [.25, .75], [0, .25, .5, .75, 1])
        self.assertEqual(spans, [[0, 1], [1, 3], [3, 4]])

    def test_projection_enforces_nonempty_spans(self):
        path = [(0., 0.), (.01, .5), (1., 1.)]
        spans = visual.project_seams(path, [.2, .3], [0., .25, .5, .75, 1.])
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 4)
        self.assertTrue(all(a < b for a, b in spans))
        self.assertEqual(spans[0][1], spans[1][0])

    def test_control_pairing_and_no_ground_truth_input(self):
        fonts = control.eligible_fonts()
        if len(fonts) < 2:
            self.skipTest("font asset unavailable")
        rng = random.Random(42)
        source, reference = rng.sample(fonts, 2)
        words = [rng.choice(control.WORDS) for _ in range(rng.randint(45, 80))]
        control_page = control.synthesize(rng, source["id"], words, line_width_factor=1.)
        original_solver = visual._solve
        observed = []
        def wrapped(*args):
            observed.append(args)
            return original_solver(*args)
        with patch.object(visual, "_solve", side_effect=wrapped):
            result = visual.experiment_page(42, 0, 1., .2)
        self.assertEqual(result["words"], words)
        self.assertEqual(result["gt_spans"], control_page["gt_spans"])
        self.assertEqual([line["width"] for line in result["lines"]], control_page["widths"])
        self.assertEqual(result["transcript"], control.corrupt(words, .2, random.Random(100062))[0])
        self.assertEqual(len(observed[0]), 7)  # images, reference, intervals, widths, transcript, reference font, display
        self.assertNotEqual(source["id"], reference["id"])
        json.dumps(result)
        for name, r in result["results"].items():
            self.assertEqual(r["counts"], control.score(r["spans"], result["gt_spans"]), name)
        for name in ("projection_dtw", "gradient_dtw"):
            self.assertTrue(result["results"][name]["heatmap_png"].startswith("data:image/png;base64,"))
        self.assertEqual(len(result["features"]["channels"]), 8)
        self.assertEqual(len(result["features"]["source"]), len(result["features"]["source_positions"]))

    def test_truth_changes_scores_not_predictions(self):
        actual = control.synthesize
        def altered(*args, **kwargs):
            page = actual(*args, **kwargs)
            spans = [s[:] for s in page["gt_spans"]]
            for i in range(len(spans) - 1):
                if spans[i + 1][1] - spans[i + 1][0] > 1:
                    spans[i][1] += 1
                    spans[i + 1][0] += 1
                    break
            page["gt_spans"] = spans
            return page
        normal = visual._page(42, 0, 1., .2, False)
        with patch.object(control, "synthesize", side_effect=altered):
            changed = visual._page(42, 0, 1., .2, False)
        self.assertNotEqual(normal["gt_spans"], changed["gt_spans"])
        for name in normal["results"]:
            self.assertEqual(normal["results"][name]["spans"], changed["results"][name]["spans"])

    def test_determinism_and_factor_pairing(self):
        start = time.monotonic()
        a = visual._page(42, 1, 1., .1, False)
        b = visual._page(42, 1, 1., .1, False)
        wide = visual._page(42, 1, 2.5, .1, False)
        self.assertEqual(a, b)
        for key in ("words", "transcript", "changed_indices", "source_font", "reference_font"):
            self.assertEqual(a[key], wide[key])
        self.assertLess(time.monotonic() - start, 30)


if __name__ == "__main__":
    unittest.main()
