"""Contract tests for the monorepo's development and inference boundaries."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.request import urlopen

import document_synth.synth as synth
import ink_sep.synth as old_synth
import ink_sep.viewer as old_viewer
import workbench.viewer as viewer


ROOT = Path(__file__).resolve().parent.parent


def imported_modules(path: Path) -> set[str]:
    return {name.split(".", 1)[0] for name in imported_names(path)}


def imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    package = parts[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package[: len(package) - node.level + 1]
                name = ".".join(prefix + ([node.module] if node.module else []))
            else:
                name = node.module
            if name:
                names.add(name)
                if node.level and not node.module:
                    names.update(f"{name}.{alias.name}" for alias in node.names)
    return names


class TestRepoBoundaries(unittest.TestCase):
    def test_second_baseline_preview_keeps_the_contiguous_passage(self):
        for mode, seed, mark, length in (
            ("insertion", 189950269, "caret", "mixed"),
            ("insertion", 1954938248, "wedge", "4"),
            ("insertion", 1954938248, "arrow", "half"),
            ("insertion", 189950269, "ramp", "1"),
            ("spillover", 139331633, "mixed", "mixed"),
        ):
            with self.subTest(mode=mode, mark=mark, length=length):
                preview = viewer.build_htr_artifact_preview({
                    "case": [mode], "seed": [str(seed)], "insertion_mark": [mark],
                    "insertion_length": [length],
                })
                transcript = preview["transcript"].splitlines()
                punctuation = str.maketrans("", "", ".,")
                passage = viewer._SECOND_BASELINE_PASSAGE.translate(punctuation).split()
                rendered = " ".join(transcript).translate(punctuation).split()
                self.assertEqual(rendered, passage[:len(rendered)])
                self.assertTrue(preview["lines"])
                for line in preview["lines"]:
                    edit = line["second_baseline"]
                    words = line["text"].split()
                    start = edit["word_index"]
                    end = start + len(edit["text"].split())
                    self.assertEqual(edit["mode"], mode)
                    self.assertEqual(" ".join(words[start:end]), edit["text"])
                    self.assertEqual(transcript[line["number"] - 1], line["text"])
                    self.assertGreater(start, 0)
                    if mode == "insertion":
                        self.assertEqual(edit["style"], mark)
                        self.assertLess(end, len(words))
                        if length == "4":
                            self.assertEqual(end - start, 4)
                        if length == "half":
                            self.assertGreaterEqual(end - start, 3)
                    else:
                        self.assertEqual(end, len(words))
                    self.assertEqual(len(line["polygon"].split()), 32)

    def test_htr_overwrite_preview_keeps_intended_text_and_saves_review(self):
        query = {"case": ["disfluency"], "disfluency_mode": ["overwrite_run"], "seed": ["44"]}
        mixed = viewer.build_htr_artifact_preview(query)
        same = viewer.build_htr_artifact_preview({**query, "overwrite_face": ["same"]})
        alternate = viewer.build_htr_artifact_preview({**query, "overwrite_face": ["alternate"]})
        self.assertEqual(mixed["config"]["overwrite_face"], "mixed")
        self.assertEqual(mixed["transcript"], same["transcript"])
        self.assertTrue(any(
            0 < len(row["disfluency"]["alternate_letter_indices"]) < len(row["disfluency"]["intended"])
            for row in mixed["lines"]
        ))
        self.assertEqual(same["transcript"], alternate["transcript"])
        self.assertNotEqual(same["page_image"], alternate["page_image"])
        line = alternate["lines"][0]
        edit = line["disfluency"]
        self.assertEqual(edit["mode"], "overwrite_run")
        self.assertTrue(edit["overwrite_font"])
        self.assertEqual(line["text"].split()[edit["word_index"]], edit["word"])
        start = edit["letter_index"]
        self.assertEqual(edit["alternate_letter_indices"], list(range(start, start + len(edit["intended"]))))
        self.assertEqual(edit["word"][start:start + len(edit["abandoned"])], edit["intended"])
        self.assertNotEqual(edit["intended"], edit["abandoned"])
        self.assertIn(line["text"], alternate["transcript"].splitlines())
        with tempfile.TemporaryDirectory() as directory:
            record = viewer.save_htr_feedback({
                "scope": "line", "note": "Earlier stroke too strong",
                "config": alternate["config"], "resolved": alternate["resolved"],
                "page_text": alternate["transcript"], "page_image": alternate["page_image"],
                "line_image": line["image"], "line": {key: line[key] for key in ("number", "text", "disfluency")},
            }, Path(directory))
            saved = viewer.list_htr_feedback(Path(directory))[0]
            self.assertEqual(saved, record)
            self.assertEqual(saved["line"]["disfluency"], edit)
            self.assertTrue((Path(directory) / record["id"] / "line.png").is_file())

    def test_htr_text_source_preview_wraps_one_contiguous_passage(self):
        sentences = (
            "אחרי הגשם הילדים מצאו שלולית גדולה ליד הכניסה והתעכבו שם כי רצו לראות "
            "איך השתקפות העננים זזה לאט על פני המים כשעברה רוח קלה.",
            "לאחר מכן הם המשיכו יחד בדרך לבית הספר.",
        )
        with tempfile.TemporaryDirectory() as directory:
            sources = {
                "first.txt": sentences,
                "second.txt": ("בבוקר פתחה החנות והלקוחות נכנסו ראשונים.",),
            }
            paths = tuple(Path(directory) / name for name in sources)
            for path in paths:
                path.write_text("\n".join(sources[path.name]) + "\n", encoding="utf-8")
            preview = viewer.build_htr_artifact_preview(
                {"case": ["text_source"], "seed": ["3"]}, corpus_paths=paths,
            )
        self.assertEqual({line["text_source"] for line in preview["lines"]}, {"first.txt"})
        page_lines = preview["transcript"].splitlines()
        self.assertGreater(len(page_lines), 1)
        page_text = " ".join(page_lines)
        self.assertTrue(page_text.startswith(sentences[0]))
        self.assertIn("לאחר מכן", page_text)
        self.assertTrue(" ".join(sentences).startswith(page_text))
        for line in preview["lines"]:
            self.assertIn(line["text"], page_lines)

    def test_compatibility_aliases_and_assets(self):
        self.assertIs(synth, old_synth)
        self.assertIs(viewer, old_viewer)
        self.assertTrue(viewer.HTML_PATH.is_file())
        self.assertEqual(synth.HEBREW_ZIP, synth.ASSET_ROOT / "hebrew-fonts.zip")
        self.assertTrue((synth.TEXTURE_DIR / "manifest.json").is_file())
        self.assertTrue((synth.EXOTIC_FONT_DIR / "manifest.json").is_file())

    def test_generator_does_not_import_models(self):
        for name in ("synth.py", "page3d.py", "math_render.py"):
            modules = imported_modules(ROOT / "document_synth" / name)
            self.assertFalse(modules & {"ink_sep", "orli_ft", "workbench"})

    def test_inference_has_no_training_or_workbench_imports(self):
        files = [
            ROOT / "orli_ft" / name
            for name in ("__init__.py", "model.py", "pipeline.py", "seam_polygon.py", "server.py")
        ] + list((ROOT / "orli_ft" / "core").rglob("*.py"))
        for path in files:
            with self.subTest(path=path.relative_to(ROOT)):
                modules = imported_modules(path)
                self.assertFalse(modules & {"ink_sep", "document_synth", "workbench"})
                self.assertFalse(
                    imported_names(path)
                    & {"orli_ft.data", "orli_ft.train", "orli_ft.donated_align", "orli_ft.package"}
                )
        self.assertIn("document_synth.synth", imported_names(ROOT / "orli_ft/data.py"))
        self.assertIn("document_synth.synth", imported_names(ROOT / "ink_sep/train.py"))
        for name in ("train.py", "data.py", "donated_align.py"):
            self.assertNotIn("ink_sep", imported_modules(ROOT / "orli_ft" / name))

    def test_generator_imports_without_model_source(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "document_synth"
            dest.mkdir()
            for name in (
                "__init__.py", "synth.py", "layouts.py", "page3d.py", "math_render.py",
                "crossouts.py", "overcrops.py", "hebrew_words.txt", "english_words.txt",
            ):
                shutil.copyfile(ROOT / "document_synth" / name, dest / name)
            result = subprocess.run(
                [sys.executable, "-c",
                 "import importlib.util, json; from document_synth.synth import SynthConfig; "
                 "print(json.dumps({'seed': SynthConfig(seed=17).seed, "
                 "'no_inksep': importlib.util.find_spec('ink_sep') is None, "
                 "'no_orli': importlib.util.find_spec('orli_ft') is None}))"],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": directory},
                capture_output=True,
                text=True,
                check=True,
            )
            result_data = json.loads(result.stdout)
            self.assertEqual(result_data, {"seed": 17, "no_inksep": True, "no_orli": True})

    def test_inference_docker_context_isolated_from_training(self):
        from orli_ft.package import DOCKERIGNORE_INFER, DOCKERFILE_INFER

        self.assertIn("**\n!orli_ft/", DOCKERIGNORE_INFER)
        self.assertNotIn("!orli_ft/data.py", DOCKERIGNORE_INFER)
        self.assertNotIn("!document_synth/", DOCKERIGNORE_INFER)
        self.assertNotIn("COPY document_synth", DOCKERFILE_INFER)
        self.assertIn("COPY document_synth", (ROOT / "inksep/gcp-train/Dockerfile").read_text())
        orli_train_df = (ROOT / "orli/gcp-train/Dockerfile").read_text()
        self.assertIn("COPY document_synth", orli_train_df)
        self.assertNotIn("COPY ink_sep/*.py", orli_train_df)

    def test_workbench_start_does_not_load_orli(self):
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys, workbench.viewer; "
             "assert not any(name == 'orli_ft' or name.startswith('orli_ft.') "
             "for name in sys.modules)"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout, "")

    def test_workbench_http_and_legacy_entrypoint(self):
        server = viewer._ViewerServer(("127.0.0.1", 0), viewer.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/") as response:
                html = response.read().decode("utf-8")
            self.assertIn("line-cutouts", html)
            self.assertIn("donated-align", html)
            for endpoint in ("/api/options", "/api/orli_runs", "/api/line_cutouts/sources"):
                with self.subTest(endpoint=endpoint):
                    with urlopen(f"http://127.0.0.1:{server.server_port}{endpoint}") as response:
                        self.assertEqual(response.status, 200)
                        self.assertIsInstance(json.load(response), dict)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
