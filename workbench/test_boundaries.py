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
