"""Regression checks for the local pre-push artifact gate."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.check_git_artifacts import forbidden


CHECKER = Path(__file__).with_name("check_git_artifacts.py")


class ArtifactGateTests(unittest.TestCase):
    def test_artifact_suffixes_private_paths_and_large_blobs(self):
        for path in (
            "data/1241-P16.wptt", "dist/model.safetensors",
            "document_synth/fonts/math/font.ttf", "page.jpg",
            "ink_sep/runs/run/metrics.jsonl", "archive/orli-comparison/outputs/result.json",
        ):
            with self.subTest(path=path):
                self.assertTrue(forbidden(path, 5))
        self.assertTrue(forbidden("renamed_payload.txt", 1_000_001))
        self.assertFalse(forbidden("document_synth/fonts/math/manifest.json", 2000))

    def test_forced_index_and_history_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.run(
                    ["git", *args], cwd=root, check=True, capture_output=True, text=True
                )

            def check():
                return subprocess.run(
                    [sys.executable, str(CHECKER)], cwd=root, capture_output=True, text=True
                )

            git("init", "-q")
            git("config", "user.name", "Artifact test")
            git("config", "user.email", "artifacts@example.invalid")
            (root / "source.py").write_text("print('safe')\n")
            git("add", "source.py")
            self.assertEqual(check().returncode, 0)

            (root / "data").mkdir()
            (root / "data/1241-P16.wptt").write_bytes(b"fixture")
            git("add", "-f", "data/1241-P16.wptt")
            result = check()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("index: data/1241-P16.wptt", result.stderr)

            git("commit", "-qm", "fixture")
            git("rm", "-q", "--cached", "data/1241-P16.wptt")
            result = check()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("history: data/1241-P16.wptt", result.stderr)


if __name__ == "__main__":
    unittest.main()
