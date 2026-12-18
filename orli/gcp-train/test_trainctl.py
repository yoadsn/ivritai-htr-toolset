"""Unit tests for ORLI GCP Cloud Run L4 training control plane and entrypoint config."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import entrypoint_config as ec
import trainctl as ctl


class TestOrliEntrypointConfig(unittest.TestCase):
    def test_default_v41_args_and_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mount = Path(tmp)
            (mount / "pretrained").mkdir()
            (mount / "pretrained" / "orli_base.safetensors").write_bytes(b"stub")
            (mount / "probes").mkdir()
            (mount / "probes" / "w_n3.jpeg").write_bytes(b"stub")

            argv = ec.orli_args("v41-test", 1500, mount, resume=False, env={})
            self.assertIn("--encoder-input-mode", argv)
            self.assertEqual(argv[argv.index("--encoder-input-mode") + 1], "rlum9ch")
            self.assertEqual(argv[argv.index("--mask-stem-mode") + 1], "rlum_ms")
            self.assertEqual(argv[argv.index("--heavy-bleed-ratio") + 1], "0.18")
            self.assertEqual(argv[argv.index("--faint-ink-ratio") + 1], "0.18")
            self.assertEqual(argv[argv.index("--shadow-aug-ratio") + 1], "0.25")
            self.assertIn("--enable-ink-mask", argv)
            self.assertIn("--detach-mask-neck", argv)
            self.assertIn("--no-train-mask-only", argv)
            self.assertIn("--layout-probe", argv)
            self.assertNotIn("--resume", argv)

            argv_res = ec.orli_args("v41-test", 1500, mount, resume=True, env={})
            self.assertIn("--resume", argv_res)
            self.assertEqual(argv_res[argv_res.index("--resume") + 1], str(mount / "runs" / "v41-test"))

    def test_weights_ref_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mount = Path(tmp)
            for bad in ("../escape.safetensors", "gs://bucket/a.safetensors", "run/other/best.safetensors", "pretrained/bad.pt"):
                with self.assertRaises(ValueError):
                    ec.weights_path(bad, mount)
            (mount / "runs" / "prev-run" / "checkpoints").mkdir(parents=True)
            ckpt = mount / "runs" / "prev-run" / "checkpoints" / "latest.safetensors"
            ckpt.write_bytes(b"stub")
            self.assertEqual(ec.weights_path("prev-run/checkpoints/latest.safetensors", mount), ckpt)


class TestOrliTrainCtl(unittest.TestCase):
    def test_gcloud_optional_missing_messages(self) -> None:
        with patch.object(ctl, "PROJECT", "proj"), patch.object(ctl, "ACCOUNT", "acct@example.com"), patch.object(ctl, "BUCKET", "bkt"):
            for err in (
                "ERROR: (gcloud.storage.cat) The following URLs matched no objects or files: gs://bkt/x",
                "ERROR: (gcloud.storage.ls) One or more URLs matched no objects.",
                "ERROR: (gcloud.storage.ls) gs://bkt/x not found: 404.",
            ):
                fake = subprocess.CompletedProcess(["gcloud"], 1, stdout="", stderr=err)
                with patch("subprocess.run", return_value=fake):
                    self.assertIsNone(ctl.gcloud("storage", "ls", "gs://bkt/x", optional=True))

            denied = subprocess.CompletedProcess(["gcloud"], 1, stdout="", stderr="ERROR: Permission denied")
            with patch("subprocess.run", return_value=denied):
                with self.assertRaises(RuntimeError):
                    ctl.gcloud("storage", "ls", "gs://bkt/x", optional=True)

    def test_prepare_and_submit_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(ctl, "SPECS", Path(tmp)), \
             patch.object(ctl, "PROJECT", "proj"), \
             patch.object(ctl, "ACCOUNT", "acct@example.com"), \
             patch.object(ctl, "BUCKET", "bkt"), \
             patch.object(ctl, "job_image", return_value=("img:v1", "deadbeef", "1")), \
             patch.object(ctl, "active_execution", return_value=None), \
             patch.object(ctl, "remote_json", return_value=None), \
             patch("subprocess.check_output", side_effect=["deadbeef\n", ""]), \
             patch.object(ctl, "gcloud", side_effect=["gs://bkt/pretrained/orli_base.safetensors", "", "submitted"]) as cloud:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(ctl.main(["prepare", "v41-canary", "--steps", "1200", "--heavy-bleed-ratio", "0.15"]), 0)
                self.assertEqual(ctl.main(["submit", "v41-canary"]), 0)
            spec = json.loads((Path(tmp) / "v41-canary.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["steps"], 1200)
            self.assertEqual(spec["training"]["heavy_bleed_ratio"], 0.15)
            self.assertEqual(spec["training"]["mask_stem_mode"], "rlum_ms")
            exec_call = cloud.call_args_list[-1].args
            self.assertEqual(exec_call[:3], ("run", "jobs", "execute"))
            env_arg = next(a for a in exec_call if a.startswith("--update-env-vars="))
            self.assertIn("ORLI_MASK_STEM_MODE=rlum_ms", env_arg)
            self.assertIn("ORLI_FAINT_INK_RATIO=0.18", env_arg)
            self.assertIn("ORLI_SHADOW_AUG_RATIO=0.25", env_arg)

    def test_show_status_detects_failed_execution(self) -> None:
        failed_exec = {
            "metadata": {"name": "orli-train-l4-abc"},
            "status": {
                "logUri": "https://console.cloud.google.com/logs",
                "conditions": [{"type": "Completed", "status": "False"}],
            },
        }
        with patch.object(ctl, "BUCKET", "bkt"), \
             patch.object(ctl, "remote_json", return_value=None), \
             patch.object(ctl, "latest_execution", return_value=failed_exec):
            with self.assertRaises(RuntimeError):
                ctl.show_status("v41-broken")


if __name__ == "__main__":
    unittest.main()
