import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).with_name("trainctl.py")
spec = importlib.util.spec_from_file_location("trainctl", MODULE)
ctl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctl)
CONFIG_MODULE = Path(__file__).with_name("entrypoint_config.py")
cfg_spec = importlib.util.spec_from_file_location("entrypoint_config", CONFIG_MODULE)
cfg = importlib.util.module_from_spec(cfg_spec)
cfg_spec.loader.exec_module(cfg)


class TrainCtlTests(unittest.TestCase):
    def setUp(self):
        self.cloud_config = (
            patch.object(ctl, "PROJECT", "test-project"),
            patch.object(ctl, "ACCOUNT", "tester@example.invalid"),
            patch.object(ctl, "BUCKET", "test-training-bucket"),
        )
        for setting in self.cloud_config:
            setting.start()
            self.addCleanup(setting.stop)

    def test_stage1_plan_args_submission_and_capability_guard(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            args = ctl.parser().parse_args(["prepare", "stage1-test", "--stage", "stage1",
                                            "--steps", "550", "--lr", "0.0004",
                                            "--batch-size", "3"])
            ctl.prepare(args)
            plan = ctl.load_spec("stage1-test")
            self.assertEqual(plan["training"]["warmup_steps"], 30)
            self.assertEqual(plan["training"]["batch_size"], 3)
            argv = cfg.stage1_args("stage1-test", 550, Path("/mnt/inksep"), True,
                                   {"INKSEP_LR": "0.0004", "INKSEP_BATCH_SIZE": "3"})
            self.assertEqual(argv[argv.index("--resume") + 1], "/mnt/inksep/runs/stage1-test")
            self.assertEqual(argv[argv.index("--lr") + 1], "0.0004")
            self.assertEqual(argv[argv.index("--batch-size") + 1], "3")
            self.assertEqual(argv[argv.index("--page-loss-weight") + 1], "0.5")
            with patch.object(ctl, "job_image", return_value=("image", "abc", "2")), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc\n"), \
                 patch.object(ctl, "stage1_supported", return_value=False):
                with self.assertRaisesRegex(ValueError, "Stage 1-capable"):
                    ctl.submit(argparse.Namespace(run_id="stage1-test", resume=False, wait=False))
            with patch.object(ctl, "job_image", return_value=("image", "abc", "2")), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc\n"), \
                 patch.object(ctl, "stage1_supported", return_value=True), \
                 patch.object(ctl, "active_execution", return_value=None), \
                 patch.object(ctl, "remote_json", return_value=None), \
                 patch.object(ctl, "gcloud", side_effect=["", "submitted"]) as cloud:
                ctl.submit(argparse.Namespace(run_id="stage1-test", resume=False, wait=False))
            command = " ".join(cloud.call_args.args)
            self.assertIn("INKSEP_STAGE=stage1", command)
            self.assertIn("INKSEP_BATCH_SIZE=3", command)
            self.assertNotIn("INKSEP_CLDICE", command)

    def test_stage1_monitor_displays_metrics(self):
        status = {"stage": "stage1_ink_region", "state": "running", "step": 50,
                  "total_steps": 550, "latest_val": {"ink_pixel_recall": 97.2, "region_f1": 0.8,
                  "real_0p1_right_floral_fpr": 4.0}}
        out = io.StringIO()
        with patch.object(ctl, "remote_json", return_value=status), \
             patch.object(ctl, "latest_execution", return_value=None), \
             patch.object(ctl, "gcloud", return_value=None), contextlib.redirect_stdout(out):
            ctl.show_status("stage1-test")
        self.assertIn("ink_pixel_recall: 97.2", out.getvalue())
        self.assertIn("real_0p1_right_floral_fpr: 4.0", out.getvalue())
        self.assertNotIn("local ink F1", out.getvalue())

    def test_rejects_path_traversal_and_invalid_ids(self):
        for name in ("../other", "a/b", "-bad", "space here", "a" * 81):
            with self.assertRaises(argparse.ArgumentTypeError):
                ctl.run_id(name)
        self.assertEqual(ctl.run_id("v12-scratch_01"), "v12-scratch_01")

    def test_missing_gcs_object_is_optional_for_cat_and_ls(self):
        for error in (
            "The following URLs matched no objects or files:",
            "One or more URLs matched no objects.",
            "gs://bucket/missing not found: 404.",
        ):
            with patch.object(ctl.subprocess, "run", return_value=argparse.Namespace(
                returncode=1, stdout="", stderr=f"ERROR: (gcloud.storage.ls) {error}",
            )):
                self.assertIsNone(ctl.gcloud("storage", "ls", "gs://bucket/missing", optional=True))

    def test_copy_race_is_optional_but_other_copy_errors_are_not(self):
        missing = argparse.Namespace(
            returncode=1, stdout="",
            stderr="ERROR: Task 'file:///local/metrics.jsonl' failed: GcsNotFoundError('')",
        )
        with patch.object(ctl.subprocess, "run", return_value=missing):
            self.assertIsNone(ctl.gcloud("storage", "cp", "gs://bucket/metrics.jsonl", "/local/metrics.jsonl", optional=True))
            with self.assertRaisesRegex(RuntimeError, "GcsNotFoundError"):
                ctl.gcloud("storage", "cp", "gs://bucket/metrics.jsonl", "/local/metrics.jsonl")
        denied = argparse.Namespace(returncode=1, stdout="", stderr="403 Permission denied")
        with patch.object(ctl.subprocess, "run", return_value=denied):
            with self.assertRaisesRegex(RuntimeError, "Permission denied"):
                ctl.gcloud("storage", "cp", "gs://bucket/metrics.jsonl", "/local/metrics.jsonl", optional=True)

    def test_prepare_and_submit_commands(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            ctl.prepare(argparse.Namespace(run_id="v12-test", steps=1600, description="test", force=False))
            plan = ctl.load_spec("v12-test")
            self.assertEqual(plan["steps"], 1600)
            self.assertTrue(plan["training"]["local_only"])
            with patch.object(ctl, "active_execution", return_value=None), \
                 patch.object(ctl, "remote_json", return_value=None), \
                 patch.object(ctl, "job_image", return_value=("test-image", None, None)), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc123\n"), \
                 patch.object(ctl, "gcloud", side_effect=["", "Creating execution..."]) as cloud:
                ctl.submit(argparse.Namespace(run_id="v12-test", resume=False, wait=False))
            upload = cloud.call_args_list[0].args
            execute = cloud.call_args_list[1].args
            self.assertEqual(upload[:2], ("storage", "cp"))
            self.assertIn("submission.json", upload[-1])
            self.assertIn("--update-env-vars=INKSEP_RUN_ID=v12-test,INKSEP_STEPS=1600", execute)
            self.assertIn("--async", execute)

    def test_submit_refuses_concurrent_writer(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            ctl.prepare(argparse.Namespace(run_id="same-id", steps=400, description="", force=False))
            with patch.object(ctl, "job_image", return_value=("test-image", None, None)), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc123\n"), \
                 patch.object(ctl, "active_execution", return_value="execution-123"):
                with self.assertRaisesRegex(ValueError, "concurrent writer"):
                    ctl.submit(argparse.Namespace(run_id="same-id", resume=True, wait=False))

    def test_sweep_requires_new_image_and_preserves_legacy_spec(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            args = argparse.Namespace(run_id="sweep", steps=800, description="", force=False, seed=333, lr=1e-4,
                                      init_weights="previous/checkpoints/best.pt")
            ctl.prepare(args)
            plan = ctl.load_spec("sweep")
            self.assertEqual(plan["training"]["seed"], 333)
            with patch.object(ctl, "job_image", return_value=("old-image", None, None)), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc123\n"):
                with self.assertRaisesRegex(ValueError, "schema 2"):
                    ctl.submit(argparse.Namespace(run_id="sweep", resume=False, wait=False))
            old = dict(plan)
            old["training"] = {"seed": 111, "lr": 6e-4, "min_lr": 2e-5, "cldice_start": 250,
                               "cldice_ramp": 250, "val_every": 50, "snapshot_every": 100,
                               "full_page_prob": 0.6, "rotation_prob": 0.5}
            (Path(td) / "legacy.json").write_text(json.dumps({**old, "run_id": "legacy"}))
            self.assertEqual(ctl.load_spec("legacy")["training"]["seed"], 111)

    def test_instant_cldice_and_zero_min_lr(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            ctl.prepare(argparse.Namespace(run_id="instant", steps=50, description="", force=False,
                                           cldice_start=0, cldice_ramp=0, min_lr=0.0))
            self.assertEqual(ctl.load_spec("instant")["training"]["cldice_ramp"], 0)
            with self.assertRaisesRegex(ValueError, "cldice_ramp"):
                ctl.validate_training({**ctl.SWEEP_DEFAULTS, "cldice_ramp": -1}, "instant")

    def test_submit_checks_gcs_checkpoint_before_upload_or_launch(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            ctl.prepare(argparse.Namespace(run_id="new-sweep", steps=100, description="", force=False,
                                           init_weights="previous/checkpoints/best.pt",
                                           stage1_ckpt="stage1/checkpoints/latest.pt"))
            with patch.object(ctl, "job_image", return_value=("image:v2", "abc123", "2")), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc123\n"), \
                 patch.object(ctl, "active_execution", return_value=None), \
                 patch.object(ctl, "remote_json", return_value=None), \
                 patch.object(ctl, "gcloud", return_value=None) as cloud:
                with self.assertRaisesRegex(ValueError, "init_weights checkpoint does not exist"):
                    ctl.submit(argparse.Namespace(run_id="new-sweep", resume=False, wait=False))
                self.assertEqual(len(cloud.call_args_list), 1)
                self.assertEqual(cloud.call_args.args[:2], ("storage", "ls"))
                self.assertIn("previous/checkpoints/best.pt", cloud.call_args.args[2])

    def test_checkpoint_refs_and_entrypoint_resume(self):
        for bad in ("../x/checkpoints/best.pt", "gs://bucket/run/checkpoints/best.pt", "run/other/best.pt"):
            with self.assertRaises(argparse.ArgumentTypeError):
                ctl.checkpoint_ref(bad)
        with tempfile.TemporaryDirectory() as td:
            mount = Path(td)
            ckpt = mount / "runs/previous/checkpoints/best.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.touch()
            env = {"INKSEP_SEED": "222", "INKSEP_INIT_WEIGHTS": "previous/checkpoints/best.pt"}
            argv = cfg.stage2_args("new", 100, mount, Path("/app/stage1.pt"), False, env)
            self.assertEqual(argv[argv.index("--seed") + 1], "222")
            self.assertEqual(argv[argv.index("--init-weights") + 1], str(ckpt))
            resumed = cfg.stage2_args("new", 100, mount, Path("/app/stage1.pt"), True, env)
            self.assertNotIn("--init-weights", resumed)
            self.assertIn("--resume", resumed)

    def test_schema2_sweep_env_and_provenance(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ctl, "SPECS", Path(td)):
            ctl.prepare(argparse.Namespace(run_id="new-sweep", steps=200, description="", force=False,
                                           seed=222, init_weights="previous/checkpoints/best.pt"))
            with patch.object(ctl, "job_image", return_value=("image:v2", "abc123", "2")), \
                 patch.object(ctl.subprocess, "check_output", return_value="abc123\n"), \
             patch.object(ctl, "active_execution", return_value=None), \
             patch.object(ctl, "remote_json", return_value=None), \
                 patch.object(ctl, "gcloud", side_effect=["gs://bucket/previous/checkpoints/best.pt", "", "submitted"]) as cloud:
                ctl.submit(argparse.Namespace(run_id="new-sweep", resume=False, wait=False))
            call = cloud.call_args_list[-1].args
            self.assertIn("INKSEP_SEED=222", " ".join(call))
            self.assertIn("INKSEP_INIT_WEIGHTS=previous/checkpoints/best.pt", " ".join(call))
            self.assertIn("INKSEP_MIN_LR=2e-05", " ".join(call))

    def test_execution_filter(self):
        data = [{
            "metadata": {"name": "run-active"},
            "spec": {"template": {"spec": {"containers": [{"env": [
                {"name": "INKSEP_RUN_ID", "value": "my-run"}]}]}}},
            "status": {"runningCount": 1},
        }]
        with patch.object(ctl, "gcloud", return_value=json.dumps(data)):
            self.assertEqual(ctl.active_execution("my-run"), "run-active")
            self.assertIsNone(ctl.active_execution("other-run"))

    def test_monitor_reports_failure_without_status(self):
        execution = {
            "metadata": {"name": "failed-execution"},
            "status": {"conditions": [{"type": "Completed", "status": "False"}], "logUri": "https://logs.example/"},
        }
        with patch.object(ctl, "latest_execution", return_value=execution), \
             patch.object(ctl, "remote_json", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "failed before status.json"):
                ctl.show_status("failed-run")

    def test_viewer_download_syncs_snapshots_without_step_checkpoints(self):
        with tempfile.TemporaryDirectory() as td, \
             patch.object(ctl, "gcloud", return_value="gs://example/object") as cloud:
            ctl.download(argparse.Namespace(
                run_id="v12-test", destination=td, viewer=True, essential=False,
            ))
            calls = [call.args for call in cloud.call_args_list]
            self.assertTrue(any(args[:3] == ("storage", "rsync", "--recursive") and
                                args[3].endswith("/snapshots") for args in calls))
            self.assertTrue(any(args[1:3] == ("cp", "gs://test-training-bucket/runs/v12-test/checkpoints/best.pt") for args in calls))
            self.assertFalse(any("step_" in " ".join(args) for args in calls))

    def test_cancel_requires_explicit_confirmation(self):
        with patch.object(ctl, "active_execution", return_value="execution-123"), \
             patch.object(ctl, "gcloud") as cloud:
            with self.assertRaisesRegex(ValueError, "re-run with --yes"):
                ctl.cancel(argparse.Namespace(run_id="v12-test", yes=False))
            cloud.assert_not_called()
            ctl.cancel(argparse.Namespace(run_id="v12-test", yes=True))
            self.assertIn("execution-123", cloud.call_args.args)


if __name__ == "__main__":
    unittest.main()
