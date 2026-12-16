"""Regression checks for the ORLI viewer's inference guard."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ink_sep.viewer import (
    _is_training_active,
    build_orli_synth_preview,
    delete_orli_feedback,
    get_arch_spec,
    get_orli_run_detail,
    get_orli_run_snapshot,
    list_orli_feedback,
    list_orli_runs,
    resolve_orli_feedback_file,
    resolve_orli_snapshot_file,
    save_orli_feedback,
)


class TrainingGuardTest(unittest.TestCase):
    def test_unrelated_stale_cloud_pid_one_does_not_block(self):
        with TemporaryDirectory() as root:
            runs = Path(root)
            selected = runs / "selected"
            selected.mkdir()
            (selected / "status.json").write_text('{"state": "completed"}')
            unrelated = runs / "old-cloud"
            unrelated.mkdir()
            (unrelated / "status.json").write_text(json.dumps({
                "state": "initializing", "pid": 1,
                "updated_at": "2026-12-11T11:45:29+00:00",
            }))
            self.assertIsNone(_is_training_active(selected, runs))
            self.assertIsNone(_is_training_active(unrelated, runs))

    def test_recent_selected_run_is_blocked(self):
        with TemporaryDirectory() as root:
            run = Path(root) / "current"
            run.mkdir()
            (run / "status.json").write_text(json.dumps({
                "state": "running", "pid": 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }))
            self.assertIn("currently training", _is_training_active(run, Path(root)))


class OrliArchSpecTest(unittest.TestCase):
    def test_orli_arch_spec_params_and_edges_are_consistent(self):
        spec = get_arch_spec(1920, 1440, "orli")
        self.assertEqual(spec["model_key"], "orli")
        self.assertEqual((spec["input_h"], spec["input_w"]), (1920, 1440))
        node_ids = {n["id"] for n in spec["nodes"]}
        mem_node = next(n for n in spec["nodes"] if n["id"] == "orli_neck_mem")
        self.assertIn("46,560", mem_node["out_shape"])
        self.assertEqual(sum(n["params"] for n in spec["nodes"]), spec["total_params"])
        for edge in spec["edges"]:
            self.assertIn(edge["from"], node_ids)
            self.assertIn(edge["to"], node_ids)


class OrliFinetuneMonitorApiTest(unittest.TestCase):
    def test_list_detail_snapshot_and_file_security(self):
        with TemporaryDirectory() as root:
            runs = Path(root)
            rdir = runs / "demo_run"
            sdir = rdir / "snapshots" / "step_000010"
            idir = rdir / "snapshots" / "inputs"
            sdir.mkdir(parents=True)
            idir.mkdir(parents=True)
            (rdir / "config.json").write_text(json.dumps({
                "run_name": "demo_run", "steps": 30, "image_size": [1920, 1440], "freeze_encoder": True
            }))
            (rdir / "status.json").write_text(json.dumps({
                "state": "completed", "step": 10, "total_steps": 30, "progress_pct": 33.3,
                "best_val_f1": 0.85, "best_hebrew_f1": 0.88,
                "latest_val": {"overall": {"f1": 0.85}, "hebrew": {"f1": 0.88}, "other": {"f1": 0.81}},
            }))
            (rdir / "metrics.jsonl").write_text(
                json.dumps({"type": "train", "step": 1, "loss": 1.2}) + "\n"
                + json.dumps({"type": "val", "step": 10, "val_loss": 0.9, "overall": {"f1": 0.85}}) + "\n"
            )
            (rdir / "snapshots" / "index.json").write_text(json.dumps({"steps": [10], "entries": [{"step": 10}]}))
            (sdir / "meta.json").write_text(json.dumps({
                "step": 10,
                "probes": [{"id": "heb_1", "files": {"input": "../inputs/heb_1.jpg", "overlay": "heb_1_ov.jpg"}}],
            }))
            (sdir / "heb_1_ov.jpg").write_bytes(b"fakejpg")
            (idir / "heb_1.jpg").write_bytes(b"fakein")

            listed = list_orli_runs(runs)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["run_id"], "demo_run")
            self.assertEqual(listed[0]["latest_hebrew_f1"], 0.88)

            detail = get_orli_run_detail("demo_run", runs_dir=runs)
            self.assertEqual(len(detail["train_metrics"]), 1)
            self.assertEqual(len(detail["val_metrics"]), 1)
            self.assertEqual(detail["snapshot_steps"], [10])

            snap = get_orli_run_snapshot("demo_run", 10, runs_dir=runs)
            self.assertEqual(snap["probes"][0]["files"]["input"], "inputs/heb_1.jpg")
            self.assertEqual(snap["probes"][0]["files"]["overlay"], "step_000010/heb_1_ov.jpg")

            resolved = resolve_orli_snapshot_file("demo_run", "step_000010/heb_1_ov.jpg", runs_dir=runs)
            self.assertEqual(resolved.read_bytes(), b"fakejpg")
            with self.assertRaises(FileNotFoundError):
                resolve_orli_snapshot_file("demo_run", "../../config.json", runs_dir=runs)

    def test_orli_synth_preview_returns_baselines(self):
        from document_synth.synth import HEBREW_ZIP
        if not HEBREW_ZIP.is_file():
            self.skipTest("Hebrew font archive is not installed")
        out = build_orli_synth_preview({"domain": ["hebrew_hand"], "composition": ["full_dense"], "seed": ["101"]})
        self.assertGreater(out["num_baselines"], 5)
        self.assertEqual(out["reading_direction"], "rtl")
        self.assertTrue(out["raw"].startswith("data:image/"))
        self.assertTrue(out["overlay"].startswith("data:image/"))

    def test_orli_feedback_save_list_file_and_delete_roundtrip(self):
        with TemporaryDirectory() as root:
            fb_dir = Path(root) / "feedback"
            preview = build_orli_synth_preview({"domain": ["hebrew_hand"], "composition": ["two_page_spread"], "seed": ["103"], "page_3d": ["off"], "curl": ["mild"]})
            rec = save_orli_feedback(
                {
                    "config": preview["config"],
                    "seed": preview["seed"],
                    "num_baselines": preview["num_baselines"],
                    "reading_direction": preview["reading_direction"],
                    "resolved": preview["resolved"],
                    "raw": preview["raw"],
                    "overlay": preview["overlay"],
                    "tags": ["Split line", "Missing words"],
                    "note": "Check bottom-right line on seed 103",
                },
                feedback_dir=fb_dir,
            )
            self.assertEqual(rec["config"]["seed"], 103)
            self.assertEqual(rec["tags"], ["Split line", "Missing words"])
            self.assertTrue((fb_dir / "feedback.jsonl").is_file())
            self.assertTrue(resolve_orli_feedback_file(rec["id"], "overlay.jpg", feedback_dir=fb_dir).is_file())
            self.assertTrue(resolve_orli_feedback_file(rec["id"], "raw.jpg", feedback_dir=fb_dir).is_file())
            items = list_orli_feedback(feedback_dir=fb_dir)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["note"], "Check bottom-right line on seed 103")
            self.assertTrue(delete_orli_feedback(rec["id"], feedback_dir=fb_dir))
            self.assertEqual(list_orli_feedback(feedback_dir=fb_dir), [])


if __name__ == "__main__":
    unittest.main()
