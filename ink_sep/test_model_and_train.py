"""Unit tests for InkSep-UNet model, topology losses, detached trainer, and viewer run APIs."""
from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from ink_sep.losses import METRIC_META, compute_batch_metrics, compute_inksep_losses
from ink_sep.model import InkSepUNet, describe_architecture, predict_padded, predict_tiled, warm_start_model_state
from ink_sep.synth import list_in_the_wild_samples, sample_real_page_crop_with_meta
from ink_sep.train import OnlineSynthDataset, build_arg_parser, train
from ink_sep.viewer import (
    get_arch_spec,
    get_run_detail,
    get_run_snapshot,
    list_runs,
    resolve_snapshot_file,
)


class ModelAndLossTests(unittest.TestCase):
    def test_training_rotation_keeps_all_targets_aligned(self):
        import numpy as np

        a = np.zeros((256, 256), dtype=np.float32)
        a[20:30, 40:50] = 1
        sample = {
            "raster": np.repeat((a * 255).astype(np.uint8)[..., None], 3, axis=2),
            "alpha_gt": a,
            "skel_gt": a,
            "distractor_gt": a,
        }
        dataset = OnlineSynthDataset(
            size=256, full_page_prob=0, rotation_prob=1,
            texture_split="off", exotic_split="off",
        )
        with patch("ink_sep.train.generate_patch", return_value=sample):
            result = next(iter(dataset))
        self.assertTrue(torch.equal(result["rgb"][0], result["alpha"][0]))
        self.assertTrue(torch.equal(result["skel"], result["alpha"]))
        self.assertTrue(torch.equal(result["distractor"], result["alpha"]))
        self.assertFalse(torch.equal(result["alpha"][0], torch.from_numpy(a)))

    def test_model_forward_and_padded_inference(self):
        model = InkSepUNet()
        x = torch.rand(2, 3, 128, 128)
        out = model(x, return_gates=True)
        self.assertEqual(tuple(out["alpha_logits"].shape), (2, 1, 128, 128))
        self.assertEqual(tuple(out["skel_logits"].shape), (2, 1, 128, 128))
        self.assertEqual(set(out["gates"].keys()), {"ag0", "ag1", "ag2", "ag3"})
        self.assertEqual(tuple(out["gates"]["ag0"].shape), (2, 1, 128, 128))
        self.assertEqual(tuple(out["gates"]["ag3"].shape), (2, 1, 16, 16))

        # Arbitrary non-multiple-of-16 shape works via predict_padded
        odd = torch.rand(1, 3, 133, 150)
        pred = predict_padded(model, odd, return_gates=True)
        self.assertEqual(tuple(pred["alpha"].shape), (1, 1, 133, 150))
        self.assertEqual(tuple(pred["skel"].shape), (1, 1, 133, 150))
        self.assertEqual(tuple(pred["gates"]["ag3"].shape), (1, 1, 133, 150))

        # Tall/narrow full-page tiled inference matches exact spatial shape without RoPE extrapolation
        tall = torch.rand(1, 3, 220, 110)
        tiled = predict_tiled(model, tall, tile_size=128, stride=64, batch_size=2, return_gates=True)
        self.assertEqual(tuple(tiled["alpha"].shape), (1, 1, 220, 110))
        self.assertEqual(tuple(tiled["skel"].shape), (1, 1, 220, 110))
        self.assertEqual(tuple(tiled["gates"]["ag0"].shape), (1, 1, 220, 110))
        self.assertGreaterEqual(float(tiled["alpha"].min()), 0.0)
        self.assertLessEqual(float(tiled["alpha"].max()), 1.0)

    def test_nine_channel_warm_start_exact_equivalence(self):
        # 6-ch legacy model warm-started into 9-ch v7 model produces identical outputs at step 0
        m6 = InkSepUNet(use_lum_refl=False).eval()
        m9 = InkSepUNet(use_lum_refl=True).eval()
        self.assertEqual(m6.in_channels, 6)
        self.assertEqual(m9.in_channels, 9)
        msg = warm_start_model_state(m9, m6.state_dict())
        self.assertIn("6-ch -> 9-ch", msg)

        x = torch.rand(1, 3, 128, 128)
        with torch.no_grad():
            o6 = m6(x)
            o9 = m9(x)
        self.assertLess(float((o6["alpha_logits"] - o9["alpha_logits"]).abs().max()), 1e-5)
        self.assertLess(float((o6["skel_logits"] - o9["skel_logits"]).abs().max()), 1e-5)

        # Auto-detection loads both 6-ch and 9-ch state dicts transparently
        m6_re = InkSepUNet.from_state_dict(m6.state_dict()).eval()
        m9_re = InkSepUNet.from_state_dict(m9.state_dict()).eval()
        self.assertFalse(m6_re.use_lum_refl)
        self.assertTrue(m9_re.use_lum_refl)

    def test_describe_architecture_accuracy(self):
        spec = describe_architecture(input_h=384, input_w=384)
        self.assertGreater(spec["total_params"], 7_000_000)
        self.assertLess(spec["total_params"], 12_000_000)
        node_ids = {n["id"] for n in spec["nodes"]}
        for req in ("input_rgb", "input_prep", "enc0", "bottleneck", "ag0", "ag3", "dec0", "head_alpha", "head_skel"):
            self.assertIn(req, node_ids)
        for e in spec["edges"]:
            self.assertIn(e["from"], node_ids)
            self.assertIn(e["to"], node_ids)

        spec_real = get_arch_spec(1024, 768)
        bottle = next(n for n in spec_real["nodes"] if n["id"] == "bottleneck")
        self.assertIn("64, 48", bottle["out_shape"])

    def test_losses_and_metrics_with_cldice(self):
        a_log = torch.randn(2, 1, 64, 64, requires_grad=True)
        s_log = torch.randn(2, 1, 64, 64, requires_grad=True)
        a_gt = torch.zeros(2, 1, 64, 64)
        a_gt[0, 0, 20:44, 30:33] = 1.0  # sample 0 has ink; sample 1 is pure negative
        s_gt = torch.zeros_like(a_gt)
        s_gt[0, 0, 20:44, 31] = 1.0
        d_gt = torch.zeros_like(a_gt)
        d_gt[:, 0, 10:12, :] = 1.0

        losses = compute_inksep_losses(a_log, s_log, a_gt, s_gt, d_gt, cldice_weight=0.5)
        for k in ("loss_total", "loss_ink", "loss_dice", "loss_skel", "loss_cldice", "loss_hard_neg"):
            self.assertIn(k, losses)
            self.assertIn(k, METRIC_META)
            self.assertTrue(torch.isfinite(losses[k]).item(), f"Non-finite {k}")
        losses["loss_total"].backward()
        self.assertIsNotNone(a_log.grad)
        self.assertIsNotNone(s_log.grad)

        metrics = compute_batch_metrics(torch.sigmoid(a_log), torch.sigmoid(s_log), a_gt, s_gt, d_gt)
        self.assertIsNotNone(metrics["pure_neg_fpr"])
        self.assertGreaterEqual(metrics["ink_f1"], 0.0)
        self.assertLessEqual(metrics["ink_f1"], 1.0)

    def test_tiny_train_and_viewer_monitoring_roundtrip(self):
        from document_synth.synth import DATA_DIR, HEBREW_ZIP, TEXTURE_DIR
        from ink_sep.math_render import MATH_FONT_DIR
        from ink_sep.synth import EXOTIC_FONT_DIR
        from ink_sep.test_synth import _require_asset_manifest

        for directory in (MATH_FONT_DIR, EXOTIC_FONT_DIR, TEXTURE_DIR):
            _require_asset_manifest(self, directory)
        if not HEBREW_ZIP.is_file() or not list(DATA_DIR.glob("1241-P*.wptt")):
            self.skipTest("Hebrew font archive or CASIA trajectories are not installed")
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td)
            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "--run-id", "unit_tiny",
                    "--runs-dir", str(runs_dir),
                    "--device", "cpu",
                    "--size", "256",
                    "--batch-size", "2",
                    "--steps", "2",
                    "--val-samples", "2",
                    "--max-wild-probes", "2",
                    "--max-wild-eval", "2",
                    "--wild-eval-max-side", "256",
                    "--val-every", "2",
                    "--log-every", "1",
                    "--snapshot-every", "2",
                    "--num-workers", "0",
                ]
            )
            rdir = train(args)
            self.assertTrue((rdir / "config.json").is_file())
            self.assertTrue((rdir / "status.json").is_file())
            self.assertTrue((rdir / "metrics.jsonl").is_file())
            self.assertTrue((rdir / "checkpoints" / "latest.pt").is_file())

            runs = list_runs(runs_dir)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], "unit_tiny")
            self.assertEqual(runs[0]["state"], "completed")

            detail = get_run_detail("unit_tiny", runs_dir=runs_dir)
            self.assertEqual(detail["status"]["step"], 2)
            self.assertGreaterEqual(len(detail["train_metrics"]), 2)
            self.assertGreaterEqual(len(detail["val_metrics"]), 2)
            self.assertIn(0, detail["snapshot_steps"])
            self.assertIn(2, detail["snapshot_steps"])

            snap = get_run_snapshot("unit_tiny", 2, runs_dir=runs_dir)
            self.assertTrue(len(snap["probes"]) >= 4)
            wild_samples = list_in_the_wild_samples()
            if wild_samples:
                self.assertIn("wild_rot_iou", detail["val_metrics"][-1])
                probe_ids = {p["id"] for p in snap["probes"]}
                self.assertTrue(any(pid.startswith("wild_") for pid in probe_ids))
                crop_res = sample_real_page_crop_with_meta(seed=3, size=256, source="random_wild")
                self.assertIsNotNone(crop_res)
                self.assertEqual(crop_res[0].size, (256, 256))
                self.assertNotEqual(crop_res[1]["source_id"], "0_p1")
            p0 = snap["probes"][0]
            fpath = resolve_snapshot_file("unit_tiny", p0["files"]["pred_alpha"], runs_dir=runs_dir)
            self.assertTrue(fpath.is_file())

            with self.assertRaises(ValueError):
                resolve_snapshot_file("unit_tiny", "../../config.json", runs_dir=runs_dir)

    def test_val_metrics_batch_size_invariant(self):
        from ink_sep.train import _build_val_batches, _run_validation

        torch.manual_seed(0)
        model = InkSepUNet()
        model.eval()
        # Use 6 samples including both positive and pure_negative mixes; compare bs=2 vs bs=6
        val_b2 = _build_val_batches(256, 14, 2)
        val_b6 = _build_val_batches(256, 14, 6)
        r2 = _run_validation(model, val_b2, None, [], torch.device("cpu"), cldice_weight=0.0, tile_size=256)
        r6 = _run_validation(model, val_b6, None, [], torch.device("cpu"), cldice_weight=0.0, tile_size=256)
        for k in ("ink_f1", "ink_iou", "skel_f1", "distractor_fpr", "pure_neg_fpr"):
            self.assertAlmostEqual(r2[k], r6[k], places=4, msg=f"{k} differed across batch sizes: {r2[k]} vs {r6[k]}")


if __name__ == "__main__":
    unittest.main()
