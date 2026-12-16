#!/usr/bin/env python3
"""Prepare, submit, monitor and download Cloud Run training runs.

Uses only the Python standard library and the gcloud CLI. Run from any cwd.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

PROJECT = os.environ.get("INKSEP_GCP_PROJECT", "")
ACCOUNT = os.environ.get("INKSEP_GCP_ACCOUNT", "")
REGION = os.environ.get("INKSEP_GCP_REGION", "europe-west1")
JOB = os.environ.get("INKSEP_GCP_JOB", "inksep-stage2-canary")
BUCKET = os.environ.get("INKSEP_GCP_BUCKET", "")
PRESET = "stage2-local-scratch-v12"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SPECS = HERE / "runspecs"
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
CKPT_PATTERN = re.compile(r"([A-Za-z0-9][A-Za-z0-9_-]{0,79})/checkpoints/(best|latest|step_[0-9]{6})\.pt\Z")
SWEEP_DEFAULTS = {
    "seed": 111, "lr": 6e-4, "min_lr": 2e-5, "warmup_steps": 80,
    "cldice_start": 250, "cldice_ramp": 250, "val_every": 50,
    "snapshot_every": 100, "full_page_prob": 0.6, "rotation_prob": 0.5,
}
SWEEP_ENV = {key: f"INKSEP_{key.upper()}" for key in SWEEP_DEFAULTS}
STAGE1_DEFAULTS = {
    "seed": 111, "lr": 0.00035, "min_lr": 0.000015, "warmup_steps": 30,
    "val_every": 50, "snapshot_every": 100, "page_loss_weight": 0.5,
    "batch_size": 2, "grad_accum": 4,
}
STAGE1_PRESET = "stage1-convnext-v3"
STAGE1_METRICS = ("ink_pixel_recall", "region_f1", "decoy_media_fpr", "page_iou",
                  "real_0p1_right_floral_fpr")


def run_id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("run ID: 1–80 letters/digits/underscores/hyphens; start with a letter or digit")
    return value


def checkpoint_ref(value: str) -> str:
    if not CKPT_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("Expected RUN_ID/checkpoints/{best|latest|step_NNNNNN}.pt in the training GCS bucket")
    return value


def gcloud(*args: str, optional: bool = False) -> str | None:
    if not PROJECT or not ACCOUNT or not BUCKET:
        raise RuntimeError("Set INKSEP_GCP_PROJECT, INKSEP_GCP_ACCOUNT and INKSEP_GCP_BUCKET (see .env.example)")
    proc = subprocess.run(
        ["gcloud", *args, f"--account={ACCOUNT}"], text=True, capture_output=True,
    )
    if proc.returncode:
        if optional and (
            "matched no objects or files" in proc.stderr
            or "matched no objects" in proc.stderr
            or (
                args[:2] in (("storage", "cat"), ("storage", "ls"), ("storage", "cp"))
                and "not found: 404" in proc.stderr
            )
            or (args[:2] == ("storage", "cp") and "GcsNotFoundError" in proc.stderr)
        ):
            return None
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"gcloud exited {proc.returncode}")
    return proc.stdout


def root_uri(name: str) -> str:
    if not BUCKET:
        raise RuntimeError("Set INKSEP_GCP_BUCKET (see .env.example)")
    return f"gs://{BUCKET}/runs/{name}"


def local_run_dir(name: str, destination: str | None = None) -> Path:
    return Path(destination).expanduser().resolve() if destination else REPO / "ink_sep" / "runs" / name


def load_spec(name: str) -> dict:
    path = SPECS / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"No prepared run {name!r}; first run: trainctl.py prepare {name}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    stage = spec.get("stage", "stage2")
    preset = {"stage1": STAGE1_PRESET, "stage2": PRESET}.get(stage)
    if spec.get("run_id") != name or not preset or spec.get("preset") != preset or not isinstance(spec.get("steps"), int):
        raise ValueError(f"Invalid run plan: {path}")
    validate_training(spec["training"], name, stage)
    return spec


def validate_training(training: dict, name: str, stage: str = "stage2") -> None:
    defaults = STAGE1_DEFAULTS if stage == "stage1" else SWEEP_DEFAULTS
    training = {**defaults, **training}
    for key, default in defaults.items():
        value = training.get(key, default)
        if isinstance(default, int) and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{key} must be a non-negative integer")
        if isinstance(default, float) and (not isinstance(value, (float, int)) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{key} must be a non-negative number")
    if training["lr"] <= 0 or training["min_lr"] > training["lr"]:
        raise ValueError("Require 0 <= min-lr <= lr")
    for key in ("val_every", "snapshot_every"):
        if training[key] < 1:
            raise ValueError(f"{key} must be positive")
    for key in (() if stage == "stage1" else ("full_page_prob", "rotation_prob")):
        if training[key] > 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if stage == "stage1" and any(training[key] < 1 for key in ("batch_size", "grad_accum")):
        raise ValueError("batch_size and grad_accum must be positive")
    for key in ("init_weights", "stage1_ckpt"):
        ref = training.get(key)
        if ref:
            checkpoint_ref(ref)
            if ref.split("/", 1)[0] == name:
                raise ValueError(f"{key} must come from another run")


def job_image() -> tuple[str, str | None, str | None]:
    raw = gcloud("run", "jobs", "describe", JOB, f"--project={PROJECT}", f"--region={REGION}", "--format=json")
    container = json.loads(raw)["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item.get("value") for item in container.get("env", [])}
    return container["image"], env.get("INKSEP_GIT_SHA"), env.get("INKSEP_ENTRYPOINT_SCHEMA")


def stage1_supported() -> bool:
    raw = gcloud("run", "jobs", "describe", JOB, f"--project={PROJECT}", f"--region={REGION}", "--format=json")
    container = json.loads(raw)["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]
    return any(e.get("name") == "INKSEP_STAGE1_SUPPORTED" and e.get("value") == "1"
               for e in container.get("env", []))


def remote_json(uri: str) -> dict | None:
    raw = gcloud("storage", "cat", uri, optional=True)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Incomplete remote JSON at {uri}; retry shortly") from exc


def executions() -> list[dict]:
    raw = gcloud(
        "run", "jobs", "executions", "list", f"--job={JOB}",
        f"--project={PROJECT}", f"--region={REGION}", "--limit=100", "--format=json",
    )
    return json.loads(raw)


def execution_run_id(execution: dict) -> str | None:
    containers = execution.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
    env = containers[0].get("env", []) if containers else []
    return next((item.get("value") for item in env if item.get("name") == "INKSEP_RUN_ID"), None)


def latest_execution(name: str) -> dict | None:
    for execution in executions():
        if execution_run_id(execution) != name:
            continue
        return execution
    return None


def active_execution(name: str) -> str | None:
    execution = latest_execution(name)
    if execution:
        status = execution.get("status", {})
        if not status.get("completionTime") and not status.get("failedCount") and not status.get("succeededCount"):
            return execution["metadata"]["name"]
    return None


def prepare(args: argparse.Namespace) -> None:
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    path = SPECS / f"{args.run_id}.json"
    if path.exists() and not args.force:
        raise ValueError(f"{path} already exists; use another ID or --force to replace the local plan")
    SPECS.mkdir(exist_ok=True)
    stage = getattr(args, "stage", "stage2")
    defaults = STAGE1_DEFAULTS if stage == "stage1" else SWEEP_DEFAULTS
    def option(key, default):
        value = getattr(args, key, None)
        return default if value is None else value
    if stage == "stage1":
        if getattr(args, "init_weights", None) or getattr(args, "stage1_ckpt", None):
            raise ValueError("Stage 1 does not support Stage 2 checkpoint options")
        if any(getattr(args, key, None) is not None for key in set(SWEEP_DEFAULTS) - set(STAGE1_DEFAULTS)):
            raise ValueError("Stage 2 sweep options cannot be used with Stage 1")
        training = {"initialization": "ImageNet ConvNeXt-Tiny", "num_workers": 4,
                    "fpn_dim": 128, "backbone_lr_mult": 0.15, "freeze_backbone_steps": 30,
                    "eval_max_side": 640, **{key: option(key, default) for key, default in defaults.items()}}
        spec = {"run_id": args.run_id, "stage": stage, "preset": STAGE1_PRESET, "steps": args.steps,
                "description": args.description or "", "created_at": datetime.now(timezone.utc).isoformat(),
                "training": training}
    else:
        if any(getattr(args, key, None) is not None for key in set(STAGE1_DEFAULTS) - set(SWEEP_DEFAULTS)):
            raise ValueError("Stage 1 sweep options cannot be used with Stage 2")
        spec = {
        "run_id": args.run_id, "preset": PRESET, "steps": args.steps,
        "description": args.description or "", "created_at": datetime.now(timezone.utc).isoformat(),
        "training": {
            "initialization": (
                f"weights:{args.init_weights}" if getattr(args, "init_weights", None) else "from scratch"
            ), "tile_size": 384, "batch_size": 2,
            "grad_accum": 4, "num_workers": 4,
            "local_only": True, "padding": "reflect", "texture_split": "off", "exotic_split": "train",
            "page_3d": "auto",
            "stage1_probe": True,
            **{key: option(key, default) for key, default in SWEEP_DEFAULTS.items()},
            "init_weights": getattr(args, "init_weights", None),
            "stage1_ckpt": getattr(args, "stage1_ckpt", None),
        },
        }
    validate_training(spec["training"], args.run_id, stage)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {path}\n{json.dumps(spec, ensure_ascii=False, indent=2)}")
    print(f"Submit with: {HERE / 'train'} submit {args.run_id}")


def submit(args: argparse.Namespace) -> None:
    spec = load_spec(args.run_id)
    base = root_uri(args.run_id)
    image, image_sha, schema = job_image()
    local_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "ink_sep", "document_synth", "inksep/gcp-train"], cwd=REPO, text=True,
    ).strip()
    if image_sha != local_sha:
        print(f"WARNING: deployed image SHA {image_sha or 'unknown'} differs from local {local_sha}; deployed image: {image}", file=sys.stderr)
    if dirty:
        print("WARNING: local training code has uncommitted changes; they are not in the deployed image", file=sys.stderr)
    stage = spec.get("stage", "stage2")
    defaults = STAGE1_DEFAULTS if stage == "stage1" else SWEEP_DEFAULTS
    training = {**defaults, **spec["training"]}
    if stage == "stage1" and (schema != "2" or not stage1_supported()):
        raise ValueError("Stage 1 requires a deployed Stage 1-capable schema 2 image")
    custom = any(training[key] != default for key, default in defaults.items()) or any(
        training.get(key) for key in ("init_weights", "stage1_ckpt")
    )
    if custom and schema != "2":
        raise ValueError("Custom sweep needs a deployed entrypoint schema 2 image; do not deploy while v12 is active")
    running = active_execution(args.run_id)
    if running:
        raise ValueError(f"Execution {running} is already active for {args.run_id}; refusing a concurrent writer")
    saved = remote_json(f"{base}/submission.json")
    if saved and any(saved.get(key) != value for key, value in spec.items()):
        raise ValueError("Remote run plan differs; use a fresh run ID rather than changing steps/config mid-run")
    if saved and saved.get("image_uri") and saved["image_uri"] != image:
        raise ValueError(f"Run was submitted with {saved['image_uri']}; current job image {image} differs. Restore the original image before resuming")
    status = remote_json(f"{base}/status.json")
    if status:
        if status.get("state") == "completed":
            raise ValueError(f"{args.run_id} is already completed; choose a new ID")
        if not args.resume:
            raise ValueError(f"{args.run_id} already has status {status.get('state')!r}; use --resume after verifying no execution is active")
        print("Resubmitting same ID: trainer resumes from last durable checkpoint if present.")
        print("Cloud Run Jobs have no SSH access; use monitor and Cloud Logging.")
    for key in ("init_weights", "stage1_ckpt"):
        ref = training.get(key)
        if ref:
            uri = f"gs://{BUCKET}/runs/{ref}"
            if gcloud("storage", "ls", uri, optional=True) is None:
                raise ValueError(f"{key} checkpoint does not exist: {uri}")
    if not saved:
        record = {**spec, "image_uri": image, "image_git_sha": image_sha, "local_git_sha": local_sha}
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "submission.json"
            source.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            gcloud("storage", "cp", str(source), f"{base}/submission.json")
    env = {"INKSEP_RUN_ID": args.run_id, "INKSEP_STEPS": str(spec["steps"])}
    if schema == "2":
        env["INKSEP_STAGE"] = stage
        env.update({f"INKSEP_{key.upper()}": str(training[key]) for key in defaults})
        for key in ("init_weights", "stage1_ckpt"):
            if training.get(key):
                env[f"INKSEP_{key.upper()}"] = training[key]
    output = gcloud(
        "run", "jobs", "execute", JOB, f"--project={PROJECT}", f"--region={REGION}",
        "--update-env-vars=" + ",".join(f"{key}={value}" for key, value in env.items()),
        "--wait" if args.wait else "--async",
    )
    print(output.strip() or f"Submitted {args.run_id}")
    print(f"Monitor: {HERE / 'train'} monitor {args.run_id} --watch")


def show_status(name: str) -> bool:
    base = root_uri(name)
    status = remote_json(f"{base}/status.json")
    execution = latest_execution(name)
    execution_status = execution.get("status", {}) if execution else {}
    failed = any(
        c.get("type") == "Completed" and c.get("status") == "False"
        for c in execution_status.get("conditions", [])
    )
    if not status:
        print(f"{name}: awaiting startup/status.json; Cloud Run may still be provisioning.")
        if failed:
            raise RuntimeError(f"Execution {execution['metadata']['name']} failed before status.json; inspect Cloud Logging: {execution_status.get('logUri')}")
        return False
    print(
        f"{name}: {status.get('state')} | step {status.get('step')}/{status.get('total_steps')} "
        f"({status.get('progress_pct')}%) | updated {status.get('updated_at')}"
    )
    if status.get("eta_sec") is not None:
        print(f"elapsed: {status.get('elapsed_sec', '?')}s | ETA: {status['eta_sec']}s")
    val = status.get("latest_val") or {}
    if val:
        if status.get("stage") == "stage1_ink_region":
            print(" | ".join(f"{key}: {val.get(key, '?')}" for key in STAGE1_METRICS))
        else:
            print(
            f"local ink F1: {val.get('val_local_ink_f1', '?')} | "
            f"local distractor FPR: {val.get('val_local_dist_fpr', '?')} | "
            f"0_p1 bottom α: {val.get('s1_0p1_bot_alpha', '?')}% | "
            f"wild31 ink: {val.get('s1_w31_ink', '?')}% | "
            f"wild31 skel: {val.get('s1_w31_skel', '?')}%"
        )
    if status.get("error"):
        print(f"error: {status['error']}", file=sys.stderr)
    metrics = gcloud("storage", "cat", f"{base}/metrics.jsonl", optional=True)
    if metrics:
        rows = []
        for line in metrics.splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        last_train = next((r for r in reversed(rows) if r.get("kind") == "train"), None)
        last_val = next((r for r in reversed(rows) if r.get("kind") == "val"), None)
        if last_train:
            print(f"train step {last_train['step']}: loss {last_train.get('loss_total')} | rolling {last_train.get('step_ms', 0) / 1000:.2f}s/step")
        if last_val and status.get("stage") == "stage1_ink_region":
            print(f"val step {last_val['step']}: " + " | ".join(
                f"{key}: {last_val.get(key, '?')}" for key in STAGE1_METRICS))
        elif last_val:
            print(f"val step {last_val['step']}: local F1 {last_val.get('val_local_ink_f1')} | wild rotation IoU {last_val.get('wild_rot_iou')}")
    if failed:
        raise RuntimeError(f"Execution {execution['metadata']['name']} failed; inspect Cloud Logging: {execution_status.get('logUri')}")
    return status.get("state") in ("completed", "failed", "stopped")


def monitor(args: argparse.Namespace) -> None:
    while True:
        done = show_status(args.run_id)
        if args.sync:
            try:
                sync_viewer(args.run_id, local_run_dir(args.run_id))
            except RuntimeError as exc:
                if not any(marker in str(exc) for marker in ("not found: 404", "GcsNotFoundError")):
                    raise
                print(f"GCS object changed during sync; will retry: {exc}", file=sys.stderr)
        if not args.watch or done:
            break
        time.sleep(args.interval)


def copy_metadata(name: str, target: Path) -> None:
    base = root_uri(name)
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("submission.json", "config.json", "status.json", "metrics.jsonl"):
        if gcloud("storage", "ls", f"{base}/{filename}", optional=True) is None:
            continue
        gcloud("storage", "cp", f"{base}/{filename}", str(target / filename), optional=True)


def sync_viewer(name: str, target: Path, checkpoints: bool = False) -> None:
    base = root_uri(name)
    copy_metadata(name, target)
    # Sync only snapshots (not step checkpoints); rsync is incremental and non-destructive.
    if gcloud("storage", "ls", f"{base}/snapshots/", optional=True) is not None:
        (target / "snapshots").mkdir(parents=True, exist_ok=True)
        gcloud("storage", "rsync", "--recursive", f"{base}/snapshots", str(target / "snapshots"))
    if checkpoints:
        ckpt = target / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        for filename in ("best.pt", "latest.pt"):
            gcloud("storage", "cp", f"{base}/checkpoints/{filename}", str(ckpt / filename))


def download(args: argparse.Namespace) -> None:
    target = local_run_dir(args.run_id, args.destination)
    target.mkdir(parents=True, exist_ok=True)
    base = root_uri(args.run_id)
    if args.viewer:
        sync_viewer(args.run_id, target, checkpoints=True)
    elif args.essential:
        # Runs made before this CLI have no submission.json.
        if remote_json(f"{base}/submission.json") is not None:
            gcloud("storage", "cp", f"{base}/submission.json", str(target / "submission.json"))
        for name in ("config.json", "status.json", "metrics.jsonl"):
            gcloud("storage", "cp", f"{base}/{name}", str(target / name))
        ckpt = target / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        for name in ("best.pt", "latest.pt"):
            gcloud("storage", "cp", f"{base}/checkpoints/{name}", str(ckpt / name))
    else:
        gcloud("storage", "rsync", "--recursive", base, str(target))
    print(f"Downloaded to {target}")


def list_runs(args: argparse.Namespace) -> None:
    found: set[str] = set()
    for execution in executions():
        name = execution_run_id(execution)
        if not name or name in found:
            continue
        found.add(name)
        status = execution.get("status", {})
        completed = next((c for c in status.get("conditions", []) if c.get("type") == "Completed"), {})
        state = {"True": "completed", "False": "failed"}.get(completed.get("status"), "active")
        print(f"{name:55} {state:10} {execution['metadata']['name']}")


def logs(args: argparse.Namespace) -> None:
    execution = latest_execution(args.run_id)
    if not execution:
        raise ValueError(f"No execution found for {args.run_id}")
    name = execution["metadata"]["name"]
    query = (
        'resource.type="cloud_run_job" '
        f'AND labels."run.googleapis.com/execution_name"="{name}" '
        "AND textPayload:*"
    )
    seen: set[str] = set()
    while True:
        raw = gcloud("logging", "read", query, f"--project={PROJECT}", f"--limit={args.limit}", "--format=json")
        for entry in reversed(json.loads(raw)):
            key = entry.get("insertId") or f"{entry.get('timestamp')}:{entry.get('textPayload')}"
            if key not in seen and entry.get("textPayload"):
                print(f"{entry.get('timestamp', '')} {entry['textPayload']}", flush=True)
                seen.add(key)
        if not args.follow:
            break
        state = latest_execution(args.run_id)
        if state and state.get("status", {}).get("completionTime"):
            break
        time.sleep(args.interval)


def cancel(args: argparse.Namespace) -> None:
    running = active_execution(args.run_id)
    if not running:
        raise ValueError(f"No active execution for {args.run_id}")
    if not args.yes:
        raise ValueError(f"Would cancel {running}; re-run with --yes to confirm")
    print(gcloud(
        "run", "jobs", "executions", "cancel", running,
        f"--project={PROJECT}", f"--region={REGION}", "--quiet",
    ).strip() or f"Cancelled {running}")


def summary(args: argparse.Namespace) -> None:
    name = args.run_id
    status = remote_json(f"{root_uri(name)}/status.json")
    if not status:
        raise ValueError(f"No status.json for {name}")
    execution = latest_execution(name)
    execution_status = execution.get("status", {}) if execution else {}
    started = execution_status.get("startTime")
    ended = execution_status.get("completionTime")
    duration = None
    if started and ended:
        duration = (
            datetime.fromisoformat(ended.replace("Z", "+00:00"))
            - datetime.fromisoformat(started.replace("Z", "+00:00"))
        ).total_seconds()
    print(f"{name}: {status.get('state')} at {status.get('step')}/{status.get('total_steps')} steps")
    if execution:
        print(f"execution: {execution['metadata']['name']}")
    if duration is not None:
        print(f"wall time: {duration / 60:.1f} min (execution start to completion)")
        if args.hourly_usd is not None:
            print(f"estimated cost: ${duration / 3600 * args.hourly_usd:.2f} at ${args.hourly_usd:.2f}/h (user-supplied rate)")
    val = status.get("latest_val") or {}
    if not val:
        raw = gcloud("storage", "cat", f"{root_uri(name)}/metrics.jsonl", optional=True) or ""
        for line in reversed(raw.splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("kind") == "val":
                val = row
                break
    keys = STAGE1_METRICS if status.get("stage") == "stage1_ink_region" else (
        "val_local_ink_f1", "val_local_dist_fpr", "wild_rot_iou",
        "s1_0p1_bot_alpha", "s1_w31_ink", "s1_w31_skel",
    )
    for key in keys:
        print(f"{key}: {val.get(key, 'n/a')}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="InkSep Stage 1 and Stage 2 Cloud Run training (no SSH; GCS-backed).")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Create an immutable local plan; default is v12 from scratch")
    prep.add_argument("run_id", type=run_id)
    prep.add_argument("--stage", choices=("stage1", "stage2"), default="stage2")
    prep.add_argument("--steps", type=int, default=1600)
    prep.add_argument("--description", default="")
    prep.add_argument("--force", action="store_true", help="Replace local plan only; never changes a submitted remote run")
    for key, default in {**SWEEP_DEFAULTS, **STAGE1_DEFAULTS}.items():
        prep.add_argument("--" + key.replace("_", "-"), type=type(default), default=None)
    prep.add_argument("--init-weights", type=checkpoint_ref, help="Warm-start model from RUN_ID/checkpoints/best.pt in the training bucket")
    prep.add_argument("--stage1-ckpt", type=checkpoint_ref, help="Stage 1 probe checkpoint RUN_ID/checkpoints/best.pt in the training bucket")
    prep.set_defaults(func=prepare)
    send = sub.add_parser("submit", help="Upload the plan and launch a finite L4 Cloud Run Job")
    send.add_argument("run_id", type=run_id)
    send.add_argument("--wait", action="store_true", help="Wait for completion (default: return after submission)")
    send.add_argument("--resume", action="store_true", help="Retry an interrupted run with the same plan and ID")
    send.set_defaults(func=submit)
    mon = sub.add_parser("monitor", help="Read durable GCS status and latest metrics")
    mon.add_argument("run_id", type=run_id)
    mon.add_argument("--watch", action="store_true", help="Refresh until the run ends; Ctrl-C to stop watching")
    mon.add_argument("--sync", action="store_true", help="Incrementally sync config, status, metrics and snapshots to the local viewer (no checkpoints)")
    mon.add_argument("--interval", type=int, default=30)
    mon.set_defaults(func=monitor)
    dl = sub.add_parser("download", help="Sync the completed run into ink_sep/runs/<run-id>")
    dl.add_argument("run_id", type=run_id)
    dl.add_argument("--destination", help="Override destination directory")
    dl.add_argument("--essential", action="store_true", help="Only metadata, metrics and best/latest checkpoints; skip snapshots and step checkpoints")
    dl.add_argument("--viewer", action="store_true", help="Metadata, snapshots and best/latest checkpoints; skip immutable step checkpoints")
    dl.set_defaults(func=download)
    listing = sub.add_parser("list", help="Show recent run IDs and execution states")
    listing.set_defaults(func=list_runs)
    log_cmd = sub.add_parser("logs", help="Show recent Cloud Logging entries for a run")
    log_cmd.add_argument("run_id", type=run_id)
    log_cmd.add_argument("--limit", type=int, default=100)
    log_cmd.add_argument("--follow", action="store_true", help="Keep fetching new logs until execution ends; Ctrl-C to stop")
    log_cmd.add_argument("--interval", type=int, default=15)
    log_cmd.set_defaults(func=logs)
    cancel_cmd = sub.add_parser("cancel", help="Cancel an active execution; requires --yes")
    cancel_cmd.add_argument("run_id", type=run_id)
    cancel_cmd.add_argument("--yes", action="store_true", help="Confirm cancellation")
    cancel_cmd.set_defaults(func=cancel)
    report = sub.add_parser("summary", help="Read final validation metrics and wall time (no data changes)")
    report.add_argument("run_id", type=run_id)
    report.add_argument("--hourly-usd", type=float, help="Optional user-supplied all-in hourly rate for rough cost estimate")
    report.set_defaults(func=summary)
    return p


if __name__ == "__main__":
    try:
        parsed = parser().parse_args()
        if getattr(parsed, "interval", 1) < 1:
            raise ValueError("--interval must be positive")
        if getattr(parsed, "limit", 1) < 1:
            raise ValueError("--limit must be positive")
        if getattr(parsed, "essential", False) and getattr(parsed, "viewer", False):
            raise ValueError("--essential and --viewer are mutually exclusive")
        if getattr(parsed, "hourly_usd", None) is not None and parsed.hourly_usd <= 0:
            raise ValueError("--hourly-usd must be positive")
        parsed.func(parsed)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
