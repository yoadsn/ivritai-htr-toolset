#!/usr/bin/env python3
"""Prepare, submit, monitor and download ORLI Cloud Run L4 training runs.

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
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SPECS = HERE / "runspecs"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(REPO / ".env")

PROJECT = os.environ.get("ORLI_GCP_PROJECT") or os.environ.get("INKSEP_GCP_PROJECT", "")
ACCOUNT = os.environ.get("ORLI_GCP_ACCOUNT") or os.environ.get("INKSEP_GCP_ACCOUNT", "")
REGION = os.environ.get("ORLI_GCP_REGION") or os.environ.get("INKSEP_GCP_REGION", "europe-west1")
JOB = os.environ.get("ORLI_GCP_JOB", "orli-train-l4")
BUCKET = os.environ.get("ORLI_GCP_BUCKET") or (f"{PROJECT}-orli-train" if PROJECT else "")
PRESET = "orli-v5-rlum-ms"

ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
WEIGHTS_PATTERN = re.compile(
    r"(?:pretrained/[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.safetensors"
    r"|[A-Za-z0-9][A-Za-z0-9_-]{0,79}/checkpoints/"
    r"(?:best|best_mask|best_layout|best_hebrew|best_bleed|best_marginalia|latest|step_[0-9]{6})\.safetensors)\Z"
)

TRAINING_DEFAULTS: dict[str, object] = {
    "image_size": "1920x1440",
    "precision": "bf16",
    "batch_size": 1,
    "grad_accum": 4,
    "num_workers": 4,
    "lr": 3e-5,
    "min_lr_ratio": 0.15,
    "warmup_steps": 30,
    "reg_lr_mult": 2.5,
    "encoder_lr_mult": 0.25,
    "stem_extra_lr_mult": 3.0,
    "mask_lr_mult": 10.0,
    "encoder_input_mode": "rlum9ch",
    "mask_stem_mode": "rlum_ms",
    "encoder_freeze": "deep",
    "enable_ink_mask": True,
    "detach_mask_neck": True,
    "train_mask_only": False,
    "grad_checkpoint": True,
    "mask_loss_weight": 0.5,
    "mask_loss_warmup_steps": 50,
    "hebrew_ratio": 0.70,
    "layout_ratio": 0.20,
    "pure_neg_ratio": 0.02,
    "marginalia_ratio": 0.12,
    "heavy_bleed_ratio": 0.18,
    "faint_ink_ratio": 0.18,
    "shadow_aug_ratio": 0.25,
    "eval_every": 100,
    "max_val_lines": 96,
    "seed": 42,
}
DEFAULT_INIT_WEIGHTS = "pretrained/orli_base.safetensors"
CHECKPOINT_FILES = (
    "latest.safetensors",
    "best.safetensors",
    "best_hebrew.safetensors",
    "best_layout.safetensors",
    "best_mask.safetensors",
    "best_marginalia.safetensors",
    "best_bleed.safetensors",
    "config.json",
)


def run_id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("run ID: 1-80 letters/digits/underscores/hyphens; start with a letter or digit")
    return value


def weights_ref(value: str) -> str:
    if not WEIGHTS_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "Expected pretrained/<name>.safetensors or "
            "RUN_ID/checkpoints/{best|best_mask|best_layout|best_hebrew|best_bleed|best_marginalia|latest|step_NNNNNN}.safetensors"
        )
    return value


def gcloud(*args: str, optional: bool = False) -> str | None:
    if not PROJECT or not ACCOUNT or not BUCKET:
        raise RuntimeError("Set ORLI_GCP_PROJECT, ORLI_GCP_ACCOUNT and ORLI_GCP_BUCKET (see .env.example)")
    proc = subprocess.run(
        ["gcloud", *args, f"--account={ACCOUNT}"],
        text=True,
        capture_output=True,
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
        raise RuntimeError("Set ORLI_GCP_BUCKET (see .env.example)")
    return f"gs://{BUCKET}/runs/{name}"


def weights_uri(ref: str) -> str:
    if ref.startswith("pretrained/"):
        return f"gs://{BUCKET}/{ref}"
    return f"gs://{BUCKET}/runs/{ref}"


def local_run_dir(name: str, destination: str | None = None) -> Path:
    return Path(destination).expanduser().resolve() if destination else REPO / "orli_ft" / "runs" / name


def validate_training(training: dict, name: str) -> None:
    cfg = {**TRAINING_DEFAULTS, **training}
    if cfg["encoder_input_mode"] not in ("rgb", "rlum9ch"):
        raise ValueError("encoder_input_mode must be 'rgb' or 'rlum9ch'")
    if cfg["mask_stem_mode"] not in ("legacy", "rlum_ms"):
        raise ValueError("mask_stem_mode must be 'legacy' or 'rlum_ms'")
    if cfg["encoder_freeze"] not in ("all", "deep", "none"):
        raise ValueError("encoder_freeze must be 'all', 'deep', or 'none'")
    if cfg["precision"] not in ("bf16", "fp32"):
        raise ValueError("precision must be 'bf16' or 'fp32'")
    if not re.fullmatch(r"[0-9]+x[0-9]+", str(cfg["image_size"])):
        raise ValueError("image_size must be HxW (e.g. 1920x1440)")
    for key in ("batch_size", "grad_accum", "eval_every", "max_val_lines"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "warmup_steps", "mask_loss_warmup_steps", "seed"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    if float(cfg["lr"]) <= 0 or not (0.0 <= float(cfg["min_lr_ratio"]) <= 1.0):
        raise ValueError("Require lr > 0 and 0 <= min_lr_ratio <= 1")
    for key in ("hebrew_ratio", "layout_ratio", "pure_neg_ratio", "marginalia_ratio", "heavy_bleed_ratio", "faint_ink_ratio", "shadow_aug_ratio"):
        v = float(cfg[key])
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"{key} must be between 0 and 1")
    init_ref = cfg.get("init_weights") or DEFAULT_INIT_WEIGHTS
    weights_ref(str(init_ref))
    if not str(init_ref).startswith("pretrained/") and str(init_ref).split("/", 1)[0] == name:
        raise ValueError("init_weights must come from pretrained/ or another run")


def load_spec(name: str) -> dict:
    path = SPECS / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"No prepared run {name!r}; first run: orli/gcp-train/train prepare {name}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("run_id") != name or spec.get("preset") != PRESET or not isinstance(spec.get("steps"), int):
        raise ValueError(f"Invalid run plan: {path}")
    validate_training(spec["training"], name)
    return spec


def job_image() -> tuple[str, str | None, str | None]:
    raw = gcloud("run", "jobs", "describe", JOB, f"--project={PROJECT}", f"--region={REGION}", "--format=json")
    container = json.loads(raw)["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item.get("value") for item in container.get("env", [])}
    return container["image"], env.get("ORLI_GIT_SHA"), env.get("ORLI_ENTRYPOINT_SCHEMA")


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
    return next((item.get("value") for item in env if item.get("name") == "ORLI_RUN_ID"), None)


def latest_execution(name: str) -> dict | None:
    for execution in executions():
        if execution_run_id(execution) == name:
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
    training = {}
    for key, default in TRAINING_DEFAULTS.items():
        val = getattr(args, key, None)
        training[key] = default if val is None else val
    training["init_weights"] = args.init_weights or DEFAULT_INIT_WEIGHTS
    spec = {
        "run_id": args.run_id,
        "preset": PRESET,
        "steps": int(args.steps),
        "description": args.description or "",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training": training,
    }
    validate_training(spec["training"], args.run_id)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {path}\n{json.dumps(spec, ensure_ascii=False, indent=2)}")
    print(f"Submit with: {HERE / 'train'} submit {args.run_id}")


def submit(args: argparse.Namespace) -> None:
    spec = load_spec(args.run_id)
    base = root_uri(args.run_id)
    image, image_sha, schema = job_image()
    local_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "orli_ft", "document_synth", "orli/gcp-train"],
        cwd=REPO,
        text=True,
    ).strip()
    if image_sha != local_sha:
        print(f"WARNING: deployed image SHA {image_sha or 'unknown'} differs from local {local_sha}; deployed image: {image}", file=sys.stderr)
    if dirty:
        print("WARNING: local ORLI training code has uncommitted changes; they are not in the deployed image", file=sys.stderr)
    if schema != "1":
        raise ValueError(f"Expected deployed ORLI_ENTRYPOINT_SCHEMA=1, found {schema!r}; run orli/gcp-train/deploy.sh first")

    running = active_execution(args.run_id)
    if running:
        raise ValueError(f"Execution {running} is already active for {args.run_id}; refusing a concurrent writer")
    saved = remote_json(f"{base}/submission.json")
    if saved and any(saved.get(key) != value for key, value in spec.items()):
        raise ValueError("Remote run plan differs; use a fresh run ID rather than changing steps/config mid-run")
    if saved and saved.get("image_uri") and saved["image_uri"] != image:
        raise ValueError(f"Run was submitted with {saved['image_uri']}; current job image {image} differs. Restore original image before resuming")

    status = remote_json(f"{base}/status.json")
    if status:
        if status.get("state") == "completed":
            raise ValueError(f"{args.run_id} is already completed; choose a new ID")
        if not args.resume:
            raise ValueError(f"{args.run_id} already has status {status.get('state')!r}; use --resume after verifying no execution is active")
        print("Resubmitting same ID: trainer resumes from latest.safetensors + trainer_state.pt if present.")

    training = {**TRAINING_DEFAULTS, **spec["training"]}
    init_ref = str(training.get("init_weights") or DEFAULT_INIT_WEIGHTS)
    w_uri = weights_uri(init_ref)
    if gcloud("storage", "ls", w_uri, optional=True) is None:
        raise ValueError(f"init_weights does not exist in GCS: {w_uri}")

    if not saved:
        record = {**spec, "image_uri": image, "image_git_sha": image_sha, "local_git_sha": local_sha}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "submission.json"
            source.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            gcloud("storage", "cp", str(source), f"{base}/submission.json")

    env: dict[str, str] = {
        "ORLI_RUN_ID": args.run_id,
        "ORLI_STEPS": str(spec["steps"]),
        "ORLI_INIT_WEIGHTS": init_ref,
    }
    for key in TRAINING_DEFAULTS:
        val = training[key]
        env[f"ORLI_{key.upper()}"] = ("1" if val else "0") if isinstance(val, bool) else str(val)

    output = gcloud(
        "run", "jobs", "execute", JOB, f"--project={PROJECT}", f"--region={REGION}",
        "--update-env-vars=" + ",".join(f"{k}={v}" for k, v in env.items()),
        "--wait" if args.wait else "--async",
    )
    print((output or "").strip() or f"Submitted {args.run_id}")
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
            raise RuntimeError(
                f"Execution {execution['metadata']['name']} failed before status.json; "
                f"inspect Cloud Logging: {execution_status.get('logUri')}"
            )
        return False

    print(
        f"{name}: {status.get('state')} | step {status.get('step')}/{status.get('total_steps')} "
        f"({status.get('progress_pct')}%) | updated {status.get('updated_at')}"
    )
    if status.get("step_ms") is not None:
        print(f"step_s: {status['step_ms'] / 1000:.2f}s | ETA: {round((status.get('eta_sec') or 0) / 60, 1)} min")
    lt = status.get("latest_train") or {}
    if lt:
        print(
            f"train step {lt.get('step')}: loss={lt.get('loss')} curve={lt.get('curve_loss')} "
            f"mask={lt.get('mask_loss')} rlum_w={lt.get('stem_extra_norm')} gnorm={lt.get('grad_norm')}"
        )
    lv = status.get("latest_val") or {}
    if lv:
        im = lv.get("ink_mask") or {}
        print(
            f"val step {lv.get('step')}: vloss={lv.get('val_loss')} overall={lv.get('overall', {}).get('f1')} "
            f"heb={lv.get('hebrew', {}).get('f1')} other={lv.get('other', {}).get('f1')} "
            f"layout={lv.get('layout', {}).get('f1')} bleed={lv.get('bleed', {}).get('f1')}"
            f"(fp={lv.get('bleed', {}).get('neg_fp_lines')}) "
            f"mask_iou={im.get('mask_iou')} mask_f1={im.get('mask_f1')}"
        )
    if failed:
        raise RuntimeError(
            f"Execution {execution['metadata']['name']} failed; "
            f"inspect Cloud Logging: {execution_status.get('logUri')}"
        )
    return status.get("state") in ("completed", "failed", "stopped")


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
    if gcloud("storage", "ls", f"{base}/snapshots/", optional=True) is not None:
        (target / "snapshots").mkdir(parents=True, exist_ok=True)
        gcloud("storage", "rsync", "--recursive", f"{base}/snapshots", str(target / "snapshots"))
    if checkpoints:
        ckpt = target / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        for filename in CHECKPOINT_FILES:
            if gcloud("storage", "ls", f"{base}/checkpoints/{filename}", optional=True) is not None:
                gcloud("storage", "cp", f"{base}/checkpoints/{filename}", str(ckpt / filename), optional=True)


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


def download(args: argparse.Namespace) -> None:
    target = local_run_dir(args.run_id, args.destination)
    target.mkdir(parents=True, exist_ok=True)
    base = root_uri(args.run_id)
    if args.viewer:
        sync_viewer(args.run_id, target, checkpoints=True)
    elif args.essential:
        copy_metadata(args.run_id, target)
        ckpt = target / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        for filename in CHECKPOINT_FILES:
            if gcloud("storage", "ls", f"{base}/checkpoints/{filename}", optional=True) is not None:
                gcloud("storage", "cp", f"{base}/checkpoints/{filename}", str(ckpt / filename), optional=True)
    else:
        gcloud("storage", "rsync", "--recursive", base, str(target))
    print(f"Downloaded to {target}")


def upload_weights(args: argparse.Namespace) -> None:
    src = Path(args.path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Local weights file not found: {src}")
    dest_name = args.name or src.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.safetensors", dest_name):
        raise ValueError("Destination filename must end with .safetensors and contain safe characters only")
    uri = f"gs://{BUCKET}/pretrained/{dest_name}"
    gcloud("storage", "cp", str(src), uri)
    print(f"Uploaded {src} -> {uri}")
    print(f"Use with: --init-weights pretrained/{dest_name}")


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
    print(
        (
            gcloud(
                "run", "jobs", "executions", "cancel", running,
                f"--project={PROJECT}", f"--region={REGION}", "--quiet",
            )
            or ""
        ).strip()
        or f"Cancelled {running}"
    )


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
        print(f"wall time: {duration / 60:.1f} min")
        if args.hourly_usd is not None:
            print(f"estimated cost: ${duration / 3600 * args.hourly_usd:.2f} at ${args.hourly_usd:.2f}/h")
    lv = status.get("latest_val") or {}
    im = lv.get("ink_mask") or {}
    print(
        f"val_loss={lv.get('val_loss', 'n/a')} | overall_f1={lv.get('overall', {}).get('f1', 'n/a')} | "
        f"hebrew_f1={lv.get('hebrew', {}).get('f1', 'n/a')} | other_f1={lv.get('other', {}).get('f1', 'n/a')} | "
        f"layout_f1={lv.get('layout', {}).get('f1', 'n/a')} | bleed_f1={lv.get('bleed', {}).get('f1', 'n/a')} | "
        f"mask_iou={im.get('mask_iou', 'n/a')} | mask_f1={im.get('mask_f1', 'n/a')}"
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ORLI v4/v4.1 Cloud Run L4 training (no SSH; GCS-backed).")
    sub = p.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Create an immutable local plan (defaults to ORLI v5)")
    prep.add_argument("run_id", type=run_id)
    prep.add_argument("--steps", type=int, default=1500)
    prep.add_argument("--description", default="")
    prep.add_argument("--force", action="store_true", help="Replace local plan only; never changes a submitted remote run")
    prep.add_argument("--init-weights", type=weights_ref, default=None, help="pretrained/<file>.safetensors or RUN_ID/checkpoints/<ckpt>.safetensors in GCS")
    for key, default in TRAINING_DEFAULTS.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            prep.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            prep.add_argument(flag, type=type(default), default=None)
    prep.set_defaults(func=prepare)

    send = sub.add_parser("submit", help="Upload the plan and launch a finite L4 Cloud Run Job")
    send.add_argument("run_id", type=run_id)
    send.add_argument("--wait", action="store_true")
    send.add_argument("--resume", action="store_true", help="Retry an interrupted run with the same plan and ID")
    send.set_defaults(func=submit)

    mon = sub.add_parser("monitor", help="Read durable GCS status and latest ORLI metrics")
    mon.add_argument("run_id", type=run_id)
    mon.add_argument("--watch", action="store_true")
    mon.add_argument("--sync", action="store_true", help="Incrementally sync config, status, metrics and snapshots into orli_ft/runs/<run-id>")
    mon.add_argument("--interval", type=int, default=30)
    mon.set_defaults(func=monitor)

    dl = sub.add_parser("download", help="Sync a run into orli_ft/runs/<run-id>")
    dl.add_argument("run_id", type=run_id)
    dl.add_argument("--destination", help="Override destination directory")
    dl.add_argument("--essential", action="store_true", help="Only metadata, metrics and best/latest checkpoints")
    dl.add_argument("--viewer", action="store_true", help="Metadata, snapshots and best/latest checkpoints (skip step_NNNNNN + trainer_state.pt)")
    dl.set_defaults(func=download)

    up = sub.add_parser("upload-weights", help="Upload local .safetensors to gs://<bucket>/pretrained/")
    up.add_argument("path", help="Local path to .safetensors file")
    up.add_argument("--name", default=None, help="Override remote filename under pretrained/")
    up.set_defaults(func=upload_weights)

    listing = sub.add_parser("list", help="Show recent ORLI run IDs and execution states")
    listing.set_defaults(func=list_runs)

    log_cmd = sub.add_parser("logs", help="Show recent Cloud Logging entries for a run")
    log_cmd.add_argument("run_id", type=run_id)
    log_cmd.add_argument("--limit", type=int, default=100)
    log_cmd.add_argument("--follow", action="store_true")
    log_cmd.add_argument("--interval", type=int, default=15)
    log_cmd.set_defaults(func=logs)

    cancel_cmd = sub.add_parser("cancel", help="Cancel an active execution; requires --yes")
    cancel_cmd.add_argument("run_id", type=run_id)
    cancel_cmd.add_argument("--yes", action="store_true")
    cancel_cmd.set_defaults(func=cancel)

    report = sub.add_parser("summary", help="Read final validation metrics and wall time")
    report.add_argument("run_id", type=run_id)
    report.add_argument("--hourly-usd", type=float)
    report.set_defaults(func=summary)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
