#!/usr/bin/env python3
"""Submit, monitor, pull snapshots/checkpoints, and inspect logs for Orient Heb L4 Cloud Run training.

Uses only the Python standard library and the gcloud CLI.
Every ``status <run-id>`` call checks the live Cloud Run execution condition AND pulls
``status.json``, ``metrics.jsonl``, ``config.json``, and visual ``snapshots/`` into
``orient_heb/runs/<run-id>/`` so the local Workbench Orient Heb Monitor updates live.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
LOCAL_RUNS = REPO / "orient_heb" / "runs"
LOCAL_DONATED_DIR = Path("/Users/yoad/personal/ai-play/ivrit.ai_others/donate-htr/data/ivritai-prod-htr-donated/uploads/2026-12")
MONITOR_PROBE_UIDS = (
    "01f5b921-c5b2-45ae-9751-95fc213e7348",
    "7938aced-19f1-4a58-8c6d-f13905094e52",
)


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
JOB = os.environ.get("ORIENT_HEB_GCP_JOB", "orient-heb-train-l4")
BUCKET = os.environ.get("ORLI_GCP_BUCKET") or (f"{PROJECT}-orli-train" if PROJECT else "")

ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")


def run_id_arg(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("run ID: 1-80 letters/digits/underscores/hyphens")
    return value


def gcloud(*args: str, optional: bool = False) -> str | None:
    if not PROJECT or not ACCOUNT or not BUCKET:
        raise RuntimeError("Set ORLI_GCP_PROJECT, ORLI_GCP_ACCOUNT and ORLI_GCP_BUCKET in .env")
    proc = subprocess.run(
        ["gcloud", *args, f"--account={ACCOUNT}"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        if optional:
            return None
        raise RuntimeError(f"gcloud {' '.join(args[:4])} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def gcs_run_prefix(run_id: str) -> str:
    return f"gs://{BUCKET}/orient_heb_runs/{run_id}"


def cmd_sync_probes(args: argparse.Namespace) -> None:
    src_dir = Path(args.donated_dir).expanduser()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Donated directory not found: {src_dir}")
    dst_prefix = f"gs://{BUCKET}/orient_heb_monitor"
    uploaded = []
    for uid in MONITOR_PROBE_UIDS:
        src = src_dir / f"{uid}.jpg"
        if not src.is_file():
            raise FileNotFoundError(f"Monitor probe not found: {src}")
        dst = f"{dst_prefix}/{uid}.jpg"
        if gcloud("storage", "ls", dst, optional=True) is None or args.force:
            gcloud("storage", "cp", str(src), dst)
            uploaded.append(uid)
    print(json.dumps({"bucket_prefix": dst_prefix, "probes": list(MONITOR_PROBE_UIDS), "uploaded": uploaded}, indent=2))


def cmd_submit(args: argparse.Namespace) -> None:
    if not args.skip_probes and LOCAL_DONATED_DIR.is_dir():
        cmd_sync_probes(argparse.Namespace(donated_dir=str(LOCAL_DONATED_DIR), force=False))

    env_pairs = [
        f"ORIENT_RUN_ID={args.run_id}",
        f"ORIENT_STEPS={args.steps}",
        f"ORIENT_GLANCE_SIZE={args.glance_size}",
        f"ORIENT_DETAIL_SIZE={args.detail_size}",
        f"ORIENT_CROP_SIZE={args.crop_size}",
        f"ORIENT_BATCH_SIZE={args.batch_size}",
        f"ORIENT_GRAD_ACCUM={args.grad_accum}",
        f"ORIENT_LR={args.lr}",
        f"ORIENT_BACKBONE_LR_MULT={args.backbone_lr_mult}",
        f"ORIENT_WARMUP_STEPS={args.warmup_steps}",
        f"ORIENT_VAL_PAGES={args.val_pages}",
        f"ORIENT_SNAP_PROBES={args.snap_probes}",
        f"ORIENT_VAL_EVERY={args.val_every}",
        f"ORIENT_LOG_EVERY={args.log_every}",
        f"ORIENT_HEBREW_HAND_RATIO={args.hebrew_hand_ratio}",
        f"ORIENT_PAIRED_4ROT={'0' if args.no_paired_4rot else '1'}",
        f"ORIENT_SEED={args.seed}",
    ]
    out = gcloud(
        "beta", "run", "jobs", "execute", JOB,
        f"--project={PROJECT}",
        f"--region={REGION}",
        "--async",
        f"--update-env-vars={','.join(env_pairs)}",
        "--format=json",
    )
    info = json.loads(out or "{}")
    exec_name = (info.get("metadata") or {}).get("name") or info.get("name") or ""
    local_dir = LOCAL_RUNS / args.run_id
    local_dir.mkdir(parents=True, exist_ok=True)
    if exec_name:
        (local_dir / "gcp_execution.json").write_text(
            json.dumps({"execution": exec_name, "job": JOB, "region": REGION, "project": PROJECT}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({"submitted": args.run_id, "job": JOB, "execution": exec_name, "gcs": gcs_run_prefix(args.run_id)}, indent=2))


def _pull_run_files(run_id: str, *, with_checkpoints: bool = False) -> Path:
    local_dir = LOCAL_RUNS / run_id
    local_dir.mkdir(parents=True, exist_ok=True)
    prefix = gcs_run_prefix(run_id)
    for fname in ("config.json", "status.json", "metrics.jsonl"):
        gcloud("storage", "cp", f"{prefix}/{fname}", str(local_dir / fname), optional=True)
    # Sync visual debug snapshots incrementally so Workbench updates immediately
    snap_dir = local_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    gcloud("storage", "rsync", "-r", f"{prefix}/snapshots", str(snap_dir), optional=True)
    if with_checkpoints:
        ckpt_dir = local_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        gcloud("storage", "rsync", "-r", f"{prefix}/checkpoints", str(ckpt_dir), optional=True)
    return local_dir


def _describe_latest_execution(run_id: str) -> dict[str, object]:
    exec_file = LOCAL_RUNS / run_id / "gcp_execution.json"
    exec_name = ""
    if exec_file.is_file():
        try:
            exec_name = str(json.loads(exec_file.read_text(encoding="utf-8")).get("execution") or "")
        except Exception:
            exec_name = ""
    if not exec_name:
        return {}
    raw = gcloud(
        "beta", "run", "jobs", "executions", "describe", exec_name,
        f"--project={PROJECT}", f"--region={REGION}", "--format=json",
        optional=True,
    )
    if not raw:
        return {"execution": exec_name}
    obj = json.loads(raw)
    st = obj.get("status") or {}
    conds = {c.get("type"): c.get("status") for c in (st.get("conditions") or []) if isinstance(c, dict)}
    return {
        "execution": exec_name,
        "running_count": st.get("runningCount", 0),
        "succeeded_count": st.get("succeededCount", 0),
        "failed_count": st.get("failedCount", 0),
        "completed_condition": conds.get("Completed"),
        "start_time": st.get("startTime"),
        "completion_time": st.get("completionTime"),
    }


def cmd_status(args: argparse.Namespace) -> None:
    exec_info = _describe_latest_execution(args.run_id)
    pulled_dir: Path | None = None
    if not args.no_pull:
        pulled_dir = _pull_run_files(args.run_id, with_checkpoints=args.with_checkpoints)
    local_dir = pulled_dir or (LOCAL_RUNS / args.run_id)
    status_obj = {}
    if (local_dir / "status.json").is_file():
        status_obj = json.loads((local_dir / "status.json").read_text(encoding="utf-8"))
    last_metric = {}
    mpath = local_dir / "metrics.jsonl"
    if mpath.is_file():
        lines = [ln for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            last_metric = json.loads(lines[-1])
    snap_steps = []
    idx_p = local_dir / "snapshots" / "index.json"
    if idx_p.is_file():
        snap_steps = [e.get("step") for e in json.loads(idx_p.read_text(encoding="utf-8")).get("snapshots", [])]
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "execution": exec_info,
                "status": status_obj,
                "last_metric": last_metric,
                "pulled_snapshot_steps": snap_steps,
                "local_dir": str(local_dir),
            },
            indent=2,
        )
    )


def cmd_pull(args: argparse.Namespace) -> None:
    local_dir = _pull_run_files(args.run_id, with_checkpoints=args.with_checkpoints)
    print(json.dumps({"pulled": args.run_id, "local_dir": str(local_dir), "with_checkpoints": args.with_checkpoints}, indent=2))


def cmd_logs(args: argparse.Namespace) -> None:
    exec_file = LOCAL_RUNS / args.run_id / "gcp_execution.json"
    filt = f'resource.type="cloud_run_job" AND resource.labels.job_name="{JOB}" AND NOT textPayload:"gcsfuse"'
    if exec_file.is_file():
        try:
            ename = json.loads(exec_file.read_text(encoding="utf-8")).get("execution")
            if ename:
                filt += f' AND labels."run.googleapis.com/execution_name"="{ename}"'
        except Exception:
            pass
    out = gcloud(
        "logging", "read", filt,
        f"--project={PROJECT}",
        f"--limit={args.limit}",
        "--order=desc",
        "--format=value(timestamp,textPayload,jsonPayload)",
    )
    lines = list(reversed((out or "").splitlines()))
    for ln in lines:
        print(ln)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Manage Orient Heb Cloud Run L4 training runs")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-probes", help="Upload 2 visual-monitoring-only donated probes to GCS")
    p_sync.add_argument("--donated-dir", default=str(LOCAL_DONATED_DIR))
    p_sync.add_argument("--force", action="store_true")
    p_sync.set_defaults(fn=cmd_sync_probes)

    p_sub = sub.add_parser("submit", help="Submit an Orient Heb L4 Cloud Run training execution")
    p_sub.add_argument("run_id", type=run_id_arg)
    p_sub.add_argument("--steps", type=int, default=1500)
    p_sub.add_argument("--glance-size", type=int, default=768)
    p_sub.add_argument("--detail-size", type=int, default=1280)
    p_sub.add_argument("--crop-size", type=int, default=192)
    p_sub.add_argument("--batch-size", type=int, default=4)
    p_sub.add_argument("--grad-accum", type=int, default=2)
    p_sub.add_argument("--lr", type=float, default=3e-4)
    p_sub.add_argument("--backbone-lr-mult", type=float, default=0.4)
    p_sub.add_argument("--warmup-steps", type=int, default=80)
    p_sub.add_argument("--val-pages", type=int, default=48)
    p_sub.add_argument("--snap-probes", type=int, default=6)
    p_sub.add_argument("--val-every", type=int, default=100)
    p_sub.add_argument("--log-every", type=int, default=20)
    p_sub.add_argument("--hebrew-hand-ratio", type=float, default=0.86)
    p_sub.add_argument("--no-paired-4rot", action="store_true")
    p_sub.add_argument("--seed", type=int, default=42)
    p_sub.add_argument("--skip-probes", action="store_true")
    p_sub.set_defaults(fn=cmd_submit)

    p_st = sub.add_parser("status", help="Check live L4 status and pull latest metrics/snapshots for Workbench")
    p_st.add_argument("run_id", type=run_id_arg)
    p_st.add_argument("--no-pull", action="store_true")
    p_st.add_argument("--with-checkpoints", action="store_true")
    p_st.set_defaults(fn=cmd_status)

    p_pl = sub.add_parser("pull", help="Pull metrics, snapshots, and optional checkpoints into orient_heb/runs/")
    p_pl.add_argument("run_id", type=run_id_arg)
    p_pl.add_argument("--with-checkpoints", action="store_true")
    p_pl.set_defaults(fn=cmd_pull)

    p_lg = sub.add_parser("logs", help="Read recent Cloud Run logs for a run")
    p_lg.add_argument("run_id", type=run_id_arg)
    p_lg.add_argument("--limit", type=int, default=40)
    p_lg.set_defaults(fn=cmd_logs)

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
