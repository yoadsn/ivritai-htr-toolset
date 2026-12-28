"""Cloud Run Job task entrypoint for distributed sharded RTL Hebrew HTR generation.

Runs inside a CPU Cloud Run Job (e.g. --tasks=4 --parallelism=4 --cpu=8 --memory=16Gi = 32 cores).
Each task downloads the cleaned HeWiki prose corpus from GCS once, generates its assigned
10k-line uncompressed .tar shards (shard_idx % CLOUD_RUN_TASK_COUNT == CLOUD_RUN_TASK_INDEX),
uploads each shard atomically to GCS (.tar -> .jsonl -> .stats.json), and immediately deletes
the local shard before starting the next one so Cloud Run /tmp tmpfs stays tiny (<400 MB).
Task 0 also generates the held-out-writer validation shard (val_heldout_writers.tar).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import resource
import shutil
import time
from typing import Any

# Prevent BLAS/OpenMP thread oversubscription across multiprocessing workers
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from google.cloud import storage

from document_synth.crossouts import CROSSOUT_MODES
from document_synth.overcrops import DEFAULT_OVERCROP_RATE
from document_synth.htr_lines import (
    HebrewTextSampler,
    _init_bytes_worker,
    generate_shard_tar,
    split_writer_fonts,
)


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri!r}")
    rest = uri[5:]
    bucket, _, prefix = rest.partition("/")
    return bucket, prefix.strip("/")


def peak_rss_mb() -> tuple[float, float]:
    """Return (self_peak_mb, children_peak_mb) via resource.getrusage (KiB on Linux, bytes on macOS)."""
    div = 1024.0 * 1024.0 if os.uname().sysname == "Darwin" else 1024.0
    self_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div
    child_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / div
    return round(self_mb, 1), round(child_mb, 1)


def download_gcs_file(client: storage.Client, gcs_uri: str, dst: Path) -> Path:
    bucket_name, blob_name = parse_gcs_uri(gcs_uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    blob = client.bucket(bucket_name).blob(blob_name)
    if not blob.exists():
        raise FileNotFoundError(f"GCS object not found: {gcs_uri}")
    t0 = time.perf_counter()
    blob.download_to_filename(str(dst))
    mb = dst.stat().st_size / (1024.0 * 1024.0)
    print(f"[GCS] Downloaded {gcs_uri} ({mb:.1f} MiB) in {time.perf_counter() - t0:.2f}s", flush=True)
    return dst


def upload_file_gcs(
    bucket: storage.Bucket,
    local_path: Path,
    blob_name: str,
    *,
    content_type: str | None = None,
) -> None:
    t0 = time.perf_counter()
    blob = bucket.blob(blob_name)
    # 16 MiB chunk size gives fast resumable uploads on large .tar shards
    blob.chunk_size = 16 * 1024 * 1024
    blob.upload_from_filename(str(local_path), content_type=content_type, timeout=600)
    mb = local_path.stat().st_size / (1024.0 * 1024.0)
    dt = time.perf_counter() - t0
    print(f"[GCS] Uploaded gs://{bucket.name}/{blob_name} ({mb:.1f} MiB in {dt:.1f}s)", flush=True)


def run_task(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    task_index = int(args.task_index)
    task_count = int(args.task_count)
    out_bucket_name, out_prefix = parse_gcs_uri(args.gcs_output_uri)

    print(
        f"[Start] task={task_index}/{task_count} workers={args.workers} "
        f"shards={args.num_train_shards}x{args.lines_per_shard} val={args.val_lines} "
        f"dst=gs://{out_bucket_name}/{out_prefix}",
        flush=True,
    )

    client = storage.Client()
    out_bucket = client.bucket(out_bucket_name)

    work_root = Path(args.work_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    # 1. Stage cleaned HeWiki prose corpus from GCS (once per task)
    corpus_paths = tuple(args.corpus_file)
    corpus_path: Path | None = None
    if args.gcs_corpus_uri and (not corpus_paths or (task_index == 0 and args.val_lines > 0)):
        corpus_local = work_root / "hewiki_prose.txt"
        if not corpus_local.is_file():
            download_gcs_file(client, args.gcs_corpus_uri, corpus_local)
        corpus_path = corpus_local

    train_fonts, val_fonts = split_writer_fonts(
        seed=int(args.writer_split_seed),
        heldout_count=int(args.heldout_writers),
    )
    assert not ({f["writer"] for f in train_fonts} & {f["writer"] for f in val_fonts}), "Writer leak!"
    print(
        f"[Fonts] {len(train_fonts)} train writers | {len(val_fonts)} held-out val writers (seed={args.writer_split_seed})",
        flush=True,
    )

    # 2. Determine assigned train shards for this task
    assigned = [s for s in range(int(args.num_train_shards)) if s % task_count == task_index]
    pending: list[int] = []
    skipped = 0
    for s in assigned:
        tar_blob = f"{out_prefix}/shards/train_{s:04d}.tar"
        stats_blob = f"{out_prefix}/shards/train_{s:04d}.stats.json"
        if not args.overwrite and out_bucket.blob(stats_blob).exists() and out_bucket.blob(tar_blob).exists():
            print(f"[Skip] train_{s:04d} already complete in GCS", flush=True)
            skipped += 1
        else:
            pending.append(s)

    print(
        f"[Plan] task={task_index}: assigned={assigned} pending={pending} skipped={skipped}",
        flush=True,
    )

    # 3. Generate pending train shards using a single persistent worker pool (zero corpus reload overhead)
    shards_done = 0
    lines_done = 0
    if pending:
        corpus_str = str(corpus_path) if corpus_path is not None else None
        ex: ProcessPoolExecutor | None = None
        if args.workers > 1:
            sampler = HebrewTextSampler.from_corpus_files(corpus_paths) if corpus_paths else None
            ex = ProcessPoolExecutor(
                max_workers=int(args.workers),
                initializer=_init_bytes_worker,
                initargs=(corpus_str, train_fonts, "train", int(args.jpeg_quality), sampler),
            )
        try:
            for s in pending:
                shard_id = f"train_{s:04d}"
                shard_dir = work_root / shard_id
                if shard_dir.exists():
                    shutil.rmtree(shard_dir, ignore_errors=True)
                shard_dir.mkdir(parents=True, exist_ok=True)

                tar_local = shard_dir / f"{shard_id}.tar"
                jsonl_local = shard_dir / f"{shard_id}.jsonl"
                stats_local = shard_dir / f"{shard_id}.stats.json"
                shard_seed = int(args.base_seed) + s * 1_000_003
                writer_offset = (s * 97) % len(train_fonts)

                _, stats = generate_shard_tar(
                    tar_path=tar_local,
                    jsonl_path=jsonl_local,
                    img_subdir="train_images",
                    file_prefix=f"s{s:04d}_",
                    primary_jsonl_in_tar="train.jsonl",
                    alias_jsonls_in_tar=(f"shard_{s:04d}.jsonl",),
                    target_lines=int(args.lines_per_shard),
                    fonts=train_fonts,
                    corpus_path=corpus_path,
                    corpus_paths=corpus_paths,
                    base_seed=shard_seed,
                    texture_split="train",
                    writer_offset=writer_offset,
                    shard_id=shard_id,
                    workers=int(args.workers),
                    jpeg_quality=int(args.jpeg_quality),
                    executor=ex,
                    verbose=True,
                    crossouts=args.crossouts,
                    overcrop_rate=args.overcrop_rate,
                )
                self_mb, child_mb = peak_rss_mb()
                stats["task_index"] = task_index
                stats["task_count"] = task_count
                stats["workers"] = int(args.workers)
                stats["peak_rss_self_mb"] = self_mb
                stats["peak_rss_children_mb"] = child_mb
                stats_local.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

                # Atomic upload order: .tar -> .jsonl -> .stats.json (completion marker)
                upload_file_gcs(out_bucket, tar_local, f"{out_prefix}/shards/{shard_id}.tar", content_type="application/x-tar")
                upload_file_gcs(out_bucket, jsonl_local, f"{out_prefix}/shards/{shard_id}.jsonl", content_type="application/x-ndjson")
                upload_file_gcs(out_bucket, stats_local, f"{out_prefix}/shards/{shard_id}.stats.json", content_type="application/json")

                shutil.rmtree(shard_dir, ignore_errors=True)
                shards_done += 1
                lines_done += int(stats["num_samples"])
                print(
                    f"[Shard Done] {shard_id}: {stats['num_samples']:,} lines | "
                    f"{stats['lines_per_sec']} lines/s | {stats['tar_bytes']/1e6:.1f} MB | "
                    f"RSS self={self_mb}MB child={child_mb}MB",
                    flush=True,
                )
        finally:
            if ex is not None:
                ex.shutdown(wait=True)

    # 4. Task 0 also generates the held-out-writer validation shard
    if task_index == 0 and int(args.val_lines) > 0:
        val_tar_blob = f"{out_prefix}/val_heldout_writers.tar"
        val_stats_blob = f"{out_prefix}/val_heldout_writers.stats.json"
        if not args.overwrite and out_bucket.blob(val_stats_blob).exists() and out_bucket.blob(val_tar_blob).exists():
            print("[Skip] val_heldout_writers already complete in GCS", flush=True)
        else:
            val_dir = work_root / "val_heldout_writers"
            if val_dir.exists():
                shutil.rmtree(val_dir, ignore_errors=True)
            val_dir.mkdir(parents=True, exist_ok=True)
            tar_local = val_dir / "val_heldout_writers.tar"
            jsonl_local = val_dir / "val_heldout_writers.jsonl"
            stats_local = val_dir / "val_heldout_writers.stats.json"
            val_seed = int(args.base_seed) + 500_000_000

            _, vstats = generate_shard_tar(
                tar_path=tar_local,
                jsonl_path=jsonl_local,
                img_subdir="val_images",
                file_prefix="v_",
                primary_jsonl_in_tar="val_heldout_writers.jsonl",
                alias_jsonls_in_tar=("val.jsonl",),
                target_lines=int(args.val_lines),
                fonts=val_fonts,
                corpus_path=corpus_path,
                base_seed=val_seed,
                texture_split="holdout",
                writer_offset=0,
                shard_id="val_heldout_writers",
                workers=int(args.workers),
                jpeg_quality=int(args.jpeg_quality),
                executor=None,
                verbose=True,
            )
            self_mb, child_mb = peak_rss_mb()
            vstats["task_index"] = task_index
            vstats["workers"] = int(args.workers)
            vstats["peak_rss_self_mb"] = self_mb
            vstats["peak_rss_children_mb"] = child_mb
            stats_local.write_text(json.dumps(vstats, ensure_ascii=False, indent=2), encoding="utf-8")

            upload_file_gcs(out_bucket, tar_local, val_tar_blob, content_type="application/x-tar")
            upload_file_gcs(out_bucket, jsonl_local, f"{out_prefix}/val_heldout_writers.jsonl", content_type="application/x-ndjson")
            upload_file_gcs(out_bucket, stats_local, val_stats_blob, content_type="application/json")
            shutil.rmtree(val_dir, ignore_errors=True)
            print(
                f"[Val Done] val_heldout_writers: {vstats['num_samples']:,} lines | "
                f"{vstats['lines_per_sec']} lines/s | {vstats['tar_bytes']/1e6:.1f} MB | "
                f"RSS self={self_mb}MB child={child_mb}MB",
                flush=True,
            )

    total_dt = time.perf_counter() - t_start
    self_mb, child_mb = peak_rss_mb()
    print(
        f"[Task Complete] task={task_index}/{task_count} shards_generated={shards_done} "
        f"shards_skipped={skipped} train_lines_generated={lines_done:,} "
        f"elapsed={total_dt:.1f}s peak_rss_self={self_mb}MB peak_rss_child={child_mb}MB",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Cloud Run Job entrypoint for sharded Hebrew HTR generation.")
    p.add_argument("--gcs-output-uri", default=os.environ.get("GCS_OUTPUT_URI", ""), required=False)
    p.add_argument(
        "--gcs-corpus-uri",
        default=os.environ.get(
            "GCS_CORPUS_URI",
            "gs://project-71583fab-5cd0-4bba-a6f-orli-train/datasets/_assets/hewiki_prose_v1/hewiki_2500.txt",
        ),
    )
    p.add_argument("--corpus-file", type=Path, action="append", default=[],
                   help="UTF-8 Hebrew text source available inside the job container (repeatable, training only)")
    p.add_argument("--num-train-shards", type=int, default=int(os.environ.get("NUM_TRAIN_SHARDS", "40")))
    p.add_argument("--lines-per-shard", type=int, default=int(os.environ.get("LINES_PER_SHARD", "10000")))
    p.add_argument("--val-lines", type=int, default=int(os.environ.get("VAL_LINES", "2000")))
    p.add_argument("--base-seed", type=int, default=int(os.environ.get("BASE_SEED", "20261225")))
    p.add_argument("--writer-split-seed", type=int, default=int(os.environ.get("WRITER_SPLIT_SEED", "731")))
    p.add_argument("--heldout-writers", type=int, default=int(os.environ.get("HELDOUT_WRITERS", "20")))
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    p.add_argument("--jpeg-quality", type=int, default=int(os.environ.get("JPEG_QUALITY", "93")))
    p.add_argument("--crossouts", choices=CROSSOUT_MODES, default=os.environ.get("CROSSOUTS", "off"))
    p.add_argument("--overcrop-rate", type=float, default=os.environ.get("OVERCROP_RATE", str(DEFAULT_OVERCROP_RATE)))
    p.add_argument("--overwrite", action="store_true", default=os.environ.get("OVERWRITE", "0") == "1")
    p.add_argument("--work-dir", default=os.environ.get("WORK_DIR", "/tmp/htr_gen_work"))
    p.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    p.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    args = p.parse_args()
    if not 0 <= args.overcrop_rate <= 1:
        p.error("--overcrop-rate must be between 0 and 1")

    if not args.gcs_output_uri:
        raise SystemExit("ERROR: --gcs-output-uri (or GCS_OUTPUT_URI env var) is required.")
    run_task(args)


if __name__ == "__main__":
    main()
