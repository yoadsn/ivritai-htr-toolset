"""Finalize a sharded GCS Hebrew HTR dataset: verify completeness, merge stats/manifest, build QA artifacts.

Works cleanly from local macOS (using ``gcloud storage`` with ``--account`` / ``--project``)
OR inside GCP (using ``google.cloud.storage`` when available).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any

from document_synth.htr_lines import (
    HEBREW_LETTERS,
    _pick_diverse_samples,
    build_qa_html,
    build_qa_sheet,
)


def _gcloud_cmd(args: list[str], account: str | None, project: str | None) -> list[str]:
    cmd = ["gcloud", "storage"]
    if account:
        cmd.append(f"--account={account}")
    if project:
        cmd.append(f"--project={project}")
    cmd.extend(args)
    return cmd


def _gcs_ls(prefix_uri: str, account: str | None, project: str | None) -> set[str]:
    uri = prefix_uri.rstrip("/") + "/**"
    res = subprocess.run(
        _gcloud_cmd(["ls", uri], account, project),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return set()
    return {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}


def _gcs_cp(srcs: list[str], dst: str, account: str | None, project: str | None) -> None:
    subprocess.run(_gcloud_cmd(["cp", *srcs, dst], account, project), check=True)


def _merge_shard_stats(
    shard_stats_list: list[dict[str, Any]],
    jsonl_paths: list[Path],
) -> dict[str, Any]:
    """Merge exact global counts, distributions, and full vocabulary across all shards."""
    total_samples = 0
    total_pages = 0
    total_tar_bytes = 0
    total_shard_sec = 0.0
    max_rss_self = 0.0
    max_rss_child = 0.0

    writers: set[str] = set()
    by_source: Counter[str] = Counter()
    by_pen: Counter[str] = Counter()
    by_ruling: Counter[str] = Counter()
    by_bleed: Counter[str] = Counter()
    by_crop_style: Counter[str] = Counter()
    by_degrade: Counter[str] = Counter()
    by_page_3d: Counter[str] = Counter()
    heb_counts: Counter[str] = Counter()

    for st in shard_stats_list:
        total_samples += int(st["num_samples"])
        total_pages += int(st.get("pages_rendered") or 0)
        total_tar_bytes += int(st.get("tar_bytes") or 0)
        total_shard_sec += float(st.get("elapsed_sec") or 0.0)
        max_rss_self = max(max_rss_self, float(st.get("peak_rss_self_mb") or 0.0))
        max_rss_child = max(max_rss_child, float(st.get("peak_rss_children_mb") or 0.0))
        writers.update(st.get("writers", []))
        for name, dst_c in (
            ("by_source", by_source),
            ("by_pen", by_pen),
            ("by_ruling", by_ruling),
            ("by_bleed", by_bleed),
            ("by_crop_style", by_crop_style),
            ("by_degrade", by_degrade),
            ("by_page_3d", by_page_3d),
            ("hebrew_letter_counts", heb_counts),
        ):
            dst_c.update(st.get(name, {}))

    # Exact global vocabulary & length quantiles across all JSONL rows
    vocab: set[str] = set()
    total_word_tokens = 0
    wlens: list[int] = []
    clens: list[int] = []
    ws: list[int] = []
    hs: list[int] = []
    row_count_check = 0
    for jp in jsonl_paths:
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                row_count_check += 1
                toks = r["text"].split()
                vocab.update(toks)
                total_word_tokens += len(toks)
                wlens.append(len(toks))
                clens.append(len(r["text"]))
                ws.append(int(r["size"][0]))
                hs.append(int(r["size"][1]))

    assert row_count_check == total_samples, f"JSONL count {row_count_check} != stats count {total_samples}"
    wlens.sort()
    clens.sort()
    ws.sort()
    hs.sort()

    def _med(a: list[int]) -> int:
        return a[len(a) // 2] if a else 0

    heb_dict = {ch: int(heb_counts.get(ch, 0)) for ch in HEBREW_LETTERS}
    return {
        "num_samples": total_samples,
        "num_shards": len(shard_stats_list),
        "pages_rendered": total_pages,
        "lines_per_page_avg": round(total_samples / max(1, total_pages), 2),
        "total_tar_bytes": total_tar_bytes,
        "total_tar_gb": round(total_tar_bytes / (1024.0**3), 3),
        "sum_shard_elapsed_sec": round(total_shard_sec, 2),
        "avg_per_task_lines_per_sec": round(total_samples / max(total_shard_sec, 1e-6), 2),
        "peak_rss_self_mb": round(max_rss_self, 1),
        "peak_rss_children_mb": round(max_rss_child, 1),
        "num_writers": len(writers),
        "writers": sorted(writers),
        "unique_word_tokens": len(vocab),
        "total_word_tokens": total_word_tokens,
        "word_len": {"min": wlens[0], "median": _med(wlens), "max": wlens[-1]} if wlens else {},
        "char_len": {"min": clens[0], "median": _med(clens), "max": clens[-1]} if clens else {},
        "image_width": {"min": ws[0], "median": _med(ws), "max": ws[-1]} if ws else {},
        "image_height": {"min": hs[0], "median": _med(hs), "max": hs[-1]} if hs else {},
        "by_source": dict(by_source),
        "by_pen": dict(by_pen),
        "by_ruling": dict(by_ruling),
        "by_bleed": dict(by_bleed),
        "by_crop_style": dict(by_crop_style),
        "by_degrade": dict(by_degrade),
        "by_page_3d": dict(by_page_3d),
        "hebrew_letter_min_count": min(heb_dict.values()) if heb_dict else 0,
        "hebrew_letter_counts": heb_dict,
    }


def _extract_sampled_images_from_tar(
    tar_path: Path,
    wanted_records: list[dict[str, Any]],
    out_root: Path,
) -> list[dict[str, Any]]:
    wanted_names = {r["image"]: r for r in wanted_records}
    found: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            rec = wanted_names.get(member.name)
            if rec is None:
                continue
            dst = out_root / member.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is not None:
                dst.write_bytes(src_f.read())
                found.append(rec)
            if len(found) == len(wanted_names):
                break
    return found


def finalize_dataset(
    *,
    gcs_uri: str,
    num_train_shards: int,
    expected_lines_per_shard: int,
    expected_val_lines: int,
    local_out_dir: Path | None,
    account: str | None,
    project: str | None,
    qa_samples: int = 24,
    qa_html_train: int = 48,
    qa_html_val: int = 24,
    seed: int = 20261225,
) -> dict[str, Any]:
    prefix = gcs_uri.rstrip("/")
    print(f"[Finalize] Inspecting {prefix} ...", flush=True)
    objs = _gcs_ls(prefix, account, project)

    # 1. Verify 100% shard completeness
    missing: list[str] = []
    train_stats_uris: list[str] = []
    train_jsonl_uris: list[str] = []
    for s in range(num_train_shards):
        for ext in (".tar", ".jsonl", ".stats.json"):
            u = f"{prefix}/shards/train_{s:04d}{ext}"
            if u not in objs:
                missing.append(u)
        train_stats_uris.append(f"{prefix}/shards/train_{s:04d}.stats.json")
        train_jsonl_uris.append(f"{prefix}/shards/train_{s:04d}.jsonl")

    has_val = expected_val_lines > 0
    if has_val:
        for ext in (".tar", ".jsonl", ".stats.json"):
            u = f"{prefix}/val_heldout_writers{ext}"
            if u not in objs:
                missing.append(u)

    if missing:
        raise RuntimeError(f"Incomplete dataset in {prefix}! Missing {len(missing)} objects (first 10): {missing[:10]}")
    print(f"[Finalize] Verified all {num_train_shards} train shards + val shard present in GCS.", flush=True)

    with tempfile.TemporaryDirectory(prefix="htr_finalize_") as tmp_s:
        tmp = Path(tmp_s)
        meta_dir = tmp / "meta"
        meta_dir.mkdir()
        qa_dir = tmp / "qa_extract"
        qa_dir.mkdir()

        # 2. Download lightweight .stats.json and .jsonl files
        dl_list = train_stats_uris + train_jsonl_uris
        if has_val:
            dl_list.extend(
                [
                    f"{prefix}/val_heldout_writers.stats.json",
                    f"{prefix}/val_heldout_writers.jsonl",
                ]
            )
        _gcs_cp(dl_list, str(meta_dir) + "/", account, project)

        train_stats_list: list[dict[str, Any]] = []
        train_jsonl_paths: list[Path] = []
        shard_manifest_entries: list[dict[str, Any]] = []
        for s in range(num_train_shards):
            sp = meta_dir / f"train_{s:04d}.stats.json"
            jp = meta_dir / f"train_{s:04d}.jsonl"
            st = json.loads(sp.read_text(encoding="utf-8"))
            if int(st["num_samples"]) != expected_lines_per_shard:
                raise RuntimeError(f"train_{s:04d} has {st['num_samples']} lines, expected {expected_lines_per_shard}")
            train_stats_list.append(st)
            train_jsonl_paths.append(jp)
            shard_manifest_entries.append(
                {
                    "shard_id": f"train_{s:04d}",
                    "tar_uri": f"{prefix}/shards/train_{s:04d}.tar",
                    "jsonl_uri": f"{prefix}/shards/train_{s:04d}.jsonl",
                    "stats_uri": f"{prefix}/shards/train_{s:04d}.stats.json",
                    "num_samples": int(st["num_samples"]),
                    "tar_bytes": int(st["tar_bytes"]),
                    "tar_sha256": st["tar_sha256"],
                    "base_seed": int(st["base_seed"]),
                }
            )

        merged_train = _merge_shard_stats(train_stats_list, train_jsonl_paths)

        merged_val: dict[str, Any] = {}
        val_manifest: dict[str, Any] | None = None
        if has_val:
            vst = json.loads((meta_dir / "val_heldout_writers.stats.json").read_text(encoding="utf-8"))
            vjp = meta_dir / "val_heldout_writers.jsonl"
            if int(vst["num_samples"]) != expected_val_lines:
                raise RuntimeError(f"val_heldout_writers has {vst['num_samples']} lines, expected {expected_val_lines}")
            merged_val = _merge_shard_stats([vst], [vjp])
            val_manifest = {
                "shard_id": "val_heldout_writers",
                "tar_uri": f"{prefix}/val_heldout_writers.tar",
                "jsonl_uri": f"{prefix}/val_heldout_writers.jsonl",
                "stats_uri": f"{prefix}/val_heldout_writers.stats.json",
                "num_samples": int(vst["num_samples"]),
                "tar_bytes": int(vst["tar_bytes"]),
                "tar_sha256": vst["tar_sha256"],
                "base_seed": int(vst["base_seed"]),
            }
            # Strict writer-disjoint check across full 400k train and val
            overlap = set(merged_train["writers"]) & set(merged_val["writers"])
            if overlap:
                raise RuntimeError(f"WRITER OVERLAP DETECTED between train and val: {sorted(overlap)}")

        # 3. Sample diverse QA images directly from GCS shards (pick up to 4 spread-out train shards + val tar)
        sample_shard_ids = sorted(
            set(
                [0, num_train_shards // 3, (2 * num_train_shards) // 3, num_train_shards - 1]
                if num_train_shards >= 4
                else list(range(num_train_shards))
            )
        )
        tars_to_fetch = [f"{prefix}/shards/train_{s:04d}.tar" for s in sample_shard_ids]
        if has_val:
            tars_to_fetch.append(f"{prefix}/val_heldout_writers.tar")
        tar_dl_dir = tmp / "sample_tars"
        tar_dl_dir.mkdir()
        print(f"[Finalize] Downloading {len(tars_to_fetch)} sample shard tar(s) for visual QA ...", flush=True)
        _gcs_cp(tars_to_fetch, str(tar_dl_dir) + "/", account, project)

        train_qa_pool: list[dict[str, Any]] = []
        per_shard_pick = max(16, (qa_html_train + len(sample_shard_ids) - 1) // len(sample_shard_ids) + 4)
        for s in sample_shard_ids:
            rows_s = [json.loads(l) for l in (meta_dir / f"train_{s:04d}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            picked_s = _pick_diverse_samples(rows_s, per_shard_pick, seed + s)
            extracted = _extract_sampled_images_from_tar(tar_dl_dir / f"train_{s:04d}.tar", picked_s, qa_dir)
            train_qa_pool.extend(extracted)

        val_qa_pool: list[dict[str, Any]] = []
        if has_val:
            rows_v = [json.loads(l) for l in (meta_dir / "val_heldout_writers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            picked_v = _pick_diverse_samples(rows_v, max(qa_html_val, qa_samples), seed + 999)
            val_qa_pool = _extract_sampled_images_from_tar(tar_dl_dir / "val_heldout_writers.tar", picked_v, qa_dir)

        n_tr_sheet = qa_samples // 2 if val_qa_pool else qa_samples
        n_vl_sheet = qa_samples - n_tr_sheet if val_qa_pool else 0
        sheet_recs = _pick_diverse_samples(train_qa_pool, n_tr_sheet, seed) + _pick_diverse_samples(val_qa_pool, n_vl_sheet, seed + 1)

        out_bundle = tmp / "bundle"
        out_bundle.mkdir()
        qa_png = build_qa_sheet(qa_dir, sheet_recs, out_bundle / "qa_sheet.png", num_samples=len(sheet_recs), seed=seed)
        qa_html = build_qa_html(
            qa_dir,
            _pick_diverse_samples(train_qa_pool, qa_html_train, seed + 2),
            _pick_diverse_samples(val_qa_pool, qa_html_val, seed + 3),
            out_bundle / "qa_preview.html",
            n_train=qa_html_train,
            n_val=qa_html_val,
            seed=seed,
            embed_images=True,
        )

        dataset_stats = {
            "generator": "document_synth.gcp_gen",
            "gcs_uri": prefix,
            "train": merged_train,
            "val_heldout_writers": merged_val,
        }
        manifest = {
            "schema": "hebrew-htr-sharded/1.0",
            "gcs_uri": prefix,
            "train_total_samples": merged_train["num_samples"],
            "train_num_shards": num_train_shards,
            "train_total_tar_bytes": merged_train["total_tar_bytes"],
            "train_writers": merged_train["num_writers"],
            "val_total_samples": merged_val.get("num_samples", 0),
            "val_writers": merged_val.get("num_writers", 0),
            "writer_overlap_count": 0,
            "train_shards": shard_manifest_entries,
            "val_heldout_writers": val_manifest,
            "artifacts": {
                "dataset_stats": f"{prefix}/dataset_stats.json",
                "qa_sheet": f"{prefix}/qa_sheet.png",
                "qa_preview": f"{prefix}/qa_preview.html",
            },
        }

        stats_path = out_bundle / "dataset_stats.json"
        manifest_path = out_bundle / "manifest.json"
        stats_path.write_text(json.dumps(dataset_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        # 4. Upload finalized artifacts to GCS
        _gcs_cp(
            [str(manifest_path), str(stats_path), str(qa_png), str(qa_html)],
            prefix + "/",
            account,
            project,
        )
        print(f"[Finalize] Uploaded manifest.json, dataset_stats.json, qa_sheet.png, qa_preview.html -> {prefix}/", flush=True)

        # 5. Save optional local copy for instant inspection
        if local_out_dir is not None:
            local_out_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("manifest.json", "dataset_stats.json", "qa_sheet.png", "qa_preview.html"):
                shutil.copyfile(out_bundle / fn, local_out_dir / fn)
            print(f"[Finalize] Saved local inspection copy -> {local_out_dir}", flush=True)

    return dataset_stats


def main() -> None:
    p = argparse.ArgumentParser(description="Verify & finalize sharded GCS Hebrew HTR dataset.")
    p.add_argument("--gcs-uri", required=True, help="GCS dataset root URI (e.g. gs://.../datasets/hebrew_hand_v2_400k)")
    p.add_argument("--num-train-shards", type=int, required=True)
    p.add_argument("--lines-per-shard", type=int, required=True)
    p.add_argument("--val-lines", type=int, default=2000)
    p.add_argument("--local-out-dir", type=Path, default=None)
    p.add_argument("--account", default="yoadsn@gmail.com")
    p.add_argument("--project", default="project-71583fab-5cd0-4bba-a6f")
    p.add_argument("--qa-samples", type=int, default=24)
    args = p.parse_args()

    stats = finalize_dataset(
        gcs_uri=args.gcs_uri,
        num_train_shards=args.num_train_shards,
        expected_lines_per_shard=args.lines_per_shard,
        expected_val_lines=args.val_lines,
        local_out_dir=args.local_out_dir,
        account=args.account,
        project=args.project,
        qa_samples=args.qa_samples,
    )
    tr = stats["train"]
    vl = stats["val_heldout_writers"]
    print(
        f"[Summary] Train: {tr['num_samples']:,} lines across {tr['num_shards']} shards "
        f"({tr['total_tar_gb']} GiB, {tr['num_writers']} writers, {tr['unique_word_tokens']:,} unique words, "
        f"min_letter={tr['hebrew_letter_min_count']}) | "
        f"Val: {vl.get('num_samples', 0):,} lines ({vl.get('num_writers', 0)} held-out writers)",
        flush=True,
    )


if __name__ == "__main__":
    main()
