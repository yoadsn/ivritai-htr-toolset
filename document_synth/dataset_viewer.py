"""Local, read-only viewer for hebrew-htr-sharded dataset manifests."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import json
import mimetypes
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit


class Dataset:
    def __init__(self, manifest_path: str, gcloud_account: str | None = None):
        self.manifest_path = (
            manifest_path if manifest_path.startswith(("gs://", "file://"))
            else str(Path(manifest_path).resolve())
        )
        self.client = None
        self.gcloud_account = gcloud_account
        self.lock = threading.RLock()
        self.cache = tempfile.TemporaryDirectory(prefix="htr-dataset-viewer-")
        self.cached_tar = None
        self.rows_cache = OrderedDict()
        self.manifest = json.loads(self.read(self.manifest_path))
        if self.manifest.get("schema") != "hebrew-htr-sharded/1.0":
            raise ValueError("Expected a hebrew-htr-sharded/1.0 dataset manifest")
        self.splits = {"train": self.manifest.get("train_shards", [])}
        if self.manifest.get("val_heldout_writers"):
            self.splits["val"] = [self.manifest["val_heldout_writers"]]
        if not self.splits["train"]:
            raise ValueError("Manifest has no train shards")

    def resolve(self, uri: str) -> str:
        if uri.startswith(("gs://", "file://")) or Path(uri).is_absolute():
            return uri
        if self.manifest_path.startswith("gs://"):
            return self.manifest_path.rsplit("/", 1)[0] + "/" + uri
        base = self.manifest_path
        if base.startswith("file://"):
            base = unquote(urlsplit(base).path)
        return str(Path(base).resolve().parent / uri)

    def blob(self, uri):
        if self.client is None:
            try:
                from google.cloud import storage
                from google.auth.credentials import Credentials
            except ImportError as exc:
                raise RuntimeError(
                    "GCS support requires google-cloud-storage; install the viewer extra"
                ) from exc
            if self.gcloud_account:
                account = self.gcloud_account

                class GcloudCredentials(Credentials):
                    def refresh(self, request):
                        try:
                            result = subprocess.run(
                                ["gcloud", "auth", "print-access-token", f"--account={account}", "--quiet"],
                                capture_output=True, text=True, check=True, timeout=60,
                                env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
                            )
                        except subprocess.CalledProcessError as exc:
                            raise RuntimeError(
                                f"Could not refresh gcloud credentials for {account}. "
                                f"Run gcloud auth login {account} and retry."
                            ) from exc
                        self.token = result.stdout.strip()
                        if not self.token:
                            raise RuntimeError("gcloud returned an empty access token")
                        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=45)

                self.client = storage.Client(project="_", credentials=GcloudCredentials())
            else:
                self.client = storage.Client()
        bucket, separator, name = uri[5:].partition("/")
        if not separator or not bucket or not name:
            raise ValueError(f"Invalid GCS URI: {uri}")
        return self.client.bucket(bucket).blob(name)

    def read(self, uri: str) -> bytes:
        uri = self.resolve(uri)
        if uri.startswith("gs://"):
            return self.blob(uri).download_as_bytes()
        if uri.startswith("file://"):
            uri = unquote(urlsplit(uri).path)
        return Path(uri).read_bytes()

    def shard(self, split: str, index: int) -> dict:
        shards = self.splits.get(split)
        if shards is None or not 0 <= index < len(shards):
            raise ValueError("Unknown split or shard")
        return shards[index]

    def rows(self, split: str, index: int) -> list[dict]:
        key = (split, index)
        with self.lock:
            if key not in self.rows_cache:
                shard = self.shard(split, index)
                rows = [json.loads(line) for line in self.read(shard["jsonl_uri"]).splitlines() if line.strip()]
                if len(rows) != shard["num_samples"]:
                    raise ValueError(f"Incorrect row count in {shard['jsonl_uri']}")
                self.rows_cache[key] = rows
                while len(self.rows_cache) > 2:
                    self.rows_cache.popitem(last=False)
            self.rows_cache.move_to_end(key)
            return self.rows_cache[key]

    def image(self, split: str, shard_index: int, row_index: int) -> tuple[bytes, str]:
        # Keep the archive pinned while extracting: requests from an old page can
        # overlap navigation to another shard.
        with self.lock:
            shard = self.shard(split, shard_index)
            rows = self.rows(split, shard_index)
            if not 0 <= row_index < len(rows):
                raise ValueError("Unknown sample")
            uri = self.resolve(shard["tar_uri"])
            if uri.startswith("gs://"):
                if self.cached_tar != uri:
                    path = Path(self.cache.name) / "shard.tar"
                    partial = path.with_suffix(".part")
                    self.blob(uri).download_to_filename(str(partial))
                    partial.replace(path)
                    self.cached_tar = uri
                path = Path(self.cache.name) / "shard.tar"
            else:
                path = Path(unquote(urlsplit(uri).path) if uri.startswith("file://") else uri)
            with tarfile.open(path, "r:") as archive:
                member = archive.getmember(rows[row_index]["image"])
                if not member.isfile() or member.size > 20_000_000:
                    raise ValueError("Invalid image entry")
                image = archive.extractfile(member)
                if image is None:
                    raise ValueError("Missing image data")
                return image.read(), mimetypes.guess_type(member.name)[0] or "application/octet-stream"

    def close(self):
        self.cache.cleanup()


def handler_for(dataset: Dataset):
    html = Path(__file__).with_name("dataset_viewer.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Browsers cannot use a remote site's DNS name to reach this local
            # credentialed server. Do not expose arbitrary path/URL proxying.
            host = self.headers.get("Host", "").split(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                split = params.get("split", ["train"])[0]
                shard = int(params.get("shard", ["0"])[0])
                if url.path == "/":
                    return self.respond(html, "text/html; charset=utf-8")
                if url.path == "/api/dataset":
                    data = {
                        "path": dataset.manifest_path, "granularity": dataset.manifest.get("granularity", "line"),
                        "splits": {name: [
                            {"id": s.get("shard_id", str(i)), "count": s["num_samples"]}
                            for i, s in enumerate(shards)
                        ] for name, shards in dataset.splits.items()},
                    }
                    return self.json(data)
                if url.path == "/api/rows":
                    return self.json(dataset.rows(split, shard))
                if url.path == "/api/image":
                    image, content_type = dataset.image(split, shard, int(params["row"][0]))
                    return self.respond(image, content_type)
                self.send_error(404)
            except (ValueError, KeyError, IndexError, FileNotFoundError) as exc:
                self.json({"error": str(exc)}, 400)
            except Exception as exc:
                self.json({"error": str(exc)}, 500)

        def json(self, data, status=200):
            self.respond(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def respond(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Local path, file:// URI or gs:// URI of the dataset manifest")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--gcloud-account", help="Use this signed-in gcloud account instead of ADC")
    args = parser.parse_args()
    dataset = Dataset(args.manifest, args.gcloud_account)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(dataset))
        print(f"Serving {args.manifest} at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
