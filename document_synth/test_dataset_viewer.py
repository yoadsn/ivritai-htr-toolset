import io
import json
from pathlib import Path
import tarfile
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen
from http.server import ThreadingHTTPServer

from document_synth.dataset_viewer import Dataset, handler_for


class DatasetViewerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rows = [{"id": "sample", "image": "train_images/sample.jpg", "text": "שלום\nעולם"}]
        (self.root / "rows.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8",
        )
        with tarfile.open(self.root / "shard.tar", "w") as archive:
            data = b"image content"
            member = tarfile.TarInfo(rows[0]["image"])
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({
            "schema": "hebrew-htr-sharded/1.0",
            "train_shards": [{"shard_id": "train_0000", "num_samples": 1,
                              "tar_uri": "shard.tar", "jsonl_uri": "rows.jsonl"}],
        }), encoding="utf-8")
        self.dataset = Dataset(str(self.manifest))

    def tearDown(self):
        self.dataset.close()
        self.temp.cleanup()

    def test_relative_paths_and_newline(self):
        self.assertEqual(self.dataset.rows("train", 0)[0]["text"], "שלום\nעולם")
        self.assertEqual(self.dataset.image("train", 0, 0), (b"image content", "image/jpeg"))
        with self.assertRaises(ValueError):
            self.dataset.image("train", 0, -1)

    def test_http_routes_and_unknown_row(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.dataset))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/dataset") as response:
                self.assertEqual(json.load(response)["splits"]["train"][0]["count"], 1)
            with urlopen(base + "/api/image?row=0") as response:
                self.assertEqual(response.read(), b"image content")
            with self.assertRaises(HTTPError) as error:
                urlopen(base + "/api/image?row=1")
            self.assertEqual(error.exception.code, 400)
            with self.assertRaises(HTTPError) as error:
                urlopen(base + "/etc/passwd")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_gcs_range_is_not_downloaded_repeatedly(self):
        archive = (self.root / "shard.tar").read_bytes()
        labels = (self.root / "rows.jsonl").read_bytes()
        manifest = json.dumps({
            "schema": "hebrew-htr-sharded/1.0",
            "train_shards": [{"shard_id": "0", "num_samples": 1,
                              "tar_uri": "gs://bucket/shard.tar", "jsonl_uri": "gs://bucket/rows.jsonl"}],
        }).encode()
        objects = {"gs://bucket/manifest.json": manifest, "gs://bucket/rows.jsonl": labels,
                   "gs://bucket/shard.tar": archive}
        calls = []

        class FakeBlob:
            def __init__(self, uri):
                self.uri = uri

            def download_as_bytes(self):
                return objects[self.uri]

            def download_to_filename(self, filename):
                calls.append(self.uri)
                Path(filename).write_bytes(objects[self.uri])

        original = Dataset.blob
        Dataset.blob = lambda self, uri: FakeBlob(uri)
        try:
            remote = Dataset("gs://bucket/manifest.json")
            try:
                self.assertEqual(remote.image("train", 0, 0)[0], b"image content")
                self.assertEqual(remote.image("train", 0, 0)[0], b"image content")
                self.assertEqual(calls, ["gs://bucket/shard.tar"])
            finally:
                remote.close()
        finally:
            Dataset.blob = original


if __name__ == "__main__":
    unittest.main()
