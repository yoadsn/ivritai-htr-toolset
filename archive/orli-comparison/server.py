"""Local, inference-only ORLI endpoint for InkSep's viewer.

Run with archive/orli-comparison/.venv/bin/python archive/orli-comparison/server.py --model /path/to/orli_base.safetensors
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
import time

from PIL import Image, ImageOps

MAX_BODY = 24_000_000
MAX_PIXELS = 12_000_000
_model_lock = threading.Lock()
_task = None


def decode_image(data_url: str) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise ValueError("Expected an image data URL")
    encoded = data_url.partition(",")[2]
    if not encoded or len(encoded) > MAX_BODY:
        raise ValueError("Image is too large or empty")
    im = Image.open(BytesIO(base64.b64decode(encoded, validate=True)))
    if im.width * im.height > MAX_PIXELS:
        raise ValueError("Image exceeds 12 megapixels")
    return ImageOps.exif_transpose(im).convert("RGB")


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict(im: Image.Image, model_path: Path, device: str, max_lines: int) -> dict:
    """Keep the loaded weights in memory; prediction caches are not thread-safe."""
    global _task
    resolved_device = resolve_device(device)
    with _model_lock:
        if _task is None:
            from kraken.models import load_models
            from kraken.tasks.segmentation import SegmentationTaskModel
            _task = SegmentationTaskModel(load_models(str(model_path), tasks=["segmentation"]))
        from orli.configs import OrliSegmentationInferenceConfig
        # Published Zenodo orli_base.safetensors requires orli@7996f29 with bf16-true;
        # bf16-mixed never enters autocast in inference and silently loops in fp32.
        config = OrliSegmentationInferenceConfig(
            accelerator=resolved_device, device=1, precision="bf16-true", max_predicted_lines=max_lines,
            polygonize=False,
        )
        started = time.monotonic()
        result = _task.predict(im, config)
        elapsed = round(time.monotonic() - started, 2)
    # The list order is the model's predicted reading order, not a spatial sort.
    return {
        "width": im.width, "height": im.height, "seconds": elapsed,
        "device": resolved_device, "precision": "bf16-true",
        "max_lines": max_lines,
        "hit_limit": len(result.lines) >= max_lines,
        "lines": [{"order": idx + 1, "baseline": [list(point) for point in line.baseline]}
                  for idx, line in enumerate(result.lines)],
    }


class Handler(BaseHTTPRequestHandler):
    model_path: Path
    device = "cpu"
    max_lines = 96

    def _respond(self, status: int, body: dict):
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        # Only loopback viewer origins may read the response.
        origin = self.headers.get("Origin", "")
        if origin in ("http://127.0.0.1:8002", "http://localhost:8002"):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self._respond(204, {})

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"ready": self.model_path.is_file(), "model": self.model_path.name,
                                "device": self.device, "precision": "bf16-true",
                                "max_lines": self.max_lines})
        else:
            self._respond(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/infer":
            return self._respond(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("Request exceeds 24 MB")
            payload = json.loads(self.rfile.read(size))
            if not self.model_path.is_file():
                raise FileNotFoundError(f"ORLI weights missing: {self.model_path}")
            im = decode_image(payload["image"])
            self._respond(200, predict(im, self.model_path, self.device, self.max_lines))
        except (ValueError, KeyError, FileNotFoundError) as exc:
            self._respond(400, {"error": str(exc)})
        except Exception as exc:
            self._respond(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--max-lines", type=int, default=96)
    args = parser.parse_args()
    if not 1 <= args.max_lines <= 768:
        parser.error("--max-lines must be in 1..768")
    Handler.model_path = args.model.expanduser().resolve()
    Handler.device = resolve_device(args.device)
    Handler.max_lines = args.max_lines
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"ORLI inference: http://127.0.0.1:{args.port} · {Handler.model_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
