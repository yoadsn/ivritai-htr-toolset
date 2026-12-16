"""Standalone HTTP inference server for the packaged ORLI artifact (L4/CUDA, MPS, CPU).

Zero extra web framework dependencies (uses Python stdlib ``ThreadingHTTPServer``)
and zero dependencies on ``ink_sep``, Kraken, or PyTorch Lightning.

Endpoints:
  - ``GET  /health``      Runtime readiness, device/GPU info, artifact manifest, supported schemas
  - ``POST /v1/align``    Donated image + ``sample-page/1.0`` target labels -> ``sample-page-aligned/1.0``
  - ``POST /v1/cutouts``  Unlabeled image (no page/areas/labels) -> ``line-cutouts/1.0``

Example (NVIDIA L4 / CUDA):
  python -m orli_ft.server \
    --artifact dist/orli-v2-cutout \
    --device cuda --precision bf16 --host 0.0.0.0 --port 8080 --warmup
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any

from orli_ft.pipeline import OrliPipeline

MAX_BODY_BYTES = int(os.environ.get("ORLI_MAX_BODY_BYTES", str(32 * 1024 * 1024)))


def _parse_rot_deg(raw: Any) -> int | None:
    if raw is None or raw == "" or str(raw).lower() in ("auto", "none"):
        return None
    return int(raw)


def create_server(
    pipeline: OrliPipeline,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` backed by a single loaded ``OrliPipeline``."""

    class OrliRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Empty request body")
            if length > MAX_BODY_BYTES:
                raise ValueError(f"Request body too large ({length} > {MAX_BODY_BYTES} bytes)")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("Expected JSON object body")
            return obj

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/health", "/ready"):
                info = pipeline.runtime_info()
                info["status"] = "ok"
                info["endpoints"] = ["GET /health", "POST /v1/align", "POST /v1/cutouts"]
                return self._send_json(HTTPStatus.OK, info)
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                body = self._read_json()

                if path == "/v1/align":
                    img_b64 = body.get("image_base64") or body.get("image")
                    target_labels = body.get("target_labels") or body.get("target") or body.get("labels")
                    if not img_b64:
                        raise ValueError("Missing required field 'image_base64'")
                    if not isinstance(target_labels, dict):
                        raise ValueError("Missing required JSON object field 'target_labels'")
                    result = pipeline.align(
                        img_b64,
                        target_labels,
                        mode=str(body.get("mode", "auto")),
                        poly_mode=str(body.get("poly_mode", "auto")),
                        rot_deg=_parse_rot_deg(body.get("rot_deg")),
                        max_lines=int(body["max_lines"]) if body.get("max_lines") else None,
                        include_crops=bool(body.get("include_crops", False)),
                        crop_style=str(body.get("crop_style", "dimmed")),
                        crop_max_w=int(body.get("crop_max_w", 640)),
                        include_mask_previews=bool(body.get("include_mask_previews", False)),
                        apply_exif=bool(body.get("apply_exif", False)),
                        uid=str(body.get("uuid") or body.get("id") or ""),
                    )
                    return self._send_json(HTTPStatus.OK, result)

                if path == "/v1/cutouts":
                    img_b64 = body.get("image_base64") or body.get("image")
                    if not img_b64:
                        raise ValueError("Missing required field 'image_base64'")
                    result = pipeline.extract_cutouts(
                        img_b64,
                        poly_mode=str(body.get("poly_mode", "auto")),
                        rot_deg=_parse_rot_deg(body.get("rot_deg")),
                        max_lines=int(body["max_lines"]) if body.get("max_lines") else None,
                        include_crops=bool(body.get("include_crops", True)),
                        crop_style=str(body.get("crop_style", "dimmed")),
                        crop_max_w=int(body.get("crop_max_w", 900)),
                        include_mask_previews=bool(body.get("include_mask_previews", False)),
                        include_raw_preview=bool(body.get("include_raw_preview", False)),
                        preview_max_side=int(body.get("preview_max_side", 1280)),
                        apply_exif=bool(body.get("apply_exif", True)),
                    )
                    return self._send_json(HTTPStatus.OK, result)

                return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except Exception as e:
                return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(e)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[orli-server] {self.address_string()} - {fmt % args}", flush=True)

    return ThreadingHTTPServer((host, int(port)), OrliRequestHandler)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Standalone ORLI Align + Line Cutouts HTTP Server")
    p.add_argument(
        "--artifact",
        default=os.environ.get("ORLI_ARTIFACT_PATH", ""),
        help="Path to packaged artifact directory or .safetensors checkpoint (or set ORLI_ARTIFACT_PATH)",
    )
    p.add_argument("--device", default=os.environ.get("ORLI_DEVICE", "auto"), help="auto|cuda|mps|cpu")
    p.add_argument("--precision", default=os.environ.get("ORLI_PRECISION", "bf16"), choices=["bf16", "fp32", "fp16"])
    p.add_argument("--host", default=os.environ.get("ORLI_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ORLI_PORT", "8080")))
    p.add_argument("--max-lines", type=int, default=64)
    p.add_argument("--warmup", action="store_true", help="Run a warmup forward pass before accepting traffic")
    args = p.parse_args(argv)

    if not args.artifact:
        default_ckpt = (
            Path(__file__).resolve().parent
            / "runs"
            / "20261214_orli_v2_cutout_mask_mps_1500"
            / "checkpoints"
            / "best_mask.safetensors"
        )
        if default_ckpt.is_file():
            args.artifact = str(default_ckpt)
        else:
            p.error("--artifact (or ORLI_ARTIFACT_PATH) is required")

    print(f"[orli-server] Loading artifact {args.artifact} on device={args.device} precision={args.precision}...", flush=True)
    pipe = OrliPipeline(
        args.artifact,
        device=args.device,
        precision=args.precision,
        max_lines=args.max_lines,
    )
    if args.warmup:
        w_ms = pipe.warmup()
        print(f"[orli-server] Warmup finished in {w_ms} ms", flush=True)

    info = pipe.runtime_info()
    print(f"[orli-server] Ready: {json.dumps(info)}", flush=True)
    srv = create_server(pipe, host=args.host, port=args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[orli-server] Shutting down.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
