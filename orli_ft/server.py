"""Standalone HTTP inference server for the packaged ORLI artifact (L4/CUDA, MPS, CPU).

Zero extra web framework dependencies (uses Python stdlib ``ThreadingHTTPServer``)
and zero dependencies on ``ink_sep``, Kraken, or PyTorch Lightning.

Endpoints:
  - ``GET  /health``      Runtime readiness, device/GPU info, artifact manifest, supported schemas (unauthenticated for probes)
  - ``GET  /ready``       Alias for ``/health`` (Cloud Run startup probe)
  - ``POST /v1/align``    Donated image + ``sample-page/1.0`` target labels -> ``sample-page-aligned/1.0``
  - ``POST /v1/cutouts``  Unlabeled image (no page/areas/labels) -> ``line-cutouts/1.0``

Authentication:
  When ``ORLI_API_KEY`` (or ``--api-key``) is set, every ``/v1/*`` endpoint requires
  ``Authorization: Bearer <key>`` (verified with constant-time comparison).
  Set ``ORLI_REQUIRE_AUTH=1`` (or ``--require-auth``) in production so startup fails
  closed if ``ORLI_API_KEY`` is missing.

Example (NVIDIA L4 / CUDA):
  python -m orli_ft.server \
    --artifact dist/orli-v6-cutout \
    --device cuda --precision bf16 --host 0.0.0.0 --port 8080 --warmup
"""

from __future__ import annotations

import argparse
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
from typing import Any

from orli_ft.pipeline import OrliPipeline

MAX_BODY_BYTES = int(os.environ.get("ORLI_MAX_BODY_BYTES", str(32 * 1024 * 1024)))


def _parse_rot_deg(raw: Any) -> int | None:
    if raw is None or raw == "" or str(raw).lower() in ("auto", "none"):
        return None
    return int(raw)


def _is_truthy(val: str | None) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _extract_bearer_token(header_val: str | None) -> str | None:
    if not header_val:
        return None
    parts = header_val.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


class _OrliHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    pipeline: OrliPipeline,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` backed by a single loaded ``OrliPipeline``."""
    expected_key = (api_key or "").strip()

    class OrliRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(
            self,
            status: int,
            body: dict[str, Any],
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

        def _check_bearer_auth(self) -> bool:
            if not expected_key:
                return True
            token = _extract_bearer_token(self.headers.get("Authorization"))
            if token is not None and hmac.compare_digest(token, expected_key):
                return True
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"error": "Unauthorized: missing or invalid Bearer token"},
                extra_headers={"WWW-Authenticate": 'Bearer realm="orli-api"'},
            )
            return False

        def _read_chunked_body(self) -> bytes:
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(64 * 1024)
                if not size_line:
                    raise ValueError("Unexpected EOF in chunked request body")
                size_hex = size_line.split(b";", 1)[0].strip()
                try:
                    chunk_size = int(size_hex, 16)
                except ValueError as exc:
                    raise ValueError("Malformed chunk size in request body") from exc
                if chunk_size < 0:
                    raise ValueError("Negative chunk size in request body")
                if chunk_size == 0:
                    # Drain trailing headers until blank line
                    while True:
                        trailer = self.rfile.readline(64 * 1024)
                        if trailer in (b"", b"\r\n", b"\n"):
                            break
                    break
                total += chunk_size
                if total > MAX_BODY_BYTES:
                    raise ValueError(f"Request body too large ({total} > {MAX_BODY_BYTES} bytes)")
                data = self.rfile.read(chunk_size)
                if len(data) != chunk_size:
                    raise ValueError("Truncated chunk in request body")
                chunks.append(data)
                crlf = self.rfile.readline(4)
                if crlf not in (b"\r\n", b"\n"):
                    raise ValueError("Missing CRLF after chunk in request body")
            return b"".join(chunks)

        def _read_json(self) -> dict[str, Any]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                raw = self._read_chunked_body()
                if not raw:
                    raise ValueError("Empty request body")
            else:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header") from exc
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
                info["auth_required"] = bool(expected_key)
                info["endpoints"] = ["GET /health", "GET /ready", "POST /v1/align", "POST /v1/cutouts"]
                return self._send_json(HTTPStatus.OK, info)
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in ("/v1/align", "/v1/cutouts"):
                if not self._check_bearer_auth():
                    return
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

            if not self._check_bearer_auth():
                return

            try:
                body = self._read_json()

                if path == "/v1/align":
                    img_b64 = body.get("image_base64") or body.get("image")
                    target_labels = body.get("target_labels") or body.get("target") or body.get("labels")
                    if not img_b64:
                        raise ValueError("Missing required field 'image_base64'")
                    if not isinstance(target_labels, dict):
                        raise ValueError("Missing required JSON object field 'target_labels'")
                    max_lines = int(body["max_lines"]) if body.get("max_lines") else None
                    if max_lines is not None:
                        max_lines = max(1, min(128, max_lines))
                    result = pipeline.align(
                        img_b64,
                        target_labels,
                        mode=str(body.get("mode", "auto")),
                        poly_mode=str(body.get("poly_mode", "auto")),
                        rot_deg=_parse_rot_deg(body.get("rot_deg")),
                        rot_cw_deg=_parse_rot_deg(body.get("rot_cw_deg")),
                        orient_tta=str(body["orient_tta"]) if body.get("orient_tta") else None,
                        max_lines=max_lines,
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
                    max_lines = int(body["max_lines"]) if body.get("max_lines") else None
                    if max_lines is not None:
                        max_lines = max(1, min(128, max_lines))
                    result = pipeline.extract_cutouts(
                        img_b64,
                        poly_mode=str(body.get("poly_mode", "auto")),
                        rot_deg=_parse_rot_deg(body.get("rot_deg")),
                        rot_cw_deg=_parse_rot_deg(body.get("rot_cw_deg")),
                        orient_tta=str(body["orient_tta"]) if body.get("orient_tta") else None,
                        max_lines=max_lines,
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

    return _OrliHTTPServer((host, int(port)), OrliRequestHandler)


def main(argv: list[str] | None = None) -> None:
    default_port = int(os.environ.get("PORT") or os.environ.get("ORLI_PORT") or "8080")
    p = argparse.ArgumentParser(description="Standalone ORLI Align + Line Cutouts HTTP Server")
    p.add_argument(
        "--artifact",
        default=os.environ.get("ORLI_ARTIFACT_PATH", ""),
        help="Path to packaged artifact directory or .safetensors checkpoint (or set ORLI_ARTIFACT_PATH)",
    )
    p.add_argument(
        "--orient-artifact",
        default=os.environ.get("ORIENT_HEB_ARTIFACT_PATH", ""),
        help="Optional path to OrientHebModel checkpoint dir/.safetensors (auto-detected if bundled under <artifact>/orient_heb)",
    )
    p.add_argument(
        "--orient-tta",
        default=os.environ.get("ORIENT_HEB_TTA_MODE", ""),
        choices=["", "off", "auto", "detail", "full"],
        help="OrientHebModel TTA mode (default: artifact manifest or auto)",
    )
    p.add_argument("--device", default=os.environ.get("ORLI_DEVICE", "auto"), help="auto|cuda|mps|cpu")
    p.add_argument("--precision", default=os.environ.get("ORLI_PRECISION", "bf16"), choices=["bf16", "fp32", "fp16"])
    p.add_argument("--host", default=os.environ.get("ORLI_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=default_port)
    p.add_argument("--max-lines", type=int, default=64)
    p.add_argument(
        "--api-key",
        default=os.environ.get("ORLI_API_KEY", ""),
        help="Bearer API key required on /v1/* endpoints (defaults to ORLI_API_KEY)",
    )
    p.add_argument(
        "--require-auth",
        action="store_true",
        default=_is_truthy(os.environ.get("ORLI_REQUIRE_AUTH")),
        help="Fail startup if --api-key / ORLI_API_KEY is empty (defaults to ORLI_REQUIRE_AUTH)",
    )
    p.add_argument("--warmup", action="store_true", help="Run a warmup forward pass before accepting traffic")
    args = p.parse_args(argv)

    api_key = str(args.api_key or "").strip()
    if args.require_auth and not api_key:
        p.error("Refusing to start: --require-auth / ORLI_REQUIRE_AUTH is enabled but ORLI_API_KEY is empty")

    if not args.artifact:
        default_ckpt = (
            Path(__file__).resolve().parent
            / "runs"
            / "orli-v6-calibrated-1500"
            / "checkpoints"
            / "best.safetensors"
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
        orient_checkpoint=args.orient_artifact or None,
        orient_tta_mode=args.orient_tta or None,
    )
    if args.warmup:
        w_ms = pipe.warmup()
        print(f"[orli-server] Warmup finished in {w_ms} ms", flush=True)

    info = pipe.runtime_info()
    info["auth_required"] = bool(api_key)
    print(f"[orli-server] Ready on {args.host}:{args.port} (auth_required={bool(api_key)}): {json.dumps(info)}", flush=True)
    srv = create_server(pipe, host=args.host, port=args.port, api_key=api_key)

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        print(f"\n[orli-server] Received signal {signum}; shutting down.", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except ValueError:
        pass

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[orli-server] Shutting down.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
