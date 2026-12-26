"""Zero-inference static file server for the Strategy 2 In-Browser WebGPU/WASM prototype.

Serves static HTML, JS, local ONNX Runtime Web WASM assets, exported ONNX models,
and optional static demo photos with COOP/COEP headers so both WebGPU and
multi-threaded SIMD WASM (SharedArrayBuffer) run locally in the browser.

Usage:
    uv run python ink_sep/web_demo/serve.py --port 8003
"""

from __future__ import annotations

import argparse
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent
REPO_ROOT = WEB_ROOT.parent.parent
WILD_DIR = Path(os.environ.get("DOCUMENT_SYNTH_WILD_DIR", REPO_ROOT / "ink_sep" / "in_the_wild")).expanduser()
REAL_PAGE = Path(os.environ.get("DOCUMENT_SYNTH_REAL_PAGE", WILD_DIR / "0_p1.jpg")).expanduser()

DEMO_FILES = {
    "/demo/0_p1.jpg": REAL_PAGE,
    "/demo/19_065ab3ac_1_p1.jpg": WILD_DIR / "19_065ab3ac_1_p1.jpg",
}


class COIStaticHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "application/javascript",
        ".js": "application/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".json": "application/json",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def end_headers(self) -> None:
        # Required for SharedArrayBuffer multi-threaded WASM SIMD alongside WebGPU
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0]
        if clean in DEMO_FILES and DEMO_FILES[clean].is_file():
            return str(DEMO_FILES[clean])
        return super().translate_path(path)

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Static COOP/COEP server for Strategy 2 browser prototype.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8003)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), COIStaticHandler)
    print(f"[web_demo] Serving 100% client-side Strategy 2 browser demo at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
