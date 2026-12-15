#!/usr/bin/env python3
"""Local web server for the Jeveration (MLX) continuous image generation demo."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import logging
import secrets
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
sys.path.insert(0, str(ROOT / "jeveration-mlx-port"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("jeveration-demo")

MAX_BODY_BYTES = 8192
MAX_PROMPT_LEN = 1500

STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


class ModelState:
    """Thread-safe holder that pins all MLX work to one dedicated thread."""

    def __init__(self, weights_dir: Path) -> None:
        self.weights_dir = weights_dir
        self.pipeline: Any = None
        self.status: str = "loading"
        self.error: str | None = None
        self.load_time_ms: int | None = None
        self.infer_lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")

    def start_loading(self) -> None:
        self._executor.submit(self._load_on_mlx_thread)

    def _load_on_mlx_thread(self) -> None:
        try:
            logger.info("Loading Jeveration MLX weights from %s ...", self.weights_dir)
            t0 = time.perf_counter()
            from jeveration.mlx_pipeline import MLXPipeline

            self.pipeline = MLXPipeline(str(self.weights_dir))
            self.load_time_ms = int(round((time.perf_counter() - t0) * 1000))
            self.status = "ready"
            logger.info("Model ready in %.2fs", self.load_time_ms / 1000.0)
        except Exception:
            logger.exception("Failed to load Jeveration MLX weights")
            self.error = "Failed to load model weights. Check server logs."
            self.status = "error"

    def _generate_on_mlx_thread(self, prompt: str, seed: int) -> tuple[Any, int]:
        t0 = time.perf_counter()
        image_arr = self.pipeline.text_to_image([prompt], self.pipeline.generator(seed))[0]
        duration_ms = int(round((time.perf_counter() - t0) * 1000))
        return image_arr, duration_ms

    def generate(self, prompt: str, seed: int) -> tuple[Any, int]:
        future = self._executor.submit(self._generate_on_mlx_thread, prompt, seed)
        return future.result()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class DemoHandler(BaseHTTPRequestHandler):
    """HTTP handler for the local Jeveration web demo.

    TODO(security): This server is a localhost-only (127.0.0.1) single-user
    local demo tool with no user accounts or persistent storage. Authentication,
    session cookies, and TLS are intentionally omitted; do not expose directly
    to untrusted networks without adding authentication and TLS termination.
    """

    server_version = "JeverationDemo/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    @property
    def model_state(self) -> ModelState:
        return self.server.model_state  # type: ignore[attr-defined]

    @property
    def allowed_origins(self) -> set[str]:
        port = self.server.server_port
        return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def _send_security_headers(self, *, no_store: bool = False) -> None:
        self.send_header("Content-Security-Policy", CSP_HEADER)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if no_store:
            self.send_header("Cache-Control", "no-store")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers(no_store=True)
        self.end_headers()
        self.wfile.write(body)

    def _is_allowed_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is not None:
            return origin in self.allowed_origins
        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site is not None:
            return sec_fetch_site in {"same-origin", "none"}
        return True

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path

        if path == "/api/status":
            state = self.model_state
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": state.status,
                    "weights": state.weights_dir.name,
                    "load_time_ms": state.load_time_ms,
                    "error": state.error,
                },
            )
            return

        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            web_root = WEB_DIR.resolve()
            file_path = (web_root / filename).resolve()
            if not str(file_path).startswith(str(web_root) + "/") or not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self._send_security_headers(no_store=False)
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/generate":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        if not self._is_allowed_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden origin"})
            return

        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected application/json"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body size out of bounds"})
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Payload must be a JSON object"})
            return

        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt must be a string"})
            return

        prompt = prompt.strip()
        if not prompt:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Prompt cannot be empty"})
            return
        if len(prompt) > MAX_PROMPT_LEN:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Prompt must be at most {MAX_PROMPT_LEN} characters"},
            )
            return

        state = self.model_state
        if state.status == "loading":
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Model is still loading"})
            return
        if state.status != "ready" or state.pipeline is None:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Model is unavailable"})
            return

        if not state.infer_lock.acquire(blocking=False):
            self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "Generation already in progress"})
            return

        try:
            seed = secrets.randbits(31)
            image_arr, duration_ms = state.generate(prompt, seed)

            buf = io.BytesIO()
            Image.fromarray(image_arr).save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")

            self._send_json(
                HTTPStatus.OK,
                {
                    "image": f"data:image/png;base64,{encoded}",
                    "seed": seed,
                    "duration_ms": duration_ms,
                },
            )
        except BrokenPipeError:
            logger.info("Client disconnected before response completed")
        except Exception:
            logger.exception("Image generation failed")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Image generation failed"})
        finally:
            state.infer_lock.release()

    def _method_not_allowed(self) -> None:
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET, POST")
        self._send_security_headers(no_store=True)
        self.end_headers()

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_TRACE(self) -> None:  # noqa: N802
        self._method_not_allowed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Jeveration MLX web demo.")
    parser.add_argument("--port", type=int, default=8000, help="Local port to listen on (default: 8000)")
    parser.add_argument(
        "--weights",
        default=str(ROOT / "weights/mlx-int4"),
        help="Path to MLX weights folder (default: weights/mlx-int4)",
    )
    args = parser.parse_args()

    weights_dir = Path(args.weights).resolve()
    if not weights_dir.is_dir() or not (weights_dir / "model.safetensors").is_file():
        logger.error("Weights not found at %s. Run ./setup.sh first.", weights_dir)
        sys.exit(1)

    state = ModelState(weights_dir)
    state.start_loading()

    # Bind strictly to loopback (127.0.0.1)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    server.model_state = state  # type: ignore[attr-defined]

    url = f"http://127.0.0.1:{args.port}"
    logger.info("Jeveration MLX web demo running at %s", url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        server.server_close()
        state.shutdown()


if __name__ == "__main__":
    main()
