#!/usr/bin/env python3
"""Local web server for the Jeveration (MLX) continuous image generation demo."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import itertools
import json
import logging
import re
import secrets
import shutil
import subprocess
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

# The model always renders at this fixed native size; requested output
# dimensions are applied afterwards as a center-crop plus resize (see
# fit_dimensions). AX-WEB-DIM-VALIDATION bounds every request.
NATIVE_SIZE = 512
MIN_DIMENSION = 64
MAX_DIMENSION = 2048

# Selfactor workload used for optional prompt enhancement. Its route comes
# from models.workloads.imagePromptEnhance (.selfactor/model.yaml in this
# repo, or the global Selfactor config); attempts rotate round-robin.
ENHANCE_WORKLOAD = "imagePromptEnhance"
ENHANCE_TIMEOUT_SECONDS = 90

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


def _validate_dimension(payload: dict[str, Any], key: str) -> int:
    if key not in payload:
        return NATIVE_SIZE
    value = payload[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (MIN_DIMENSION <= value <= MAX_DIMENSION)
    ):
        raise ValueError(f"{key} must be an integer between {MIN_DIMENSION} and {MAX_DIMENSION}")
    return value


def validate_dimensions(payload: dict[str, Any]) -> tuple[int, int]:
    """Requested (width, height) from a request payload. AX-WEB-DIM-VALIDATION."""
    return _validate_dimension(payload, "width"), _validate_dimension(payload, "height")


def fit_dimensions(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop `image` to the target aspect ratio, then resize to (width, height)."""
    src_w, src_h = image.size
    target_aspect = width / height
    if src_w / src_h > target_aspect:
        crop_w = max(1, round(src_h * target_aspect))
        left = (src_w - crop_w) // 2
        box = (left, 0, left + crop_w, src_h)
    elif src_w / src_h < target_aspect:
        crop_h = max(1, round(src_w / target_aspect))
        top = (src_h - crop_h) // 2
        box = (0, top, src_w, top + crop_h)
    else:
        box = (0, 0, src_w, src_h)
    fitted = image.crop(box) if box != (0, 0, src_w, src_h) else image
    if fitted.size != (width, height):
        fitted = fitted.resize((width, height), Image.LANCZOS)
    return fitted


def parse_enhance_output(text: str) -> tuple[str | None, tuple[int, int] | None]:
    """Extract (prompt, suggested dimensions) from an enhancer reply.

    Accepts a JSON object {"prompt": ..., "width": ..., "height": ...}
    (optionally fenced or surrounded by prose) or, failing that, plain
    text as the prompt with no suggested dimensions.
    """
    if not text or not text.strip():
        return None, None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None, None
        if not isinstance(data, dict):
            return None, None
        if "prompt" not in data:
            # Vendor JSON envelopes (e.g. claude --output-format json) carry
            # the model's reply text in a wrapper field; unwrap and re-parse.
            for key in ("result", "text", "content", "response"):
                wrapped = data.get(key)
                if isinstance(wrapped, str) and wrapped.strip():
                    return parse_enhance_output(wrapped)
        prompt = data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return None, None
        dims: tuple[int, int] | None = None
        width, height = data.get("width"), data.get("height")
        if (
            isinstance(width, int)
            and not isinstance(width, bool)
            and isinstance(height, int)
            and not isinstance(height, bool)
            and MIN_DIMENSION <= width <= MAX_DIMENSION
            and MIN_DIMENSION <= height <= MAX_DIMENSION
        ):
            dims = (width, height)
        return prompt.strip()[:MAX_PROMPT_LEN], dims
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] in "\"'" and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None, None
    return cleaned[:MAX_PROMPT_LEN], None


def rotate_attempts(attempts: list[Any], start: int) -> list[Any]:
    """Round-robin order: attempts starting at `start` (mod len), then wrapping."""
    if not attempts:
        return []
    offset = start % len(attempts)
    return list(attempts[offset:]) + list(attempts[:offset])


def build_enhance_instruction(prompt: str) -> str:
    return (
        "You are enhancing a prompt for a text-to-image model. Rewrite the user's prompt into a richer, "
        "more detailed image prompt (subject, setting, lighting, style, mood) without changing its core "
        "request. Also choose output dimensions that suit the subject (for example landscape 1280x720 for "
        "scenes, portrait 720x1280 for people, square 1024x1024 when unsure); width and height must be "
        "multiples of 16 between 256 and 2048.\n"
        'Reply with ONLY a JSON object and nothing else: {"prompt": "...", "width": 1280, "height": 720}\n\n'
        f"User prompt: {prompt}"
    )


class EnhanceError(Exception):
    """Prompt enhancement could not be completed; callers fall back to the original prompt."""


_enhance_counter = itertools.count()
_enhance_counter_lock = threading.Lock()


def _next_enhance_start() -> int:
    with _enhance_counter_lock:
        return next(_enhance_counter)


def _run_self_json(args: list[str], *, input_text: str | None = None, timeout: int = 30) -> Any:
    proc = subprocess.run(
        args, cwd=str(ROOT), input=input_text, capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:200]
        raise EnhanceError(f"`self {' '.join(args[1:3])}` failed: {detail}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise EnhanceError("Unexpected output from the Selfactor CLI") from exc


def enhance_prompt(prompt: str) -> dict[str, Any]:
    """Enhance `prompt` via the imagePromptEnhance workload, round-robin over its route.

    Returns {"prompt", "provider", "model", "width", "height"} where
    width/height are the enhancer's suggested dimensions (or None).
    Raises EnhanceError when no attempt succeeds (AX-WEB-ENHANCE-FALLBACK).
    """
    self_bin = shutil.which("self")
    if not self_bin:
        raise EnhanceError("Selfactor CLI (self) not found on PATH")
    instruction = build_enhance_instruction(prompt)
    try:
        route = _run_self_json([self_bin, "model", "route", ENHANCE_WORKLOAD, "--json"])
    except (EnhanceError, subprocess.SubprocessError, OSError) as exc:
        raise EnhanceError(f"Could not resolve workload {ENHANCE_WORKLOAD}") from exc
    if not isinstance(route, dict):
        route = {}
    attempts = route.get("attempts") or route.get("route", {}).get("attempts") or []
    if not attempts:
        raise EnhanceError(f"Workload {ENHANCE_WORKLOAD} has no model route")

    errors: list[str] = []
    for attempt in rotate_attempts(attempts, _next_enhance_start()):
        provider, model = attempt.get("provider"), attempt.get("model")
        label = f"{provider}/{model}"
        if not provider or not model:
            continue
        try:
            built = _run_self_json(
                [self_bin, "model", "attempt", "--provider", provider, "--model", model],
                input_text=instruction,
            )
            argv = built.get("argv") or []
            if not argv:
                errors.append(f"{label}: no argv returned")
                continue
            proc = subprocess.run(
                argv,
                cwd=str(ROOT),
                input=instruction,
                capture_output=True,
                text=True,
                timeout=ENHANCE_TIMEOUT_SECONDS,
            )
        except (EnhanceError, subprocess.SubprocessError, OSError) as exc:
            errors.append(f"{label}: {exc}")
            continue
        if proc.returncode != 0:
            errors.append(f"{label}: exited {proc.returncode}")
            continue
        enhanced, dims = parse_enhance_output(proc.stdout or "")
        if enhanced:
            return {
                "prompt": enhanced,
                "provider": provider,
                "model": model,
                "width": dims[0] if dims else None,
                "height": dims[1] if dims else None,
            }
        errors.append(f"{label}: unparsable output")
    raise EnhanceError(
        f"Prompt enhancement failed on all attempts for {ENHANCE_WORKLOAD} "
        f"({'; '.join(errors[:3]) if errors else 'no usable attempts'})"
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
                    "enhance_workload": ENHANCE_WORKLOAD,
                    "enhance_available": shutil.which("self") is not None,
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
        if path not in ("/api/generate", "/api/enhance"):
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

        if path == "/api/enhance":
            self._handle_enhance(payload, prompt)
            return

        try:
            width, height = validate_dimensions(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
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
            fit_dimensions(Image.fromarray(image_arr), width, height).save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")

            self._send_json(
                HTTPStatus.OK,
                {
                    "image": f"data:image/png;base64,{encoded}",
                    "seed": seed,
                    "duration_ms": duration_ms,
                    "width": width,
                    "height": height,
                },
            )
        except BrokenPipeError:
            logger.info("Client disconnected before response completed")
        except Exception:
            logger.exception("Image generation failed")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Image generation failed"})
        finally:
            state.infer_lock.release()

    def _handle_enhance(self, payload: dict[str, Any], prompt: str) -> None:
        """POST /api/enhance: enhance a prompt via the Selfactor workload.

        Always answers HTTP 200 for a valid prompt: on enhancement failure the
        original prompt is returned with enhanced=false and an error message
        (AX-WEB-ENHANCE-FALLBACK). Effective dimensions follow
        AX-WEB-ENHANCE-PRECEDENCE: user-chosen dimensions win; otherwise the
        enhancer's suggested dimensions apply; otherwise the requested
        dimensions (defaulting to the native size) stand.
        """
        try:
            width, height = validate_dimensions(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        chosen = payload.get("dimensions_chosen") is True
        response: dict[str, Any] = {
            "original_prompt": prompt,
            "width": width,
            "height": height,
            "suggested_width": None,
            "suggested_height": None,
            "dimensions_source": "user" if chosen else "default",
            "provider": None,
            "model": None,
        }
        try:
            result = enhance_prompt(prompt)
        except EnhanceError as exc:
            logger.info("Prompt enhancement unavailable: %s", exc)
            self._send_json(
                HTTPStatus.OK,
                {**response, "prompt": prompt, "enhanced": False, "error": str(exc)},
            )
            return

        suggested = None
        if result.get("width") and result.get("height"):
            suggested = (result["width"], result["height"])
            response["suggested_width"], response["suggested_height"] = suggested
        if suggested and not chosen:
            response["width"], response["height"] = suggested
            response["dimensions_source"] = "model"
        self._send_json(
            HTTPStatus.OK,
            {
                **response,
                "prompt": result["prompt"],
                "enhanced": True,
                "provider": result["provider"],
                "model": result["model"],
            },
        )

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
