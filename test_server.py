#!/usr/bin/env python3
"""Tests for server.py dimension handling and Selfactor prompt enhancement.

Run with the project interpreter: .venv/bin/python test_server.py
(System python3 re-execs into .venv when PIL is unavailable.)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import PIL  # noqa: F401
except ImportError:  # pragma: no cover - interpreter bootstrap
    for _parent in Path(__file__).resolve().parents:
        _venv_python = _parent / ".venv" / "bin" / "python"
        if _venv_python.is_file():
            os.execv(str(_venv_python), [str(_venv_python), __file__, *sys.argv[1:]])
    raise

import io
import itertools
import json
import subprocess
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import numpy as np
from PIL import Image

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "server.py").is_file())
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


class ValidateDimensionsTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(server.validate_dimensions({}), (512, 512))

    def test_valid(self):
        self.assertEqual(server.validate_dimensions({"width": 1280, "height": 720}), (1280, 720))

    def test_boundaries(self):
        self.assertEqual(server.validate_dimensions({"width": 64, "height": 2048}), (64, 2048))

    def test_single_dimension_defaults_other(self):
        self.assertEqual(server.validate_dimensions({"width": 1024}), (1024, 512))

    def test_rejects_out_of_range(self):
        for payload in ({"width": 63}, {"height": 2049}, {"width": 0}, {"height": -5}):
            with self.assertRaises(ValueError, msg=str(payload)):
                server.validate_dimensions(payload)

    def test_rejects_non_integer(self):
        for payload in ({"width": "1280"}, {"height": 12.5}, {"width": True}, {"height": None}):
            with self.assertRaises(ValueError, msg=str(payload)):
                server.validate_dimensions(payload)


class FitDimensionsTests(unittest.TestCase):
    def setUp(self):
        self.square = Image.fromarray(np.zeros((512, 512, 3), dtype=np.uint8))

    def test_exact_sizes(self):
        for w, h in ((512, 512), (1280, 720), (720, 1280), (64, 64), (2048, 1024)):
            with self.subTest(w=w, h=h):
                self.assertEqual(server.fit_dimensions(self.square, w, h).size, (w, h))


class ParseEnhanceOutputTests(unittest.TestCase):
    def test_json_with_dimensions(self):
        text = '{"prompt": "a red barn at dusk", "width": 1280, "height": 720}'
        self.assertEqual(server.parse_enhance_output(text), ("a red barn at dusk", (1280, 720)))

    def test_fenced_json(self):
        text = '```json\n{"prompt": "misty forest", "width": 720, "height": 1280}\n```'
        self.assertEqual(server.parse_enhance_output(text), ("misty forest", (720, 1280)))

    def test_json_without_dimensions(self):
        self.assertEqual(
            server.parse_enhance_output('{"prompt": "quiet lake"}'),
            ("quiet lake", None),
        )

    def test_invalid_dimensions_dropped_prompt_kept(self):
        for text in (
            '{"prompt": "x", "width": 99999, "height": 720}',
            '{"prompt": "x", "width": "1280", "height": 720}',
            '{"prompt": "x", "width": 1280}',
        ):
            with self.subTest(text=text):
                self.assertEqual(server.parse_enhance_output(text), ("x", None))

    def test_json_missing_prompt_fails(self):
        self.assertEqual(server.parse_enhance_output('{"width": 1280, "height": 720}'), (None, None))

    def test_claude_envelope_result_unwrapped(self):
        inner = '{"prompt": "misty harbor", "width": 1024, "height": 768}'
        envelope = json.dumps({"result": inner, "session_id": "abc", "duration_api_ms": 10})
        self.assertEqual(server.parse_enhance_output(envelope), ("misty harbor", (1024, 768)))

    def test_plain_text_fallback(self):
        self.assertEqual(
            server.parse_enhance_output("  a lighthouse in fog  "),
            ("a lighthouse in fog", None),
        )

    def test_empty_fails(self):
        self.assertEqual(server.parse_enhance_output("   "), (None, None))
        self.assertEqual(server.parse_enhance_output(""), (None, None))

    def test_long_prompt_truncated(self):
        prompt, dims = server.parse_enhance_output("a" * 5000)
        self.assertIsNone(dims)
        self.assertEqual(len(prompt), server.MAX_PROMPT_LEN)


class RotateAttemptsTests(unittest.TestCase):
    def test_rotation(self):
        attempts = ["a", "b", "c"]
        self.assertEqual(server.rotate_attempts(attempts, 0), ["a", "b", "c"])
        self.assertEqual(server.rotate_attempts(attempts, 1), ["b", "c", "a"])
        self.assertEqual(server.rotate_attempts(attempts, 4), ["b", "c", "a"])
        self.assertEqual(server.rotate_attempts([], 3), [])


class EnhancePromptTests(unittest.TestCase):
    ROUTE = {
        "attempts": [
            {"provider": "codex", "model": "gpt-terra"},
            {"provider": "claude", "model": "claude-sonnet"},
            {"provider": "muse", "model": "muse-ember"},
        ]
    }

    def setUp(self):
        server._enhance_counter = itertools.count()
        self.attempt_providers = []
        self.vendor_inputs = []

    def _fake_run(self, vendor_stdout, vendor_rc=0):
        def fake_run(args, **kwargs):
            if args[1:3] == ["model", "route"]:
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(self.ROUTE), stderr="")
            if args[1:3] == ["model", "attempt"]:
                self.attempt_providers.append(args[args.index("--provider") + 1])
                return subprocess.CompletedProcess(
                    args, 0, stdout=json.dumps({"argv": ["fake-vendor", "run"]}), stderr=""
                )
            self.vendor_inputs.append(kwargs.get("input"))
            if not kwargs.get("input"):
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="No prompt provided via stdin.")
            return subprocess.CompletedProcess(args, vendor_rc, stdout=vendor_stdout, stderr="boom")

        return fake_run

    def test_success_returns_model_and_dimensions(self):
        stdout = '{"prompt": "enhanced barn", "width": 1280, "height": 720}'
        with mock.patch.object(server.subprocess, "run", self._fake_run(stdout)):
            result = server.enhance_prompt("a barn")
        self.assertEqual(result["prompt"], "enhanced barn")
        self.assertEqual((result["width"], result["height"]), (1280, 720))
        self.assertEqual(result["provider"], "codex")
        self.assertEqual(result["model"], "gpt-terra")
        self.assertTrue(self.vendor_inputs and "a barn" in (self.vendor_inputs[0] or ""))

    def test_round_robin_rotates_start(self):
        stdout = '{"prompt": "enhanced"}'
        with mock.patch.object(server.subprocess, "run", self._fake_run(stdout)):
            for _ in range(3):
                server.enhance_prompt("a barn")
        self.assertEqual(self.attempt_providers, ["codex", "claude", "muse"])

    def test_missing_self_cli(self):
        with mock.patch.object(server.shutil, "which", return_value=None):
            with self.assertRaises(server.EnhanceError):
                server.enhance_prompt("a barn")

    def test_all_attempts_fail(self):
        with mock.patch.object(server.subprocess, "run", self._fake_run("", vendor_rc=1)):
            with self.assertRaises(server.EnhanceError):
                server.enhance_prompt("a barn")


class StubState:
    def __init__(self):
        self.status = "ready"
        self.weights_dir = ROOT / "weights" / "mlx-int4"
        self.load_time_ms = 1
        self.error = None
        self.pipeline = object()
        self.infer_lock = threading.Lock()

    def generate(self, prompt, seed):
        return np.zeros((512, 512, 3), dtype=np.uint8), 7


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.DemoHandler)
        cls.httpd.model_state = StubState()
        cls.port = cls.httpd.server_port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())

    def test_generate_exact_dimensions(self):
        status, data = self._post("/api/generate", {"prompt": "a barn", "width": 320, "height": 240})
        self.assertEqual(status, 200)
        self.assertEqual((data["width"], data["height"]), (320, 240))
        image = Image.open(io.BytesIO(__import__("base64").b64decode(data["image"].split(",", 1)[1])))
        self.assertEqual(image.size, (320, 240))

    def test_generate_default_dimensions(self):
        status, data = self._post("/api/generate", {"prompt": "a barn"})
        self.assertEqual(status, 200)
        self.assertEqual((data["width"], data["height"]), (512, 512))

    def test_generate_invalid_dimensions(self):
        status, data = self._post("/api/generate", {"prompt": "a barn", "width": 63, "height": 512})
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_enhance_success(self):
        fake = {
            "prompt": "enhanced barn",
            "provider": "muse",
            "model": "muse-ember",
            "width": 1024,
            "height": 768,
        }
        with mock.patch.object(server, "enhance_prompt", return_value=fake):
            status, data = self._post("/api/enhance", {"prompt": "a barn"})
        self.assertEqual(status, 200)
        self.assertTrue(data["enhanced"])
        self.assertEqual(data["prompt"], "enhanced barn")
        self.assertEqual(data["provider"], "muse")
        self.assertEqual((data["suggested_width"], data["suggested_height"]), (1024, 768))

    def test_enhance_precedence_model_when_untouched(self):
        fake = {"prompt": "e", "provider": "muse", "model": "muse-ember", "width": 1024, "height": 768}
        with mock.patch.object(server, "enhance_prompt", return_value=fake):
            status, data = self._post(
                "/api/enhance", {"prompt": "a barn", "width": 512, "height": 512, "dimensions_chosen": False}
            )
        self.assertEqual(status, 200)
        self.assertEqual((data["width"], data["height"]), (1024, 768))
        self.assertEqual(data["dimensions_source"], "model")

    def test_enhance_precedence_user_wins_when_chosen(self):
        fake = {"prompt": "e", "provider": "muse", "model": "muse-ember", "width": 1024, "height": 768}
        with mock.patch.object(server, "enhance_prompt", return_value=fake):
            status, data = self._post(
                "/api/enhance", {"prompt": "a barn", "width": 800, "height": 600, "dimensions_chosen": True}
            )
        self.assertEqual(status, 200)
        self.assertEqual((data["width"], data["height"]), (800, 600))
        self.assertEqual(data["dimensions_source"], "user")

    def test_enhance_no_suggestion_uses_default(self):
        fake = {"prompt": "e", "provider": "muse", "model": "muse-ember", "width": None, "height": None}
        with mock.patch.object(server, "enhance_prompt", return_value=fake):
            status, data = self._post(
                "/api/enhance", {"prompt": "a barn", "width": 512, "height": 512, "dimensions_chosen": False}
            )
        self.assertEqual(status, 200)
        self.assertEqual((data["width"], data["height"]), (512, 512))
        self.assertEqual(data["dimensions_source"], "default")

    def test_enhance_fallback_on_failure(self):
        with mock.patch.object(server, "enhance_prompt", side_effect=server.EnhanceError("no cli")):
            status, data = self._post("/api/enhance", {"prompt": "a barn"})
        self.assertEqual(status, 200)
        self.assertFalse(data["enhanced"])
        self.assertEqual(data["prompt"], "a barn")
        self.assertIn("error", data)

    def test_enhance_rejects_empty_prompt(self):
        status, data = self._post("/api/enhance", {"prompt": "  "})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        import py_compile

        py_compile.compile(str(ROOT / "server.py"), doraise=True)
        print("smoke ok")
    else:
        unittest.main(verbosity=2)
