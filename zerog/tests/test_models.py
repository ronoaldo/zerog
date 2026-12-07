"""Unit tests for zerog.models."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from zerog.models import (
    DEFAULT_MODEL_ALIAS,
    ServerConnectionError,
    ServerModel,
    parse_models_ini,
    resolve_model,
)

SAMPLE_INI = """
[*]
ctx-size = 102400

[google/gemma-4-26B-A4B]
alias = google-gemma-4-26b-a4b

[unsloth/qwen-3.6-35B]
alias = qwen-3.6-35b
ctx-size = 65536
"""


class TestModels(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ini_path = Path(self._tmpdir.name) / "models.ini"
        self.ini_path.write_text(SAMPLE_INI, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parse_models_ini(self) -> None:
        specs = parse_models_ini(self.ini_path)
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].section, "google/gemma-4-26B-A4B")
        self.assertEqual(specs[0].alias, "google-gemma-4-26b-a4b")
        self.assertEqual(specs[0].ctx_size, 102400)
        self.assertEqual(specs[1].alias, "qwen-3.6-35b")
        self.assertEqual(specs[1].ctx_size, 65536)

    @patch("zerog.models.fetch_server_models")
    def test_resolve_by_alias_and_section(self, mock_fetch) -> None:
        mock_fetch.return_value = [
            ServerModel(id="google/gemma-4-26B-A4B", status="unloaded", ctx_size=102400),
            ServerModel(id="qwen-3.6-35b", status="loaded", ctx_size=65536),
        ]

        r1 = resolve_model("google-gemma-4-26b-a4b", "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(r1.model_id, "google/gemma-4-26B-A4B")
        self.assertEqual(r1.source, "server")
        self.assertEqual(r1.ctx_size, 102400)

        r2 = resolve_model("unsloth/qwen-3.6-35B", "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(r2.model_id, "qwen-3.6-35b")
        self.assertEqual(r2.ctx_size, 65536)

    @patch("zerog.models.fetch_server_models")
    def test_resolve_prefers_loaded_when_omitted(self, mock_fetch) -> None:
        mock_fetch.return_value = [
            ServerModel(id="google/gemma-4-26B-A4B", status="unloaded", ctx_size=102400),
            ServerModel(id="qwen-3.6-35b", status="loaded", ctx_size=65536),
        ]
        resolved = resolve_model(None, "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(resolved.model_id, "qwen-3.6-35b")
        self.assertEqual(resolved.source, "loaded")

    @patch("zerog.models.fetch_server_models")
    def test_resolve_fallback_when_server_offline(self, mock_fetch) -> None:
        mock_fetch.side_effect = ServerConnectionError("offline")
        resolved = resolve_model(None, "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(resolved.model_id, DEFAULT_MODEL_ALIAS)
        self.assertFalse(resolved.server_reachable)


if __name__ == "__main__":
    unittest.main()
