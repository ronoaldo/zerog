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
    collect_model_catalog,
    fetch_server_models,
    format_model_catalog,
    normalize_openai_base_url,
    normalize_server_root,
    parse_models_ini,
    resolve_litert_model,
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

        # Passing an alias offline must keep the alias (not invert to section)
        by_alias = resolve_model("google-gemma-4-26b-a4b", "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(by_alias.model_id, "google-gemma-4-26b-a4b")

        # Passing a section name offline prefers its alias when available
        by_section = resolve_model("google/gemma-4-26B-A4B", "http://127.0.0.1:1234/v1", self.ini_path)
        self.assertEqual(by_section.model_id, "google-gemma-4-26b-a4b")

    def test_normalize_urls(self) -> None:
        self.assertEqual(normalize_server_root("http://127.0.0.1:1234/v1/"), "http://127.0.0.1:1234")
        self.assertEqual(normalize_server_root("http://127.0.0.1:1234"), "http://127.0.0.1:1234")
        self.assertEqual(normalize_openai_base_url("http://127.0.0.1:1234"), "http://127.0.0.1:1234/v1")
        self.assertEqual(normalize_openai_base_url("http://127.0.0.1:1234/v1/"), "http://127.0.0.1:1234/v1")

    def test_fetch_server_models_ctx_variants(self) -> None:
        import io
        import json

        payload = {
            "data": [
                {"id": "m1", "status": {"value": "loaded", "args": ["--ctx-size=32768"]}},
                {"id": "m2", "status": {"value": "unloaded", "args": ["-c", "16384"]}},
                {"id": "m3", "context_length": 8192},
                {"id": "m4", "meta": {"n_ctx_train": 65536}},
            ]
        }

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("urllib.request.urlopen", return_value=_Resp(json.dumps(payload).encode("utf-8"))):
            models = fetch_server_models("http://127.0.0.1:1234")
        self.assertEqual([m.ctx_size for m in models], [32768, 16384, 8192, 65536])
        self.assertEqual(models[2].status, "available")

    @patch("zerog.models.fetch_server_models")
    def test_collect_and_format_model_catalog(self, mock_fetch) -> None:
        mock_fetch.return_value = [
            ServerModel(id="google/gemma-4-26B-A4B", status="loaded", ctx_size=102400),
        ]
        catalog = collect_model_catalog(
            backend="openai",
            base_url="http://127.0.0.1:1234",
            models_ini_path=self.ini_path,
            active_model="google-gemma-4-26b-a4b",
            default_model="google-gemma-4-26b-a4b",
        )
        self.assertEqual(len(catalog.entries), 2)
        self.assertEqual(catalog.entries[0].alias_or_section, "google-gemma-4-26b-a4b")
        self.assertTrue(catalog.entries[0].active)
        self.assertEqual(catalog.entries[1].status, "ini-only")
        rendered = format_model_catalog(catalog)
        self.assertIn("ini-only", rendered)
        self.assertIn("102,400", rendered)

        # LiteRT catalog must never call fetch_server_models
        mock_fetch.reset_mock()
        models_dir = Path(self._tmpdir.name) / "litert"
        models_dir.mkdir()
        model_file = models_dir / "gemma4.litertlm"
        model_file.write_bytes(b"x" * 2048)
        litert_cat = collect_model_catalog(
            backend="litert",
            active_model=str(model_file),
            litert_backend="gpu",
            litert_models_dir=models_dir,
        )
        mock_fetch.assert_not_called()
        self.assertEqual(len(litert_cat.entries), 1)
        self.assertEqual(litert_cat.entries[0].status, "local")
        self.assertTrue(litert_cat.entries[0].active)
        self.assertEqual(litert_cat.entries[0].id, "gemma4")

    def test_resolve_litert_model_by_alias_and_path(self) -> None:
        models_dir = Path(self._tmpdir.name) / "litert-cache"
        sub = models_dir / "gemma4-12b"
        sub.mkdir(parents=True)
        model_file = sub / "model.litertlm"
        model_file.write_bytes(b"ok")
        flat_file = models_dir / "custom-e2b.litertlm"
        flat_file.write_bytes(b"ok")

        r_alias = resolve_litert_model("gemma4-12b", models_dir=models_dir)
        self.assertEqual(Path(r_alias.model_id), model_file)

        r_ci = resolve_litert_model("GEMMA4-12B", models_dir=models_dir)
        self.assertEqual(Path(r_ci.model_id), model_file)

        r_flat = resolve_litert_model("custom-e2b", models_dir=models_dir)
        self.assertEqual(Path(r_flat.model_id), flat_file)

        r_path = resolve_litert_model(str(model_file), models_dir=models_dir)
        self.assertEqual(Path(r_path.model_id), model_file)

        r_miss = resolve_litert_model("nonexistent-model", models_dir=models_dir)
        self.assertEqual(r_miss.model_id, "nonexistent-model")

        cat = collect_model_catalog(
            backend="litert",
            active_model="gemma4-12b",
            default_model="gemma4-12b",
            litert_models_dir=models_dir,
        )
        by_id = {e.id: e for e in cat.entries}
        self.assertIn("gemma4-12b", by_id)
        self.assertIn("custom-e2b", by_id)
        self.assertTrue(by_id["gemma4-12b"].active)
        self.assertTrue(by_id["gemma4-12b"].is_default)


if __name__ == "__main__":
    unittest.main()
