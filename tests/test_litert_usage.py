"""Unit tests for LiteRT usage adapter, SessionUsageTracker, and REPL backend-aware commands."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from zerog.agent_runner import (
    RunOptions,
    SessionUsageTracker,
    _handle_slash_command,
    _switch_model_options,
    build_agent_config,
    effective_compaction_threshold,
)
from zerog.cli import main
from zerog.context import (
    SessionStore,
    aggregate_telemetry,
    format_telemetry_summary,
    load_workspace_instructions,
)
from zerog.litert_usage import (
    LiteRTTurnMetricsRecorder,
    _filter_known_stderr_warnings,
    aggregate_litert_calls,
    compute_litert_usage,
    discover_valid_vulkan_icds,
    wrap_litert_handler_class,
)
from zerog.models import ResolvedModel


class _FakeBenchInfo:
    def __init__(
        self,
        *,
        last_prefill_token_count: int = 0,
        last_prefill_tokens_per_second: float = 0.0,
        last_decode_token_count: int = 0,
        last_decode_tokens_per_second: float = 0.0,
        time_to_first_token_in_second: float = 0.0,
    ) -> None:
        self.last_prefill_token_count = last_prefill_token_count
        self.last_prefill_tokens_per_second = last_prefill_tokens_per_second
        self.last_decode_token_count = last_decode_token_count
        self.last_decode_tokens_per_second = last_decode_tokens_per_second
        self.time_to_first_token_in_second = time_to_first_token_in_second


class _FakeConv:
    def __init__(self, token_count: int, bench: _FakeBenchInfo) -> None:
        self.token_count = token_count
        self._bench = bench

    def get_benchmark_info(self) -> _FakeBenchInfo:
        return self._bench


class _FakeUsage:
    def __init__(
        self,
        prompt: int | None = None,
        cached: int | None = None,
        candidates: int | None = None,
        thoughts: int | None = None,
        total: int | None = None,
    ) -> None:
        self.prompt_token_count = prompt
        self.cached_content_token_count = cached
        self.candidates_token_count = candidates
        self.thoughts_token_count = thoughts
        self.total_token_count = total


class _FakeAgent:
    def __init__(self, conv_id: str = "conv-1", usage: _FakeUsage | None = None) -> None:
        self.conversation_id = conv_id
        self.conversation = types.SimpleNamespace(total_usage=usage)


class TestLiteRTUsage(unittest.TestCase):
    def test_compute_litert_usage_cold_and_cached(self) -> None:
        cold = compute_litert_usage(
            0,
            _FakeBenchInfo(
                last_prefill_token_count=1200,
                last_prefill_tokens_per_second=400.0,
                last_decode_token_count=300,
                last_decode_tokens_per_second=50.0,
                time_to_first_token_in_second=3.0,
            ),
        )
        assert cold is not None
        self.assertEqual(cold.prompt_tokens, 1200)
        self.assertEqual(cold.cached_tokens, 0)
        self.assertEqual(cold.completion_tokens, 300)
        self.assertEqual(cold.total_tokens, 1500)

        warm = compute_litert_usage(
            1500,
            _FakeBenchInfo(
                last_prefill_token_count=200,
                last_prefill_tokens_per_second=500.0,
                last_decode_token_count=100,
                last_decode_tokens_per_second=40.0,
                time_to_first_token_in_second=0.4,
            ),
        )
        assert warm is not None
        self.assertEqual(warm.prompt_tokens, 1700)
        self.assertEqual(warm.cached_tokens, 1500)
        self.assertEqual(warm.completion_tokens, 100)
        self.assertEqual(warm.total_tokens, 1800)

        turn = aggregate_litert_calls([cold, warm])
        assert turn is not None
        self.assertEqual(turn.calls, 2)
        self.assertEqual(turn.total_tokens, 3300)
        # Decode time = 300/50 + 100/40 = 6.0 + 2.5 = 8.5s -> 400/8.5 = 47.06 tok/s
        self.assertAlmostEqual(turn.decode_tps or 0.0, 47.06, places=2)
        self.assertAlmostEqual(turn.ttft_s or 0.0, 1.7, places=3)

    def test_wrap_litert_handler_injects_usage_stream_and_sync(self) -> None:
        class _FakeHandler:
            def __init__(self) -> None:
                self.wfile = io.BytesIO()

            def _stream_response(self, conv, prompt, model_name):
                chunk = {
                    "id": "chatcmpl_42",
                    "object": "chat.completion.chunk",
                    "created": 1000,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _handle_synchronous(self, conv, prompt, model_name):
                body = {
                    "id": "chatcmpl_99",
                    "object": "chat.completion",
                    "created": 1001,
                    "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                }
                self.wfile.write(json.dumps(body).encode("utf-8"))
                self.wfile.flush()

        recorder = LiteRTTurnMetricsRecorder()
        orig_stream, orig_sync = wrap_litert_handler_class(_FakeHandler, recorder=recorder)  # type: ignore[misc]
        try:
            handler = _FakeHandler()
            conv = _FakeConv(
                token_count=500,
                bench=_FakeBenchInfo(
                    last_prefill_token_count=100,
                    last_prefill_tokens_per_second=250.0,
                    last_decode_token_count=50,
                    last_decode_tokens_per_second=25.0,
                    time_to_first_token_in_second=0.4,
                ),
            )
            handler._stream_response(conv, "hi", "model.litertlm")
            stream_out = handler.wfile.getvalue().decode("utf-8")
            self.assertIn('"choices": []', stream_out)
            self.assertIn('"prompt_tokens": 600', stream_out)
            self.assertIn('"cached_tokens": 500', stream_out)
            self.assertIn('"completion_tokens": 50', stream_out)
            self.assertIn('"total_tokens": 650', stream_out)
            self.assertLess(stream_out.index('"usage"'), stream_out.index("data: [DONE]"))

            handler_sync = _FakeHandler()
            handler_sync._handle_synchronous(conv, "hi", "model.litertlm")
            sync_payload = json.loads(handler_sync.wfile.getvalue().decode("utf-8"))
            self.assertEqual(sync_payload["usage"]["prompt_tokens"], 600)
            self.assertEqual(sync_payload["usage"]["completion_tokens"], 50)
            self.assertEqual(sync_payload["usage"]["prompt_tokens_details"]["cached_tokens"], 500)

            summary = recorder.drain()
            assert summary is not None
            self.assertEqual(summary.calls, 2)
            self.assertEqual(summary.decode_tps, 25.0)
        finally:
            _FakeHandler._stream_response = orig_stream
            _FakeHandler._handle_synchronous = orig_sync

    def test_session_usage_tracker_handles_unavailable_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=root / "data")
            opts = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=ResolvedModel(
                    model_id="~/.litert-lm/models/gemma4-26b/model.litertlm",
                    source="litert",
                    ctx_size=65536,
                    server_reachable=True,
                ),
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=False,
                conversation_id=None,
                backend="litert",
                litert_backend="gpu",
            )

            # 1) Turn with no usage reported by backend
            agent_empty = _FakeAgent("conv-litert", usage=None)
            tracker = SessionUsageTracker()
            t1 = tracker.record_turn(agent_empty, 12.5, opts, store)
            self.assertFalse(t1.usage_reported)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _handle_slash_command("/usage", opts, agent_empty, store, tracker=tracker)
            self.assertIn("N/A (not reported by backend)", out.getvalue())
            self.assertIn("compaction=40,960", out.getvalue())

            # 2) Turn with reported usage followed by a counter reset
            agent_full = _FakeAgent("conv-openai", usage=_FakeUsage(1000, 400, 200, 0, 1200))
            tracker2 = SessionUsageTracker()
            t_a = tracker2.record_turn(agent_full, 5.0, opts, store)
            self.assertEqual(t_a.total, 1200)
            self.assertFalse(t_a.reset_detected)

            agent_reset = _FakeAgent("conv-openai", usage=_FakeUsage(300, 0, 50, 0, 350))
            t_b = tracker2.record_turn(agent_reset, 2.0, opts, store)
            self.assertTrue(t_b.reset_detected)
            self.assertEqual(t_b.total, 350)
            self.assertEqual(tracker2.total, 1550)
            self.assertEqual(tracker2.resets, 1)

            # 3) /usage --all summarizes persisted telemetry
            out_all = io.StringIO()
            with contextlib.redirect_stdout(out_all):
                _handle_slash_command("/usage --all", opts, agent_reset, store, tracker=tracker2)
            self.assertIn("Historical summary (by backend / model):", out_all.getvalue())
            self.assertIn("[litert]", out_all.getvalue())

    def test_repl_models_and_status_are_litert_aware(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=root / "data")
            opts = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=ResolvedModel(
                    model_id="~/.litert-lm/models/gemma4-26b/model.litertlm",
                    source="litert",
                    ctx_size=65536,
                    server_reachable=True,
                ),
                workspaces=[ws],
                auto_approve=False,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=False,
                conversation_id=None,
                backend="litert",
                litert_backend="gpu",
            )
            agent = _FakeAgent("conv-abc", usage=None)

            with patch("zerog.models.fetch_server_models") as mock_fetch:
                out_models = io.StringIO()
                with contextlib.redirect_stdout(out_models):
                    _handle_slash_command("/models", opts, agent, store)
                mock_fetch.assert_not_called()
            self.assertIn("litert (gpu)", out_models.getvalue())
            self.assertNotIn("127.0.0.1:1234", out_models.getvalue())

            out_status = io.StringIO()
            with contextlib.redirect_stdout(out_status):
                _handle_slash_command("/status", opts, agent, store)
            self.assertIn("Backend: litert (gpu)", out_status.getvalue())
            self.assertNotIn("Base URL:", out_status.getvalue())
            self.assertEqual(effective_compaction_threshold(opts), 40960)

    def test_build_agent_config_preserves_litert_sdk_compaction_default(self) -> None:
        captured: list[dict] = []

        class _FakeConfig:
            capabilities = None

            def __init__(self, **kwargs):
                captured.append(kwargs)

            def lightweight(self):
                return self

        fake_types = types.SimpleNamespace(CompactionConfig=lambda **kw: kw)
        fake_sdk = types.SimpleNamespace(
            LiteRTAgentConfig=_FakeConfig,
            LocalOpenAIAgentConfig=_FakeConfig,
            types=fake_types,
        )
        fake_google = types.ModuleType("google")
        fake_google.antigravity = fake_sdk

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=Path(tmp) / "data")
            resolved = ResolvedModel(
                model_id="/tmp/model.litertlm",
                source="litert",
                ctx_size=65536,
                server_reachable=True,
            )
            opts_default = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=resolved,
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=False,
                conversation_id=None,
                backend="litert",
            )
            opts_override = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=resolved,
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=32000,
                continue_last=False,
                conversation_id=None,
                backend="litert",
            )
            with (
                patch("zerog.agent_runner.build_policies", return_value=[]),
                patch.dict(sys.modules, {"google": fake_google, "google.antigravity": fake_sdk}),
            ):
                build_agent_config(opts_default, store, interactive=False)
                build_agent_config(opts_override, store, interactive=False)

        self.assertNotIn("compaction_config", captured[0])
        self.assertEqual(captured[1]["compaction_config"], {"token_threshold": 32000})

    def test_vulkan_icd_discovery_and_stderr_warning_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            icd_dir = root / "icd.d"
            lib_dir = root / "lib"
            icd_dir.mkdir()
            lib_dir.mkdir()

            (lib_dir / "libvulkan_radeon.so").write_bytes(b"ok")
            good = icd_dir / "radeon_icd.json"
            good.write_text(json.dumps({"ICD": {"library_path": "libvulkan_radeon.so"}}), encoding="utf-8")
            bad = icd_dir / "broadcom_icd.json"
            bad.write_text(json.dumps({"ICD": {"library_path": "libvulkan_broadcom.so"}}), encoding="utf-8")

            found = discover_valid_vulkan_icds(icd_dirs=(icd_dir,), lib_dirs=(lib_dir,))
            self.assertEqual(found, [good])

        # Real stderr lines survive, known harmless lines are filtered.
        import os

        capture_r, capture_w = os.pipe()
        orig_fd2 = os.dup(2)
        os.dup2(capture_w, 2)
        os.close(capture_w)
        try:
            with _filter_known_stderr_warnings():
                os.write(2, b"Warning: libvulkan_broadcom.so: cannot open shared object file: No such file or directory\n")
                os.write(2, b"Warning: maxDynamicUniformBuffersPerPipelineLayout artificially reduced from 500000 to 16\n")
                os.write(2, b"CRITICAL: real error message\n")
        finally:
            os.dup2(orig_fd2, 2)
            os.close(orig_fd2)
        output = os.read(capture_r, 4096).decode("utf-8")
        os.close(capture_r)
        self.assertNotIn("libvulkan_broadcom", output)
        self.assertNotIn("maxDynamicUniformBuffersPerPipelineLayout", output)
        self.assertIn("CRITICAL: real error message", output)

    def test_identity_instructions_stats_cli_and_model_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            litert_text = load_workspace_instructions([ws], backend="litert")
            self.assertIn("zerog", litert_text)
            self.assertIn("LiteRT-LM", litert_text)
            self.assertNotIn("llama.cpp", litert_text)

            store = SessionStore(data_dir=root / "data")
            store.append_telemetry(
                conversation_id="c1",
                model="/home/user/.litert-lm/models/gemma4-e2b/model.litertlm",
                workspace=ws,
                duration_s=5.0,
                prompt_tokens=1000,
                cached_tokens=200,
                candidates_tokens=100,
                thoughts_tokens=0,
                total_tokens=1100,
                session_total_tokens=1100,
                backend="litert",
                prefill_tps=500.0,
                decode_tps=80.0,
                ttft_s=1.6,
                llm_calls=1,
            )
            store.append_telemetry(
                conversation_id="c2",
                model="gemma4-e2b",
                workspace=ws,
                duration_s=4.0,
                prompt_tokens=500,
                cached_tokens=300,
                candidates_tokens=80,
                thoughts_tokens=0,
                total_tokens=580,
                session_total_tokens=580,
                backend="litert",
                prefill_tps=400.0,
                decode_tps=60.0,
                ttft_s=0.5,
                llm_calls=1,
            )
            recs = store.load_telemetry()
            summary = aggregate_telemetry(recs, backend="litert")
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["model"], "gemma4-e2b")
            self.assertEqual(summary[0]["turns"], 2)
            text = "\n".join(format_telemetry_summary(recs))
            self.assertIn("prefill=", text)
            self.assertIn("decode=", text)
            self.assertIn("TTFT=", text)

            with patch.dict("os.environ", {"ZEROG_DATA_DIR": str(root / "data")}):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = main(["stats", "--backend", "litert", "--json"])
                self.assertEqual(rc, 0)
                parsed = json.loads(out.getvalue())
                self.assertEqual(parsed[0]["model"], "gemma4-e2b")

            # Test /model switching on LiteRT
            model_file = root / "model.litertlm"
            model_file.write_bytes(b"ok")
            opts = RunOptions(
                base_url="http://127.0.0.1:1234/v1",
                resolved_model=ResolvedModel(
                    model_id="/old.litertlm",
                    source="litert",
                    ctx_size=65536,
                    server_reachable=True,
                ),
                workspaces=[ws],
                auto_approve=True,
                show_thoughts=False,
                compaction_threshold=None,
                continue_last=True,
                conversation_id="old-conv",
                backend="litert",
            )
            switched, msg = _switch_model_options(opts, str(model_file))
            assert switched is not None
            self.assertIsNone(switched.conversation_id)
            self.assertFalse(switched.continue_last)
            self.assertIn("Switched model", msg)

            missing, err_msg = _switch_model_options(opts, "does-not-exist-xyz")
            self.assertIsNone(missing)
            self.assertIn("not found", err_msg)


if __name__ == "__main__":
    unittest.main()
