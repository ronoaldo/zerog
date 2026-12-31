"""Unit and integration tests for zerog slim Web UI."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from enum import Enum
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from zerog.agent_runner import RunOptions
from zerog.cli import build_parser, main
from zerog.config import ZerogConfig
from zerog.context import SessionStore
from zerog.models import ResolvedModel
from zerog.web import ZerogWebServer, find_web_ui_dir
from zerog.web_runtime import (
    WebApprover,
    WebSessionManager,
    extract_title_and_preview,
    serialize_history_steps,
)


class _FakeEnum(Enum):
    USER = "USER"
    MODEL = "MODEL"
    SYSTEM = "SYSTEM"
    TEXT_RESPONSE = "TEXT_RESPONSE"
    THINKING = "THINKING"
    TOOL_CALL = "TOOL_CALL"
    COMPACTION = "COMPACTION"
    FINISH = "FINISH"
    SYSTEM_MESSAGE = "SYSTEM_MESSAGE"
    DONE = "DONE"


@dataclass
class _FakeToolCallObj:
    name: str
    args: dict
    id: str = "tc-1"


@dataclass
class _FakeStep:
    type: _FakeEnum
    source: _FakeEnum
    content: str = ""
    thinking: str = ""
    tool_calls: list | None = None
    error: str = ""
    status: _FakeEnum = _FakeEnum.DONE
    is_complete_response: bool = False


class Thought:
    def __init__(self, text: str) -> None:
        self.text = text


class Text:
    def __init__(self, text: str) -> None:
        self.text = text


class ToolCall:
    def __init__(self, id: str, name: str, args: dict) -> None:
        self.id = id
        self.name = name
        self.args = args


class ToolResult:
    def __init__(self, id: str, name: str, result: object, error: str | None = None) -> None:
        self.id = id
        self.name = name
        self.result = result
        self.error = error


class _FakeUsage:
    def __init__(self, prompt: int, cached: int, cand: int, thoughts: int) -> None:
        self.prompt_token_count = prompt
        self.cached_content_token_count = cached
        self.candidates_token_count = cand
        self.thoughts_token_count = thoughts
        self.total_token_count = prompt + cand + thoughts


class _FakeResponse:
    def __init__(self, chunks: list, on_cancel=None) -> None:
        self._chunks = chunks
        self._on_cancel = on_cancel
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True
        if self._on_cancel:
            self._on_cancel()

    @property
    def chunks(self):
        async def _gen():
            for ch in self._chunks:
                yield ch
                await asyncio.sleep(0)

        return _gen()


class _FakeConversation:
    def __init__(self, history: list, usage: _FakeUsage | None = None) -> None:
        self.history = history
        self.total_usage = usage


class _FakeAgentCM:
    def __init__(self, agent: "_FakeAgent") -> None:
        self._agent = agent

    async def __aenter__(self) -> "_FakeAgent":
        return self._agent

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


class _FakeAgent:
    def __init__(
        self,
        conversation_id: str = "conv-fake-1",
        history: list | None = None,
        chunks: list | None = None,
        usage: _FakeUsage | None = None,
        approver: WebApprover | None = None,
    ) -> None:
        self.conversation_id = conversation_id
        self.conversation = _FakeConversation(history or [], usage=usage)
        self._chunks = chunks or [Thought("thinking..."), Text("Hello "), Text("world!")]
        self._approver = approver
        self.last_response: _FakeResponse | None = None
        self.last_payload = None

    async def chat(self, payload):
        self.last_payload = payload
        if self._approver is not None:
            allowed = await self._approver(ToolCall("tc-a", "run_command", {"cmd": "ls"}))
            text = "approved" if allowed else "denied"
            resp = _FakeResponse([Text(text)])
        else:
            resp = _FakeResponse(self._chunks)
        self.last_response = resp
        return resp


def _make_options(ws: Path, *, conversation_id: str | None = None, auto_approve: bool = False) -> RunOptions:
    return RunOptions(
        base_url="http://127.0.0.1:1234/v1",
        resolved_model=ResolvedModel(
            model_id="google-gemma-4-26b-a4b",
            source="server",
            ctx_size=65536,
            server_reachable=True,
        ),
        workspaces=[ws],
        auto_approve=auto_approve,
        show_thoughts=True,
        compaction_threshold=None,
        continue_last=False,
        conversation_id=conversation_id,
    )


class TestSessionThreads(unittest.TestCase):
    def test_list_threads_aggregates_sources_filters_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws1 = root / "ws1"
            ws2 = root / "ws2"
            ws1.mkdir()
            ws2.mkdir()
            store = SessionStore(data_dir=root / "data")
            store.ensure_dirs()

            # UUID file inside save_dir without telemetry
            uuid_id = "12345678-1234-5678-1234-567812345678"
            (store.save_dir / f"{uuid_id}.bin").write_bytes(b"data")

            # last_sessions entry without telemetry
            store.set_last_conversation_id(ws2, "conv-ws2-only")

            # Telemetry for conv-1 in ws1
            store.append_telemetry(
                conversation_id="conv-1",
                model="google-gemma-4-26b-a4b",
                workspace=ws1,
                duration_s=2.0,
                prompt_tokens=100,
                cached_tokens=60,
                candidates_tokens=40,
                thoughts_tokens=10,
                total_tokens=150,
                session_total_tokens=150,
                decode_tps=40.0,
            )
            store.update_thread_metadata("conv-1", title="Auto title", workspace=ws1)
            store.update_thread_metadata("conv-1", title="Should not overwrite", preserve_existing_title=True)

            threads = store.list_threads()
            ids = {t.conversation_id for t in threads}
            self.assertEqual(ids, {"conv-1", "conv-ws2-only", uuid_id})

            conv1 = next(t for t in threads if t.conversation_id == "conv-1")
            self.assertEqual(conv1.title, "Auto title")
            self.assertEqual(conv1.turns, 1)
            self.assertEqual(conv1.cache_hit_pct, 60.0)
            self.assertEqual(conv1.decode_tps, 40.0)

            store.update_thread_metadata("conv-1", custom_title="Custom Name")
            self.assertEqual(store.list_threads(query="custom")[0].title, "Custom Name")
            self.assertEqual(len(store.list_threads(workspace=ws2)), 1)

            store.update_thread_metadata("conv-1", clear_custom_title=True)
            conv1_reset = next(t for t in store.list_threads() if t.conversation_id == "conv-1")
            self.assertEqual(conv1_reset.title, "Auto title")


class TestWebApprover(unittest.IsolatedAsyncioTestCase):
    async def test_allow_always_deny_and_invalid(self) -> None:
        events: list[tuple[str, dict]] = []
        approver = WebApprover(timeout_s=5.0)
        approver.set_emitter(lambda name, data: events.append((name, data)))

        # 1) allow once
        task = asyncio.create_task(approver(ToolCall("1", "run_command", {"cmd": "echo hi"})))
        await asyncio.sleep(0)
        pending = approver.pending_list()
        self.assertEqual(len(pending), 1)
        self.assertTrue(approver.resolve(pending[0]["id"], "allow"))
        self.assertTrue(await task)

        # 2) always remembers tool
        task2 = asyncio.create_task(approver(ToolCall("2", "run_command", {"cmd": "pwd"})))
        await asyncio.sleep(0)
        pending2 = approver.pending_list()
        self.assertTrue(approver.resolve(pending2[0]["id"], "always"))
        self.assertTrue(await task2)

        # Subsequent call auto-allows without creating pending request
        self.assertTrue(await approver(ToolCall("3", "run_command", {"cmd": "whoami"})))
        self.assertEqual(approver.pending_list(), [])

        # 3) deny
        task3 = asyncio.create_task(approver(ToolCall("4", "edit_file", {"path": "a.py"})))
        await asyncio.sleep(0)
        pending3 = approver.pending_list()
        self.assertTrue(approver.resolve(pending3[0]["id"], "deny"))
        self.assertFalse(await task3)

        with self.assertRaises(ValueError):
            approver.resolve("missing", "maybe")

        # 4) timeout auto-denies
        short_approver = WebApprover(timeout_s=0.02)
        self.assertFalse(await short_approver(ToolCall("5", "create_file", {})))


class TestSerializeHistorySteps(unittest.TestCase):
    def test_serializes_steps_and_extracts_title(self) -> None:
        steps = [
            _FakeStep(type=_FakeEnum.SYSTEM_MESSAGE, source=_FakeEnum.SYSTEM, content="hidden"),
            _FakeStep(type=_FakeEnum.TEXT_RESPONSE, source=_FakeEnum.USER, content="Fix   the parser bug"),
            _FakeStep(type=_FakeEnum.THINKING, source=_FakeEnum.MODEL, thinking="Checking lines."),
            _FakeStep(
                type=_FakeEnum.TOOL_CALL,
                source=_FakeEnum.MODEL,
                content="line 1",
                tool_calls=[_FakeToolCallObj(name="view_file", args={"path": "a.py"}, id="t1")],
            ),
            _FakeStep(
                type=_FakeEnum.TEXT_RESPONSE,
                source=_FakeEnum.MODEL,
                content="Done fixing.",
                is_complete_response=True,
            ),
            _FakeStep(type=_FakeEnum.COMPACTION, source=_FakeEnum.SYSTEM, content="Compacted."),
        ]
        msgs = serialize_history_steps(steps)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "system"])
        self.assertEqual(msgs[1]["thoughts"], "Checking lines.")
        self.assertEqual(msgs[1]["tool_calls"][0]["name"], "view_file")
        self.assertEqual(msgs[1]["content"], "Done fixing.")
        self.assertEqual([p["type"] for p in msgs[1]["parts"]], ["thought", "tool", "text"])
        title, preview = extract_title_and_preview(msgs)
        self.assertEqual(title, "Fix the parser bug")
        self.assertEqual(preview, "Done fixing.")

    def test_preserves_thought_text_tool_text_order(self) -> None:
        steps = [
            _FakeStep(type=_FakeEnum.TEXT_RESPONSE, source=_FakeEnum.USER, content="Create an image"),
            _FakeStep(type=_FakeEnum.THINKING, source=_FakeEnum.MODEL, thinking="Planning prompt."),
            _FakeStep(type=_FakeEnum.TEXT_RESPONSE, source=_FakeEnum.MODEL, content="Generating image now."),
            _FakeStep(
                type=_FakeEnum.TOOL_CALL,
                source=_FakeEnum.MODEL,
                content="ok",
                tool_calls=[_FakeToolCallObj(name="generate_image", args={"prompt": "wizard"}, id="img-1")],
            ),
            _FakeStep(
                type=_FakeEnum.TEXT_RESPONSE,
                source=_FakeEnum.MODEL,
                content="Image saved to assets/generated/wizard.png",
                is_complete_response=True,
            ),
        ]
        msgs = serialize_history_steps(steps)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        parts = msgs[1]["parts"]
        self.assertEqual([p["type"] for p in parts], ["thought", "text", "tool", "text"])
        self.assertEqual(parts[1]["text"], "Generating image now.")
        self.assertEqual(parts[2]["name"], "generate_image")
        self.assertEqual(parts[3]["text"], "Image saved to assets/generated/wizard.png")


class TestWebSessionManager(unittest.TestCase):
    def test_stream_chat_history_rename_and_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=root / "data")
            opts = _make_options(ws)
            fake_usage = _FakeUsage(prompt=120, cached=80, cand=30, thoughts=10)
            history = [
                _FakeStep(type=_FakeEnum.TEXT_RESPONSE, source=_FakeEnum.USER, content="Explain zerog"),
                _FakeStep(type=_FakeEnum.TEXT_RESPONSE, source=_FakeEnum.MODEL, content="A local agent.", is_complete_response=True),
            ]
            captured: dict = {}

            def _config_builder(o, s, *, interactive, approver=None):
                captured["approver"] = approver
                return {"model": o.resolved_model.model_id}

            def _agent_factory(cfg):
                agent = _FakeAgent(
                    conversation_id="conv-web-1",
                    history=history,
                    chunks=[
                        Thought("step 1"),
                        ToolCall("tc-1", "view_file", {"path": "README.md"}),
                        ToolResult("tc-1", "view_file", "ok"),
                        Text("Hello "),
                        Text("Web"),
                    ],
                    usage=fake_usage,
                )
                captured["agent"] = agent
                return _FakeAgentCM(agent)

            mgr = WebSessionManager(
                opts,
                store,
                agent_factory=_agent_factory,
                config_builder=_config_builder,
            )
            mgr.start()
            try:
                events: list[tuple[str, dict]] = []
                mgr.stream_chat("Explain zerog", [], lambda n, d: events.append((n, d)))
                names = [n for n, _ in events]
                self.assertIn("meta", names)
                self.assertIn("thought", names)
                self.assertIn("tool_call", names)
                self.assertIn("tool_result", names)
                self.assertIn("text", names)
                self.assertIn("turn_usage", names)
                self.assertEqual(names[-1], "done")

                # Telemetry and title persisted
                detail = mgr.get_thread_detail("conv-web-1", activate=True)
                self.assertEqual(detail["thread"]["title"], "Explain zerog")
                self.assertEqual(len(detail["messages"]), 2)
                self.assertEqual(len(detail["telemetry"]), 1)

                renamed = mgr.rename_thread("conv-web-1", "Zerog Overview")
                self.assertEqual(renamed["title"], "Zerog Overview")
            finally:
                mgr.close()

    def test_inline_approval_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            store = SessionStore(data_dir=root / "data")
            opts = _make_options(ws)
            holder: dict = {}

            def _config_builder(o, s, *, interactive, approver=None):
                holder["approver"] = approver
                return {}

            def _agent_factory(cfg):
                return _FakeAgentCM(
                    _FakeAgent(conversation_id="conv-app", approver=holder["approver"])
                )

            mgr = WebSessionManager(
                opts,
                store,
                agent_factory=_agent_factory,
                config_builder=_config_builder,
            )
            mgr.start()
            try:
                events: list[tuple[str, dict]] = []
                ready = threading.Event()
                approval_id: list[str] = []

                def _emit(name: str, data: dict) -> None:
                    events.append((name, data))
                    if name == "approval_request":
                        approval_id.append(data["id"])
                        ready.set()

                t = threading.Thread(target=lambda: mgr.stream_chat("run ls", [], _emit))
                t.start()
                self.assertTrue(ready.wait(timeout=3.0))
                self.assertTrue(mgr.resolve_approval(approval_id[0], "allow"))
                t.join(timeout=3.0)
                text_out = "".join(d["delta"] for n, d in events if n == "text")
                self.assertEqual(text_out, "approved")
            finally:
                mgr.close()


class TestWebHttpServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ws = self.root / "ws"
        self.ws.mkdir()
        self.sample_img = self.ws / "sample.png"
        self.sample_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        self.outside_file = self.root / "secret.txt"
        self.outside_file.write_text("secret", encoding="utf-8")

        self.store = SessionStore(data_dir=self.root / "data")
        self.store.append_telemetry(
            conversation_id="conv-1",
            model="google-gemma-4-26b-a4b",
            workspace=self.ws,
            duration_s=1.5,
            prompt_tokens=200,
            cached_tokens=100,
            candidates_tokens=50,
            thoughts_tokens=5,
            total_tokens=255,
            session_total_tokens=255,
        )

        self.manager = WebSessionManager(
            _make_options(self.ws),
            self.store,
            config_builder=lambda o, s, *, interactive, approver=None: {},
            agent_factory=lambda cfg: _FakeAgentCM(_FakeAgent(conversation_id="conv-1")),
        )
        self.manager.start()
        self.cfg = ZerogConfig(path=self.root / "config.toml", exists=False)

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def _start_server(self, *, token: str | None = None):
        server = ZerogWebServer(
            ("127.0.0.1", 0),
            manager=self.manager,
            config=self.cfg,
            token=token,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        return server, thread, port

    def _request(self, port: int, method: str, path: str, *, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        req_headers = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = dict(resp.getheaders())
        conn.close()
        return resp.status, resp_headers, data

    def test_static_assets_csp_and_no_inline_styles(self) -> None:
        # Also verify index.html has no inline styles or scripts directly
        index_html = (find_web_ui_dir() / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("style=", index_html.lower())
        self.assertNotIn("<style", index_html.lower())

        server, thread, port = self._start_server()
        try:
            st, hdrs, body = self._request(port, "GET", "/")
            self.assertEqual(st, 200)
            self.assertIn("style-src 'self'", hdrs.get("Content-Security-Policy", ""))
            self.assertEqual(hdrs.get("X-Content-Type-Options"), "nosniff")
            self.assertIn(b"zerog", body)

            for static_path in (
                "/static/styles.css",
                "/static/app.js",
                "/static/markdown.js",
                "/static/brand/zerog-mark.svg",
            ):
                s_st, _, _ = self._request(port, "GET", static_path)
                self.assertEqual(s_st, 200, f"Expected 200 for {static_path}")

            bad_st, _, _ = self._request(port, "GET", "/static/../web.py")
            self.assertEqual(bad_st, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_rest_api_sse_and_security_guards(self) -> None:
        server, thread, port = self._start_server()
        try:
            st, _, data = self._request(port, "GET", "/api/health")
            self.assertEqual(st, 200)
            self.assertTrue(json.loads(data)["ok"])

            st, _, data = self._request(port, "GET", "/api/stats")
            self.assertEqual(st, 200)
            stats = json.loads(data)
            self.assertEqual(stats["totals"]["turns"], 1)
            self.assertEqual(stats["totals"]["cache_hit_pct"], 50.0)

            st, _, data = self._request(port, "GET", "/api/threads")
            self.assertEqual(st, 200)
            self.assertEqual(len(json.loads(data)["threads"]), 1)

            st, _, data = self._request(port, "PATCH", "/api/threads/conv-1", body={"title": "Renamed"})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(data)["thread"]["title"], "Renamed")

            # Media guard allows workspace file and blocks outside file
            st, _, _ = self._request(port, "GET", f"/api/media?path={self.sample_img}")
            self.assertEqual(st, 200)
            st, _, _ = self._request(port, "GET", f"/api/media?path={self.outside_file}")
            self.assertEqual(st, 403)

            # Attachment upload validation
            b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nok").decode("ascii")
            st, _, data = self._request(
                port,
                "POST",
                "/api/attachments",
                body={"filename": "shot.png", "content_base64": b64},
            )
            self.assertEqual(st, 201)
            self.assertTrue(Path(json.loads(data)["path"]).is_file())

            st, _, _ = self._request(
                port,
                "POST",
                "/api/attachments",
                body={"filename": "bad.exe", "content_base64": b64},
            )
            self.assertEqual(st, 400)

            # Cross-origin POST and bad Host rejected
            st, _, _ = self._request(
                port,
                "POST",
                "/api/threads",
                body={},
                headers={"Origin": "http://evil.example"},
            )
            self.assertEqual(st, 403)

            st, _, _ = self._request(
                port,
                "GET",
                "/api/health",
                headers={"Host": "evil.example"},
            )
            self.assertEqual(st, 403)

            # SSE chat streaming
            st, hdrs, sse_body = self._request(port, "POST", "/api/chat", body={"prompt": "hi"})
            self.assertEqual(st, 200)
            self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
            sse_text = sse_body.decode("utf-8")
            self.assertIn("event: text", sse_text)
            self.assertIn("event: turn_usage", sse_text)
            self.assertIn("event: done", sse_text)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_optional_token_auth(self) -> None:
        server, thread, port = self._start_server(token="s3cr3t")
        try:
            st, _, _ = self._request(port, "GET", "/api/health")
            self.assertEqual(st, 401)

            st, _, _ = self._request(
                port,
                "GET",
                "/api/health",
                headers={"X-Zerog-Token": "s3cr3t"},
            )
            self.assertEqual(st, 200)

            st, hdrs, _ = self._request(port, "GET", "/?token=s3cr3t")
            self.assertEqual(st, 200)
            self.assertIn("zerog_token=s3cr3t", hdrs.get("Set-Cookie", ""))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class TestWebCli(unittest.TestCase):
    def test_web_subcommand_parser(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["--mode", "auto", "-m", "qwen-3.6-35b", "web", "--host", "127.0.0.1", "--port", "9090", "--open", "--token", "tok"]
        )
        self.assertEqual(args.subcommand, "web")
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 9090)
        self.assertTrue(args.web_open)
        self.assertEqual(args.web_token, "tok")
        self.assertEqual(args.mode, "auto")
        self.assertEqual(args.model, "qwen-3.6-35b")

    @patch("zerog.cli.resolve_model")
    @patch("zerog.web.serve_web")
    def test_main_web_dispatches_serve_web(self, mock_serve: MagicMock, mock_resolve: MagicMock) -> None:
        mock_serve.return_value = 0
        mock_resolve.return_value = ResolvedModel(
            model_id="m1",
            source="server",
            ctx_size=32768,
            server_reachable=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "missing.toml"
            data_dir = Path(tmp) / "data"
            with patch.dict("os.environ", {"ZEROG_DATA_DIR": str(data_dir)}):
                rc = main(["--config", str(cfg_path), "web", "--port", "8123", "--open"])
        self.assertEqual(rc, 0)
        mock_serve.assert_called_once()
        kwargs = mock_serve.call_args.kwargs
        self.assertEqual(kwargs["host"], "127.0.0.1")
        self.assertEqual(kwargs["port"], 8123)
        self.assertTrue(kwargs["open_browser"])


if __name__ == "__main__":
    unittest.main()
