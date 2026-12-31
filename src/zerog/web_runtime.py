"""Async agent session manager, SSE event streaming, and web approval flow for zerog web."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import asdict
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from zerog.agent_runner import (
    RunOptions,
    SessionUsageTracker,
    _UsageSnapshot,
    _display_model_name,
    _switch_model_options,
    build_agent_config,
    effective_compaction_threshold,
)
from zerog.attachments import (
    build_chat_payload,
    extract_inline_attachments,
    merge_attachments,
)
from zerog.context import SessionStore, TelemetryRecord, ThreadSummary
from zerog.litert_usage import LiteRTTurnMetricsRecorder, litert_usage_patch

EventCallback = Callable[[str, dict[str, Any]], None]

_MAX_TOOL_TEXT_CHARS = 12_000
_MAX_ARGS_SUMMARY_CHARS = 1_200


def _enum_label(value: Any) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    return str(value).upper()


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _summarize_value(value: Any, limit: int = _MAX_TOOL_TEXT_CHARS) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return _truncate_text(value, limit)
    try:
        rendered = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    except TypeError:
        rendered = str(value)
    return _truncate_text(rendered, limit)


def _collapse_line(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    return _truncate_text(collapsed, limit)


class WebApprover:
    """Async tool-permission handler backed by web UI confirmation cards."""

    def __init__(self, *, timeout_s: float = 300.0) -> None:
        self._timeout_s = timeout_s
        self._always_allowed: set[str] = set()
        self._pending: dict[str, tuple[asyncio.Future[str], str, str]] = {}
        self._emit: EventCallback | None = None

    def set_emitter(self, emit: EventCallback | None) -> None:
        self._emit = emit

    def reset_session(self) -> None:
        self._always_allowed.clear()
        self.cancel_all()

    def pending_list(self) -> list[dict[str, str]]:
        return [
            {"id": approval_id, "tool_name": tool_name, "args_summary": args_summary}
            for approval_id, (_, tool_name, args_summary) in self._pending.items()
        ]

    def resolve(self, approval_id: str, decision: str) -> bool:
        """Resolve a pending approval future with 'allow', 'always', or 'deny'."""
        normalized = decision.strip().lower()
        if normalized not in ("allow", "always", "deny"):
            raise ValueError(f"Invalid approval decision: {decision}")
        entry = self._pending.pop(approval_id, None)
        if entry is None:
            return False
        future, tool_name, _ = entry
        if normalized == "always":
            self._always_allowed.add(tool_name)
        if not future.done():
            future.set_result(normalized)
        if self._emit is not None:
            self._emit(
                "approval_resolved",
                {"id": approval_id, "tool_name": tool_name, "decision": normalized},
            )
        return True

    def cancel_all(self) -> None:
        """Deny and clear all pending approvals."""
        for approval_id in list(self._pending):
            entry = self._pending.pop(approval_id, None)
            if entry is None:
                continue
            future, tool_name, _ = entry
            if not future.done():
                future.set_result("deny")
            if self._emit is not None:
                self._emit(
                    "approval_resolved",
                    {"id": approval_id, "tool_name": tool_name, "decision": "deny"},
                )

    async def __call__(self, tool_call: Any) -> bool:
        tool_name = str(getattr(tool_call, "name", None) or tool_call)
        if tool_name in self._always_allowed:
            return True

        raw_args = getattr(tool_call, "arguments", None)
        if raw_args is None:
            raw_args = getattr(tool_call, "args", None)
        args_summary = _summarize_value(raw_args, limit=_MAX_ARGS_SUMMARY_CHARS)

        loop = asyncio.get_running_loop()
        approval_id = uuid.uuid4().hex[:12]
        future: asyncio.Future[str] = loop.create_future()
        self._pending[approval_id] = (future, tool_name, args_summary)

        if self._emit is not None:
            self._emit(
                "approval_request",
                {
                    "id": approval_id,
                    "tool_name": tool_name,
                    "args_summary": args_summary,
                },
            )

        try:
            decision = await asyncio.wait_for(future, timeout=self._timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            self._pending.pop(approval_id, None)
            if self._emit is not None:
                self._emit(
                    "approval_resolved",
                    {"id": approval_id, "tool_name": tool_name, "decision": "deny"},
                )
            return False

        return decision in ("allow", "always")


def serialize_history_steps(steps: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert SDK conversation Step objects into UI-renderable message items."""
    messages: list[dict[str, Any]] = []
    pending_assistant: dict[str, Any] | None = None

    def _ensure_assistant() -> dict[str, Any]:
        nonlocal pending_assistant
        if pending_assistant is None:
            pending_assistant = {
                "role": "assistant",
                "content": "",
                "thoughts": "",
                "tool_calls": [],
                "parts": [],
                "error": None,
            }
            messages.append(pending_assistant)
        return pending_assistant

    def _append_thought(target: dict[str, Any], text: str) -> None:
        if not text:
            return
        target["thoughts"] += ("\n" if target["thoughts"] else "") + text
        parts = target["parts"]
        if parts and parts[-1]["type"] == "thought":
            parts[-1]["text"] += "\n" + text
        else:
            parts.append({"type": "thought", "text": text})

    def _append_text(target: dict[str, Any], text: str, *, is_finish: bool = False) -> None:
        if not text:
            return
        if is_finish and target["content"]:
            return
        if target["content"] and text != target["content"]:
            target["content"] += "\n\n" + text
        elif not target["content"]:
            target["content"] = text
        else:
            return
        parts = target["parts"]
        if parts and parts[-1]["type"] == "text":
            parts[-1]["text"] += "\n\n" + text
        else:
            parts.append({"type": "text", "text": text})

    def _append_tool(target: dict[str, Any], entry: dict[str, Any]) -> None:
        target["tool_calls"].append(entry)
        target["parts"].append({"type": "tool", **entry})

    for step in steps:
        step_type = _enum_label(getattr(step, "type", None))
        source = _enum_label(getattr(step, "source", None))
        content = getattr(step, "content", None) or ""
        thinking = getattr(step, "thinking", None) or ""
        error = getattr(step, "error", None) or ""
        tool_calls = getattr(step, "tool_calls", None) or []

        if step_type == "COMPACTION":
            pending_assistant = None
            messages.append(
                {
                    "role": "system",
                    "type": "compaction",
                    "content": str(content) if content else "Conversation context compacted.",
                }
            )
            continue

        if source == "USER":
            pending_assistant = None
            if content:
                messages.append({"role": "user", "content": str(content)})
            continue

        if source == "SYSTEM" and step_type == "SYSTEM_MESSAGE":
            # Skip internal system instructions noise in the chat transcript.
            continue

        if step_type == "THINKING":
            target = _ensure_assistant()
            _append_thought(target, str(thinking or content))
            continue

        if step_type == "TOOL_CALL":
            target = _ensure_assistant()
            if thinking:
                _append_thought(target, str(thinking))
            if tool_calls:
                for tc in tool_calls:
                    tc_name = str(getattr(tc, "name", None) or "tool")
                    tc_id = getattr(tc, "id", None) or ""
                    tc_args = getattr(tc, "args", None)
                    _append_tool(
                        target,
                        {
                            "id": tc_id,
                            "name": tc_name,
                            "args": _summarize_value(tc_args, limit=_MAX_ARGS_SUMMARY_CHARS),
                            "result": _summarize_value(content) if content and len(tool_calls) == 1 else "",
                            "error": str(error) if error else None,
                            "status": "error" if error else _enum_label(getattr(step, "status", None)).lower() or "done",
                        },
                    )
            else:
                _append_tool(
                    target,
                    {
                        "id": str(getattr(step, "id", "") or ""),
                        "name": "tool",
                        "args": "",
                        "result": _summarize_value(content),
                        "error": str(error) if error else None,
                        "status": "error" if error else "done",
                    },
                )
            continue

        if step_type in ("TEXT_RESPONSE", "FINISH") or source == "MODEL":
            target = _ensure_assistant()
            if thinking:
                _append_thought(target, str(thinking))
            if content:
                _append_text(target, str(content), is_finish=(step_type == "FINISH"))
            if error:
                target["error"] = str(error)
            if step_type == "FINISH" or getattr(step, "is_complete_response", False):
                pending_assistant = None

    # Drop completely empty assistant placeholders.
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            if not (msg["content"] or msg["thoughts"] or msg["tool_calls"] or msg["error"]):
                continue
        cleaned.append(msg)
    return cleaned


def extract_title_and_preview(messages: Sequence[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Derive a concise thread title (first user prompt) and preview (last text message)."""
    title: str | None = None
    preview: str | None = None
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user" and title is None:
            title = _collapse_line(content, 72)
        if role in ("user", "assistant"):
            preview = _collapse_line(content, 120)
    return title, preview


def _telemetry_to_dict(rec: TelemetryRecord) -> dict[str, Any]:
    return asdict(rec)


def _thread_to_dict(summary: ThreadSummary) -> dict[str, Any]:
    return asdict(summary)


def _clone_options(options: RunOptions, **overrides: Any) -> RunOptions:
    data = {field: getattr(options, field) for field in RunOptions.__dataclass_fields__}
    data.update(overrides)
    return RunOptions(**data)


class WebSessionManager:
    """Thread-safe controller bridging HTTP handlers to a single async Agent event loop."""

    def __init__(
        self,
        initial_options: RunOptions,
        session_store: SessionStore,
        *,
        agent_factory: Callable[[Any], Any] | None = None,
        config_builder: Callable[..., Any] | None = None,
        approval_timeout_s: float = 300.0,
    ) -> None:
        self._options = initial_options
        self._session_store = session_store
        self._agent_factory = agent_factory
        self._config_builder = config_builder or build_agent_config
        self._approver = WebApprover(timeout_s=approval_timeout_s)
        self._uploads_dir = (self._session_store.data_dir / "web_uploads").resolve()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._lock: asyncio.Lock | None = None

        self._agent_cm: Any = None
        self._agent: Any = None
        self._active_agent_key: tuple[Any, ...] | None = None
        self._tracker = SessionUsageTracker()
        self._recorder: LiteRTTurnMetricsRecorder | None = None
        self._patch_ctx: Any = None
        self._active_response: Any = None
        self._busy = False
        self._state_lock = threading.Lock()
        self._active_conv_id: str | None = initial_options.conversation_id
        self._active_error: str | None = None

    @property
    def uploads_dir(self) -> Path:
        return self._uploads_dir

    @property
    def session_store(self) -> SessionStore:
        return self._session_store

    @property
    def base_url(self) -> str:
        with self._state_lock:
            return self._options.base_url

    @property
    def backend(self) -> str:
        with self._state_lock:
            return self._options.backend

    @property
    def litert_backend(self) -> str:
        with self._state_lock:
            return self._options.litert_backend

    @property
    def workspaces(self) -> list[Path]:
        with self._state_lock:
            return list(self._options.workspaces)

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._started.clear()
        self._thread = threading.Thread(target=self._run_loop, name="zerog-web-loop", daemon=True)
        self._thread.start()
        self._started.wait(timeout=5.0)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._lock = asyncio.Lock()
        self._started.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _run_async(self, coro: Any, *, timeout: float | None = None) -> Any:
        if self._loop is None:
            self.start()
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def close(self) -> None:
        if self._loop is None:
            return
        try:
            self._run_async(self._close_agent(), timeout=10.0)
        except Exception:
            pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._loop = None
        self._thread = None

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            opts = self._options
            conv_id = self._active_conv_id
            busy = self._busy
            last_error = self._active_error
        return {
            "backend": opts.backend,
            "litert_backend": opts.litert_backend,
            "model": _display_model_name(opts),
            "model_id": opts.resolved_model.model_id,
            "model_source": opts.resolved_model.source,
            "server_reachable": opts.resolved_model.server_reachable,
            "base_url": opts.base_url,
            "ctx_size": opts.resolved_model.ctx_size,
            "compaction_threshold": effective_compaction_threshold(opts),
            "mode": "auto" if opts.auto_approve else "ask",
            "show_thoughts": opts.show_thoughts,
            "search_provider": opts.search_provider.name if opts.search_provider else None,
            "image_enabled": bool(opts.image_config and opts.image_config.enabled),
            "mesh3d_enabled": bool(opts.mesh3d_config and opts.mesh3d_config.enabled),
            "audio_enabled": bool(opts.audio_config and opts.audio_config.enabled),
            "workspaces": [str(ws.resolve()) for ws in opts.workspaces],
            "conversation_id": conv_id,
            "busy": busy,
            "last_error": last_error,
            "pending_approvals": self._approver.pending_list(),
        }

    def list_threads(self, *, query: str | None = None, workspace: str | None = None) -> list[dict[str, Any]]:
        summaries = self._session_store.list_threads(query=query, workspace=workspace)
        return [_thread_to_dict(s) for s in summaries]

    def rename_thread(self, conversation_id: str, title: str) -> dict[str, Any]:
        cleaned = title.strip()
        if cleaned:
            self._session_store.update_thread_metadata(conversation_id, custom_title=cleaned)
        else:
            self._session_store.update_thread_metadata(conversation_id, clear_custom_title=True)
        for item in self._session_store.list_threads():
            if item.conversation_id == conversation_id:
                return _thread_to_dict(item)
        return {"conversation_id": conversation_id, "title": cleaned or conversation_id[:8]}

    def resolve_approval(self, approval_id: str, decision: str) -> bool:
        if self._loop is None:
            return False
        future = asyncio.run_coroutine_threadsafe(
            self._resolve_approval_async(approval_id, decision),
            self._loop,
        )
        return bool(future.result(timeout=5.0))

    async def _resolve_approval_async(self, approval_id: str, decision: str) -> bool:
        return self._approver.resolve(approval_id, decision)

    def cancel_active_turn(self) -> bool:
        if self._loop is None:
            return False
        future = asyncio.run_coroutine_threadsafe(self._cancel_async(), self._loop)
        return bool(future.result(timeout=5.0))

    async def _cancel_async(self) -> bool:
        self._approver.cancel_all()
        response = self._active_response
        if response is None:
            return False
        cancel = getattr(response, "cancel", None)
        if cancel is None:
            return False
        result = cancel()
        if asyncio.iscoroutine(result):
            await result
        return True

    def _agent_key_for(self, options: RunOptions) -> tuple[Any, ...]:
        return (
            options.backend,
            options.litert_backend,
            options.resolved_model.model_id,
            options.base_url,
            tuple(str(ws.resolve()) for ws in options.workspaces),
            options.auto_approve,
            options.compaction_threshold,
            options.conversation_id,
        )

    async def _close_agent(self) -> None:
        self._approver.cancel_all()
        if self._agent_cm is not None:
            try:
                await self._agent_cm.__aexit__(None, None, None)
            except Exception:
                pass
            self._agent_cm = None
        self._agent = None
        self._active_agent_key = None
        if self._patch_ctx is not None:
            try:
                self._patch_ctx.__exit__(None, None, None)
            except Exception:
                pass
            self._patch_ctx = None
            self._recorder = None

    async def _ensure_agent(self, options: RunOptions) -> Any:
        desired_key = self._agent_key_for(options)
        if self._agent is not None and self._active_agent_key == desired_key:
            return self._agent

        await self._close_agent()

        if options.backend == "litert":
            self._recorder = LiteRTTurnMetricsRecorder()
            self._patch_ctx = litert_usage_patch(self._recorder)
            self._patch_ctx.__enter__()

        config = self._config_builder(
            options,
            self._session_store,
            interactive=True,
            approver=self._approver,
        )
        if self._agent_factory is not None:
            agent_cm = self._agent_factory(config)
        else:
            from google.antigravity import Agent

            agent_cm = Agent(config=config)

        try:
            agent = await agent_cm.__aenter__()
        except Exception:
            if self._patch_ctx is not None:
                self._patch_ctx.__exit__(None, None, None)
                self._patch_ctx = None
                self._recorder = None
            raise

        self._agent_cm = agent_cm
        self._agent = agent
        self._active_agent_key = desired_key
        if self._recorder is not None:
            self._recorder.clear()
        self._tracker = SessionUsageTracker(initial=_UsageSnapshot.from_agent(agent))
        actual_conv_id = getattr(agent, "conversation_id", None) or options.conversation_id
        with self._state_lock:
            self._options = options
            self._active_conv_id = actual_conv_id
            self._active_error = None
        return agent

    def _options_for_thread(self, conversation_id: str) -> RunOptions:
        with self._state_lock:
            base = self._options
        records = self._session_store.load_telemetry(conversation_id=conversation_id)
        meta = self._session_store.get_thread_metadata(conversation_id)
        target_ws: str | None = records[-1].workspace if records else meta.get("workspace")
        workspaces = list(base.workspaces)
        if target_ws:
            ws_path = Path(target_ws).expanduser()
            if ws_path.is_dir():
                resolved_ws = ws_path.resolve()
                workspaces = [resolved_ws, *[p for p in workspaces if p.resolve() != resolved_ws]]
        return _clone_options(
            base,
            workspaces=workspaces,
            continue_last=False,
            conversation_id=conversation_id,
        )

    def new_thread(self) -> dict[str, Any]:
        return self._run_async(self._new_thread_async(), timeout=15.0)

    async def _new_thread_async(self) -> dict[str, Any]:
        assert self._lock is not None
        async with self._lock:
            await self._close_agent()
            self._approver.reset_session()
            self._tracker = SessionUsageTracker()
            with self._state_lock:
                self._options = _clone_options(self._options, continue_last=False, conversation_id=None)
                self._active_conv_id = None
                self._active_error = None
            return self.get_state()

    def activate_thread(self, conversation_id: str) -> dict[str, Any]:
        return self._run_async(self._get_thread_detail_async(conversation_id, activate=True), timeout=45.0)

    def get_thread_detail(self, conversation_id: str, *, activate: bool = True) -> dict[str, Any]:
        return self._run_async(self._get_thread_detail_async(conversation_id, activate=activate), timeout=45.0)

    async def _get_thread_detail_async(self, conversation_id: str, *, activate: bool = True) -> dict[str, Any]:
        assert self._lock is not None
        async with self._lock:
            records = self._session_store.load_telemetry(conversation_id=conversation_id)
            messages: list[dict[str, Any]] = []
            history_error: str | None = None

            if activate or self._active_conv_id == conversation_id:
                try:
                    target_opts = self._options_for_thread(conversation_id)
                    agent = await self._ensure_agent(target_opts)
                    conversation = getattr(agent, "conversation", None)
                    raw_history = getattr(conversation, "history", None) if conversation else None
                    if raw_history:
                        messages = serialize_history_steps(raw_history)
                        title, preview = extract_title_and_preview(messages)
                        if title or preview:
                            self._session_store.update_thread_metadata(
                                conversation_id,
                                title=title,
                                preview=preview,
                                workspace=target_opts.workspaces[0],
                                preserve_existing_title=True,
                            )
                except Exception as exc:
                    history_error = str(exc)
                    with self._state_lock:
                        self._active_error = history_error

            summaries = self._session_store.list_threads()
            summary = next((s for s in summaries if s.conversation_id == conversation_id), None)
            return {
                "thread": _thread_to_dict(summary) if summary else {"conversation_id": conversation_id, "title": conversation_id[:8]},
                "messages": messages,
                "telemetry": [_telemetry_to_dict(r) for r in records],
                "history_error": history_error,
                "state": self.get_state(),
            }

    def update_settings(
        self,
        *,
        model: str | None = None,
        mode: str | None = None,
        show_thoughts: bool | None = None,
        compaction_threshold: int | None = None,
        clear_compaction_threshold: bool = False,
    ) -> dict[str, Any]:
        return self._run_async(
            self._update_settings_async(
                model=model,
                mode=mode,
                show_thoughts=show_thoughts,
                compaction_threshold=compaction_threshold,
                clear_compaction_threshold=clear_compaction_threshold,
            ),
            timeout=20.0,
        )

    async def _update_settings_async(
        self,
        *,
        model: str | None = None,
        mode: str | None = None,
        show_thoughts: bool | None = None,
        compaction_threshold: int | None = None,
        clear_compaction_threshold: bool = False,
    ) -> dict[str, Any]:
        assert self._lock is not None
        async with self._lock:
            with self._state_lock:
                opts = self._options

            needs_reset = False
            if model is not None and model.strip():
                new_opts, msg = _switch_model_options(opts, model.strip())
                if new_opts is None:
                    raise ValueError(msg)
                opts = new_opts
                needs_reset = True

            if mode is not None:
                if mode not in ("ask", "auto"):
                    raise ValueError(f"Invalid mode '{mode}'. Expected 'ask' or 'auto'.")
                new_auto = mode == "auto"
                if new_auto != opts.auto_approve:
                    opts = _clone_options(opts, auto_approve=new_auto)
                    needs_reset = True

            if show_thoughts is not None:
                opts = _clone_options(opts, show_thoughts=bool(show_thoughts))

            if clear_compaction_threshold:
                if opts.compaction_threshold is not None:
                    opts = _clone_options(opts, compaction_threshold=None)
                    needs_reset = True
            elif compaction_threshold is not None:
                if compaction_threshold < 1024:
                    raise ValueError("compaction_threshold must be >= 1024.")
                if compaction_threshold != opts.compaction_threshold:
                    opts = _clone_options(opts, compaction_threshold=compaction_threshold)
                    needs_reset = True

            if needs_reset:
                keep_conv = None if (model is not None and model.strip()) else self._active_conv_id
                opts = _clone_options(opts, continue_last=False, conversation_id=keep_conv)
                await self._close_agent()
                with self._state_lock:
                    self._active_conv_id = keep_conv

            with self._state_lock:
                self._options = opts
            return self.get_state()

    def stream_chat(
        self,
        prompt: str,
        attachment_paths: Sequence[Path],
        emit: EventCallback,
        *,
        conversation_id: str | None = None,
    ) -> None:
        self._run_async(
            self._stream_chat_async(prompt, attachment_paths, emit, conversation_id=conversation_id)
        )

    async def _stream_chat_async(
        self,
        prompt: str,
        attachment_paths: Sequence[Path],
        emit: EventCallback,
        *,
        conversation_id: str | None = None,
    ) -> None:
        assert self._lock is not None
        async with self._lock:
            with self._state_lock:
                self._busy = True
                base_opts = self._options

            target_opts = base_opts
            if conversation_id and conversation_id != self._active_conv_id:
                target_opts = self._options_for_thread(conversation_id)
            elif self._active_conv_id and target_opts.conversation_id != self._active_conv_id:
                target_opts = _clone_options(target_opts, conversation_id=self._active_conv_id)

            status = "ok"
            started = time.monotonic()
            conv_id: str | None = target_opts.conversation_id
            agent: Any = None
            self._approver.set_emitter(emit)
            try:
                turn_files = merge_attachments(
                    list(attachment_paths),
                    extract_inline_attachments(prompt, target_opts.workspaces[0]),
                )
                payload = build_chat_payload(prompt, turn_files)
                agent = await self._ensure_agent(target_opts)
                conv_id = getattr(agent, "conversation_id", None) or target_opts.conversation_id
                with self._state_lock:
                    self._active_conv_id = conv_id

                emit(
                    "meta",
                    {
                        "conversation_id": conv_id,
                        "model": _display_model_name(target_opts),
                        "backend": target_opts.backend,
                        "ctx_size": target_opts.resolved_model.ctx_size,
                        "attachments": [p.name for p in turn_files],
                    },
                )

                if self._recorder is not None:
                    self._recorder.clear()

                response = await agent.chat(payload)
                self._active_response = response

                if hasattr(response, "chunks"):
                    async for item in response.chunks:
                        cls_name = type(item).__name__
                        if cls_name == "Thought":
                            emit("thought", {"delta": getattr(item, "text", "")})
                        elif cls_name == "Text":
                            emit("text", {"delta": getattr(item, "text", "")})
                        elif cls_name == "ToolCall":
                            emit(
                                "tool_call",
                                {
                                    "id": getattr(item, "id", None) or "",
                                    "name": str(getattr(item, "name", "")),
                                    "args": _summarize_value(getattr(item, "args", None), limit=_MAX_ARGS_SUMMARY_CHARS),
                                },
                            )
                        elif cls_name == "ToolResult":
                            emit(
                                "tool_result",
                                {
                                    "id": getattr(item, "id", None) or "",
                                    "name": str(getattr(item, "name", "")),
                                    "result": _summarize_value(getattr(item, "result", None)),
                                    "error": str(getattr(item, "error", "")) if getattr(item, "error", None) else None,
                                },
                            )
                        elif isinstance(item, str):
                            emit("text", {"delta": item})
                else:
                    async for token in response:
                        emit("text", {"delta": str(token)})

                # Refresh conversation_id if backend assigned it lazily on first turn.
                conv_id = getattr(agent, "conversation_id", None) or conv_id
                with self._state_lock:
                    self._active_conv_id = conv_id
                    if conv_id and self._options.conversation_id != conv_id:
                        self._options = _clone_options(self._options, conversation_id=conv_id)
                        self._active_agent_key = self._agent_key_for(self._options)
            except asyncio.CancelledError:
                status = "interrupted"
                emit("error", {"message": "Generation cancelled."})
            except Exception as exc:
                status = "error"
                msg = str(exc) or type(exc).__name__
                with self._state_lock:
                    self._active_error = msg
                emit("error", {"message": msg})
            finally:
                self._active_response = None
                self._approver.cancel_all()
                self._approver.set_emitter(None)
                duration_s = time.monotonic() - started
                litert_metrics = self._recorder.drain() if self._recorder is not None else None
                if agent is not None:
                    try:
                        turn = self._tracker.record_turn(
                            agent,
                            duration_s,
                            target_opts,
                            self._session_store,
                            status=status,
                            litert_metrics=litert_metrics,
                        )
                        conv_id = getattr(agent, "conversation_id", None) or conv_id
                        if conv_id:
                            self._session_store.update_thread_metadata(
                                conv_id,
                                title=_collapse_line(prompt, 72),
                                preview=_collapse_line(prompt, 120),
                                workspace=target_opts.workspaces[0],
                                preserve_existing_title=True,
                            )
                        emit(
                            "turn_usage",
                            {
                                "conversation_id": conv_id,
                                "status": turn.status,
                                "duration_s": round(turn.duration_s, 3),
                                "prompt_tokens": turn.prompt,
                                "cached_tokens": turn.cached,
                                "candidates_tokens": turn.candidates,
                                "thoughts_tokens": turn.thoughts,
                                "total_tokens": turn.total,
                                "usage_reported": turn.usage_reported,
                                "prefill_tps": turn.prefill_tps,
                                "decode_tps": turn.decode_tps,
                                "ttft_s": turn.ttft_s,
                                "llm_calls": turn.llm_calls,
                                "session_total_tokens": self._tracker.total,
                                "session_prompt_tokens": self._tracker.prompt,
                                "session_cached_tokens": self._tracker.cached,
                                "session_candidates_tokens": self._tracker.candidates,
                                "session_turns": self._tracker.turns,
                                "ctx_size": target_opts.resolved_model.ctx_size,
                                "compaction_threshold": effective_compaction_threshold(target_opts),
                            },
                        )
                    except Exception:
                        pass
                emit("done", {"conversation_id": conv_id, "status": status})
                with self._state_lock:
                    self._busy = False
