"""Google Antigravity SDK runner for print and interactive REPL modes."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import readline
import sys
import time
from typing import Any

from zerog.attachments import (
    build_chat_payload,
    extract_inline_attachments,
    merge_attachments,
)
from zerog.config import (
    AudioConfig,
    DEFAULT_MEDIA_OUTPUT_DIR,
    ImageBackendConfig,
    Mesh3DBackendConfig,
)
from zerog.context import (
    SessionStore,
    discover_skills_paths,
    format_telemetry_summary,
    load_workspace_instructions,
)
from zerog.litert_usage import (
    LiteRTTurnMetrics,
    LiteRTTurnMetricsRecorder,
    litert_usage_patch,
)
from zerog.media import (
    MediaResult,
    make_generate_3d_tool,
    make_generate_audio_tool,
    make_generate_image_tool,
)
from zerog.models import (
    DEFAULT_LITERT_COMPACTION_THRESHOLD,
    ResolvedModel,
    collect_model_catalog,
    find_models_ini,
    format_model_catalog,
    litert_model_alias,
    resolve_litert_model,
    resolve_model,
)
from zerog.policies import build_policies
from zerog.search import SearchProviderConfig, make_search_tool


@dataclass(frozen=True)
class RunOptions:
    """Runtime configuration for a zerog agent session."""

    base_url: str
    resolved_model: ResolvedModel
    workspaces: list[Path]
    auto_approve: bool
    show_thoughts: bool
    compaction_threshold: int | None
    continue_last: bool
    conversation_id: str | None
    search_provider: SearchProviderConfig | None = None
    attachments: tuple[Path, ...] = ()
    backend: str = "openai"
    litert_backend: str = "gpu"
    image_config: ImageBackendConfig | None = None
    mesh3d_config: Mesh3DBackendConfig | None = None
    audio_config: AudioConfig | None = None
    hf_home: str | None = None
    models_home: str | None = None
    models_ini_path: Path | None = None
    default_model: str | None = None


def compute_compaction_threshold(ctx_size: int, override: int | None) -> int:
    """Choose compaction token_threshold aligned with llama.cpp ctx-size."""
    if override is not None:
        return override
    # Leave ~30% headroom for system prompt, tool definitions, and generation.
    return max(8192, int(ctx_size * 0.7))


def effective_compaction_threshold(options: RunOptions) -> int:
    """Return effective compaction threshold for the active backend."""
    if options.compaction_threshold is not None:
        return options.compaction_threshold
    if options.backend == "litert":
        return DEFAULT_LITERT_COMPACTION_THRESHOLD
    return compute_compaction_threshold(options.resolved_model.ctx_size, None)


def _resolve_media_output_dir(output_dir: str, workspace: Path) -> Path:
    """Resolve configured media output directory relative to the primary workspace."""
    candidate = Path(output_dir).expanduser()
    if candidate.is_absolute():
        return candidate
    return workspace / candidate


def _build_media_instructions(
    image_cfg: ImageBackendConfig | None,
    mesh3d_cfg: Mesh3DBackendConfig | None,
    audio_cfg: AudioConfig | None = None,
) -> str:
    """Build concise system instructions for enabled on-demand media generation tools."""
    image_on = image_cfg is not None and image_cfg.enabled
    mesh3d_on = mesh3d_cfg is not None and mesh3d_cfg.enabled
    audio_on = audio_cfg is not None and audio_cfg.enabled
    if not image_on and not mesh3d_on and not audio_on:
        return ""

    lines = [
        "\n\n## Local Media Generation",
        (
            "Enabled media tools run on-demand via local Vulkan backends (`sd-cli` / "
            "`trellis-cli` / `audiocpp_cli`) and automatically unload LLM VRAM during "
            "generation before saving outputs into the workspace."
        ),
    ]
    if image_on and image_cfg is not None:
        lines.append(
            f"- `generate_image`: default preset `{image_cfg.preset}`, "
            f"output dir `{image_cfg.output_dir}` (via `sd-cli`)."
        )
    if mesh3d_on and mesh3d_cfg is not None:
        lines.append(
            f"- `generate_3d`: default preset `{mesh3d_cfg.preset}`, "
            f"output dir `{mesh3d_cfg.output_dir}` (via `trellis-cli`)."
        )
    if audio_on and audio_cfg is not None:
        audio_out_dir = audio_cfg.output_dir or DEFAULT_MEDIA_OUTPUT_DIR
        lines.append(
            f"- `generate_audio`: default preset `{audio_cfg.preset}`, "
            f"output dir `{audio_out_dir}` (via `audiocpp_cli`; supports VoxCPM2 TTS, "
            "Voice Design with `control`, Controllable Voice Cloning with `ref_audio` + "
            "`control`, and Continuation Voice Cloning with `ref_audio` + `ref_text`)."
        )
    if image_on and mesh3d_on:
        lines.append(
            "You can chain `generate_image` into `generate_3d` for Text -> Image -> 3D PBR `.glb` asset workflows."
        )
    return "\n".join(lines)


def build_agent_config(
    options: RunOptions,
    session_store: SessionStore,
    *,
    interactive: bool,
    approver: Any = None,
) -> Any:
    """Construct LocalOpenAIAgentConfig or LiteRTAgentConfig for the session."""
    from google.antigravity import LiteRTAgentConfig, LocalOpenAIAgentConfig, types

    session_store.ensure_dirs()
    primary_ws = options.workspaces[0]

    conv_id = options.conversation_id
    if conv_id is None and options.continue_last:
        conv_id = session_store.get_last_conversation_id(primary_ws)

    threshold = compute_compaction_threshold(
        options.resolved_model.ctx_size,
        options.compaction_threshold,
    )
    instructions = load_workspace_instructions(options.workspaces, backend=options.backend)
    tools: list[Any] = []
    if options.search_provider is not None:
        instructions += (
            f"\n\n## Web Search\n"
            f"You have access to the `search_web` tool (via {options.search_provider.name}) "
            "and `read_url_content`. When asked about people, recent events, external facts, "
            "or documentation you are not certain about, call `search_web` instead of claiming "
            "you lack internet access."
        )
        tools.append(make_search_tool(options.search_provider))

    media_env: dict[str, str] | None = None
    extra_media_env: dict[str, str] = {}
    if options.hf_home and not (os.environ.get("HF_HOME") or "").strip():
        extra_media_env["HF_HOME"] = str(Path(options.hf_home).expanduser())
    if options.models_home and not (os.environ.get("ZEROG_MODELS_HOME") or "").strip():
        extra_media_env["ZEROG_MODELS_HOME"] = str(Path(options.models_home).expanduser())
    if extra_media_env:
        media_env = {**os.environ, **extra_media_env}

    if options.image_config is not None and options.image_config.enabled:
        tools.append(
            make_generate_image_tool(
                output_dir=_resolve_media_output_dir(options.image_config.output_dir, primary_ws),
                base_url=options.base_url,
                auto_unload_llm=options.image_config.auto_unload_llm,
                binary=options.image_config.binary,
                cwd=primary_ws,
                env=media_env,
            )
        )

    if options.mesh3d_config is not None and options.mesh3d_config.enabled:
        tools.append(
            make_generate_3d_tool(
                output_dir=_resolve_media_output_dir(options.mesh3d_config.output_dir, primary_ws),
                base_url=options.base_url,
                auto_unload_llm=options.mesh3d_config.auto_unload_llm,
                binary=options.mesh3d_config.binary,
                cwd=primary_ws,
                env=media_env,
            )
        )

    if options.audio_config is not None and options.audio_config.enabled:
        tools.append(
            make_generate_audio_tool(
                output_dir=_resolve_media_output_dir(
                    options.audio_config.output_dir or DEFAULT_MEDIA_OUTPUT_DIR,
                    primary_ws,
                ),
                default_preset=options.audio_config.preset,
                default_steps=options.audio_config.steps,
                default_cfg=options.audio_config.cfg,
                base_url=options.base_url,
                auto_unload_llm=options.audio_config.auto_unload_llm,
                binary=options.audio_config.binary,
                cwd=primary_ws,
                env=media_env,
            )
        )

    instructions += _build_media_instructions(
        options.image_config,
        options.mesh3d_config,
        options.audio_config,
    )
    skills_paths = discover_skills_paths(options.workspaces)
    policies = build_policies(
        auto_approve=options.auto_approve,
        interactive=interactive,
        approver=approver,
    )

    # Suppress noisy internal google_genai.types warning emitted by SDK callable parsing.
    logging.getLogger("google_genai.types").setLevel(logging.ERROR)

    common_kwargs: dict[str, Any] = {
        "workspaces": [str(ws.resolve()) for ws in options.workspaces],
        "system_instructions": instructions,
        "policies": policies,
        "save_dir": str(session_store.save_dir),
    }
    if options.backend != "litert" or options.compaction_threshold is not None:
        common_kwargs["compaction_config"] = types.CompactionConfig(token_threshold=threshold)
    if skills_paths:
        common_kwargs["skills_paths"] = skills_paths
    if conv_id:
        common_kwargs["conversation_id"] = conv_id
    if tools:
        common_kwargs["tools"] = tools

    if options.backend == "litert":
        model_path = str(Path(options.resolved_model.model_id).expanduser().resolve())
        cfg = LiteRTAgentConfig(
            model_path=model_path,
            backend=options.litert_backend,
            **common_kwargs,
        )
    else:
        cfg = LocalOpenAIAgentConfig(
            model=options.resolved_model.model_id,
            base_url=options.base_url,
            **common_kwargs,
        ).lightweight()

    if options.search_provider is not None and cfg.capabilities and cfg.capabilities.enabled_tools is not None:
        if types.BuiltinTools.READ_URL_CONTENT not in cfg.capabilities.enabled_tools:
            cfg.capabilities.enabled_tools.append(types.BuiltinTools.READ_URL_CONTENT)
    return cfg


@dataclass(frozen=True)
class _UsageSnapshot:
    prompt: int = 0
    cached: int = 0
    candidates: int = 0
    thoughts: int = 0
    total: int = 0
    available: bool = False

    @classmethod
    def from_agent(cls, agent: Any) -> "_UsageSnapshot":
        conversation = getattr(agent, "conversation", None)
        usage = getattr(conversation, "total_usage", None) if conversation else None
        if usage is None:
            return cls(available=False)
        raw_fields = (
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "cached_content_token_count", None),
            getattr(usage, "candidates_token_count", None),
            getattr(usage, "thoughts_token_count", None),
            getattr(usage, "total_token_count", None),
        )
        if all(v is None for v in raw_fields):
            return cls(available=False)
        prompt, cached, candidates, thoughts, total = (int(v or 0) for v in raw_fields)
        if total == 0 and (prompt > 0 or candidates > 0 or thoughts > 0):
            total = prompt + candidates + thoughts
        return cls(
            prompt=prompt,
            cached=cached,
            candidates=candidates,
            thoughts=thoughts,
            total=total,
            available=(total > 0 or prompt > 0 or candidates > 0 or thoughts > 0),
        )


@dataclass(frozen=True)
class _TurnUsage:
    duration_s: float
    prompt: int
    cached: int
    candidates: int
    thoughts: int
    total: int
    usage_reported: bool
    status: str = "ok"
    reset_detected: bool = False
    prefill_tps: float | None = None
    decode_tps: float | None = None
    ttft_s: float | None = None
    llm_calls: int | None = None


class SessionUsageTracker:
    """Tracks per-turn and cumulative session usage robustly across resets and backends."""

    def __init__(self, initial: _UsageSnapshot | None = None) -> None:
        self.prev: _UsageSnapshot = initial or _UsageSnapshot()
        self.turns: int = 0
        self.usage_reported_turns: int = 0
        self.resets: int = 0
        self.duration_s: float = 0.0
        self.prompt: int = 0
        self.cached: int = 0
        self.candidates: int = 0
        self.thoughts: int = 0
        self.total: int = 0
        self.last_turn: _TurnUsage | None = None
        self._decode_time_s: float = 0.0
        self._decode_tokens_for_tps: int = 0

    def reset_baseline(self, agent: Any) -> None:
        self.prev = _UsageSnapshot.from_agent(agent)

    def record_turn(
        self,
        agent: Any,
        duration_s: float,
        options: RunOptions,
        session_store: SessionStore,
        *,
        status: str = "ok",
        litert_metrics: LiteRTTurnMetrics | None = None,
    ) -> _TurnUsage:
        curr = _UsageSnapshot.from_agent(agent)
        reset_detected = False

        if curr.available and self.prev.available and (
            curr.total < self.prev.total or curr.prompt < self.prev.prompt
        ):
            reset_detected = True
            self.resets += 1
            d_prompt = curr.prompt
            d_cached = curr.cached
            d_candidates = curr.candidates
            d_thoughts = curr.thoughts
            d_total = curr.total
        else:
            d_prompt = max(0, curr.prompt - self.prev.prompt)
            d_cached = max(0, curr.cached - self.prev.cached)
            d_candidates = max(0, curr.candidates - self.prev.candidates)
            d_thoughts = max(0, curr.thoughts - self.prev.thoughts)
            d_total = max(0, curr.total - self.prev.total)

        usage_reported = curr.available and (d_total > 0 or d_prompt > 0 or d_candidates > 0)

        prefill_tps: float | None = None
        decode_tps: float | None = None
        ttft_s: float | None = None
        llm_calls: int | None = None

        if litert_metrics is not None:
            prefill_tps = litert_metrics.prefill_tps
            decode_tps = litert_metrics.decode_tps
            ttft_s = litert_metrics.ttft_s
            llm_calls = litert_metrics.calls
            if not usage_reported and litert_metrics.total_tokens > 0:
                d_prompt = litert_metrics.prompt_tokens
                d_cached = litert_metrics.cached_tokens
                d_candidates = litert_metrics.completion_tokens
                d_thoughts = 0
                d_total = litert_metrics.total_tokens
                usage_reported = True

        self.prev = curr
        self.turns += 1
        self.duration_s += duration_s
        if usage_reported:
            self.usage_reported_turns += 1
            self.prompt += d_prompt
            self.cached += d_cached
            self.candidates += d_candidates
            self.thoughts += d_thoughts
            self.total += d_total
            if decode_tps is not None and decode_tps > 0.0 and d_candidates > 0:
                self._decode_tokens_for_tps += d_candidates
                self._decode_time_s += d_candidates / decode_tps

        turn = _TurnUsage(
            duration_s=duration_s,
            prompt=d_prompt,
            cached=d_cached,
            candidates=d_candidates,
            thoughts=d_thoughts,
            total=d_total,
            usage_reported=usage_reported,
            status=status,
            reset_detected=reset_detected,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            ttft_s=ttft_s,
            llm_calls=llm_calls,
        )
        self.last_turn = turn

        conv_id = getattr(agent, "conversation_id", None)
        if conv_id:
            session_store.set_last_conversation_id(options.workspaces[0], conv_id)
        session_store.append_telemetry(
            conversation_id=conv_id,
            model=options.resolved_model.model_id,
            workspace=options.workspaces[0],
            duration_s=duration_s,
            prompt_tokens=d_prompt,
            cached_tokens=d_cached,
            candidates_tokens=d_candidates,
            thoughts_tokens=d_thoughts,
            total_tokens=d_total,
            session_total_tokens=self.total,
            backend=options.backend,
            ctx_size=options.resolved_model.ctx_size,
            status=status,
            usage_reported=usage_reported,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            ttft_s=ttft_s,
            llm_calls=llm_calls,
        )
        return turn

    @property
    def avg_decode_tps(self) -> float | None:
        if self._decode_time_s > 0.0:
            return self._decode_tokens_for_tps / self._decode_time_s
        return None


def _format_cache_rate(prompt: int, cached: int) -> str:
    if prompt <= 0:
        return "0.0%"
    return f"{(cached / prompt) * 100:.1f}%"


def _display_model_name(options: RunOptions) -> str:
    if options.backend == "litert":
        return litert_model_alias(Path(options.resolved_model.model_id).expanduser())
    return options.resolved_model.model_id


def _format_backend_label(options: RunOptions) -> str:
    if options.backend == "litert":
        return f"litert ({options.litert_backend})"
    return f"openai @ {options.base_url}"


def _format_usage_report(
    tracker: SessionUsageTracker,
    options: RunOptions,
    session_store: SessionStore,
    *,
    show_all: bool = False,
) -> str:
    lines: list[str] = []

    if tracker.last_turn is not None:
        lt = tracker.last_turn
        status_note = "" if lt.status == "ok" else f" [{lt.status}]"
        lines.append(f"Last turn ({lt.duration_s:.2f}s{status_note}):")
        if lt.usage_reported:
            new_prompt = max(0, lt.prompt - lt.cached)
            hit = _format_cache_rate(lt.prompt, lt.cached)
            lines.append(
                f"  Prompt tokens:     {lt.prompt:,} (new: {new_prompt:,}, cached: {lt.cached:,}, hit: {hit})"
            )
            lines.append(f"  Candidates tokens: {lt.candidates:,}")
            if lt.thoughts > 0:
                lines.append(f"  Thoughts tokens:   {lt.thoughts:,}")
            lines.append(f"  Total tokens:      {lt.total:,}")
            if lt.llm_calls and lt.llm_calls > 1:
                lines.append(f"  LLM calls:         {lt.llm_calls}")
            speed_parts: list[str] = []
            if lt.prefill_tps is not None:
                speed_parts.append(f"prefill {lt.prefill_tps:.1f} tok/s")
            if lt.decode_tps is not None:
                speed_parts.append(f"decode {lt.decode_tps:.1f} tok/s")
            elif lt.duration_s > 0 and lt.candidates > 0:
                speed_parts.append(f"~{lt.candidates / lt.duration_s:.1f} tok/s wall")
            if lt.ttft_s is not None:
                speed_parts.append(f"TTFT {lt.ttft_s:.2f}s")
            if speed_parts:
                lines.append(f"  Speed:             {' | '.join(speed_parts)}")
        else:
            lines.append("  Tokens:            N/A (not reported by backend)")
        lines.append("")

    lines.append(f"Session usage ({tracker.turns} turn(s), {tracker.duration_s:.2f}s):")
    if tracker.usage_reported_turns > 0:
        new_prompt = max(0, tracker.prompt - tracker.cached)
        hit = _format_cache_rate(tracker.prompt, tracker.cached)
        lines.append(
            f"  Prompt tokens:     {tracker.prompt:,} (new: {new_prompt:,}, cached: {tracker.cached:,}, hit: {hit})"
        )
        lines.append(f"  Candidates tokens: {tracker.candidates:,}")
        lines.append(f"  Thoughts tokens:   {tracker.thoughts:,}")
        lines.append(f"  Total tokens:      {tracker.total:,}")
        if tracker.avg_decode_tps is not None:
            lines.append(f"  Avg decode speed:  {tracker.avg_decode_tps:.1f} tok/s")
        elif tracker.duration_s > 0 and tracker.candidates > 0:
            lines.append(f"  Avg wall speed:    ~{tracker.candidates / tracker.duration_s:.1f} tok/s")
        if tracker.resets > 0:
            lines.append(f"  Counter resets:    {tracker.resets} (handled)")
    elif tracker.turns > 0:
        lines.append("  Tokens:            N/A (not reported by backend)")
    else:
        lines.append("  Tokens:            0 (no completed turns yet)")

    threshold = effective_compaction_threshold(options)
    lines.append(
        f"  Context:           ctx={options.resolved_model.ctx_size:,}, compaction={threshold:,} [{_format_backend_label(options)}]"
    )
    lines.append(f"  Telemetry log:     {session_store.telemetry_path}")

    if show_all:
        lines.append("")
        lines.extend(format_telemetry_summary(session_store.load_telemetry()))

    return "\n".join(lines)


async def _stream_turn(agent: Any, payload: str | list[Any], *, show_thoughts: bool) -> None:
    response = await agent.chat(payload)
    if show_thoughts and hasattr(response, "thoughts"):
        printed_header = False
        async for thought in response.thoughts:
            if not printed_header:
                print("\n[thoughts]", file=sys.stderr)
                printed_header = True
            print(thought, end="", flush=True, file=sys.stderr)
        if printed_header:
            print("\n[/thoughts]\n", file=sys.stderr)

    async for token in response:
        print(token, end="", flush=True)
    print()


async def run_print(prompt: str, options: RunOptions, session_store: SessionStore) -> int:
    """Execute a single prompt non-interactively and persist conversation ID and telemetry."""
    from google.antigravity import Agent

    files = merge_attachments(
        options.attachments,
        extract_inline_attachments(prompt, options.workspaces[0]),
    )
    payload = build_chat_payload(prompt, files)

    config = build_agent_config(options, session_store, interactive=False)
    recorder = LiteRTTurnMetricsRecorder() if options.backend == "litert" else None
    patch_ctx = litert_usage_patch(recorder) if recorder is not None else None

    if patch_ctx is not None:
        patch_ctx.__enter__()
    try:
        async with Agent(config=config) as agent:
            if recorder is not None:
                recorder.clear()
            tracker = SessionUsageTracker(initial=_UsageSnapshot.from_agent(agent))
            started = time.monotonic()
            status = "ok"
            try:
                await _stream_turn(agent, payload, show_thoughts=options.show_thoughts)
            except KeyboardInterrupt:
                status = "interrupted"
                raise
            except Exception:
                status = "error"
                raise
            finally:
                litert_metrics = recorder.drain() if recorder is not None else None
                tracker.record_turn(
                    agent,
                    time.monotonic() - started,
                    options,
                    session_store,
                    status=status,
                    litert_metrics=litert_metrics,
                )
    finally:
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)
    return 0


def _print_repl_help() -> None:
    print(
        "\nSlash commands:\n"
        "  /help            Show this help message\n"
        "  /attach <files>  Queue image/PDF files for the next prompt (or list queued)\n"
        "  /models          List available models for the active backend\n"
        "  /model [name]    List models or switch active model (starts a fresh conversation)\n"
        "  /status          Show current workspace, model, backend, conversation ID, and mode\n"
        "  /usage [--all]   Show last turn, session usage, and optional historical summary\n"
        "  /clear           Start a fresh conversation\n"
        "  /exit            Exit zerog (also /quit or Ctrl+D)\n"
    )


def _switch_model_options(options: RunOptions, requested: str) -> tuple[RunOptions | None, str]:
    """Resolve a new model name/path for the active backend and build fresh RunOptions."""
    if options.backend == "litert":
        resolved = resolve_litert_model(requested)
        if not Path(resolved.model_id).expanduser().is_file():
            return None, f"LiteRT model not found: {requested} (use /models to list local models)"
    else:
        ini_path = options.models_ini_path or find_models_ini(None, options.workspaces[0])
        resolved = resolve_model(requested, options.base_url, ini_path)

    updated = RunOptions(
        base_url=options.base_url,
        resolved_model=resolved,
        workspaces=options.workspaces,
        auto_approve=options.auto_approve,
        show_thoughts=options.show_thoughts,
        compaction_threshold=options.compaction_threshold,
        continue_last=False,
        conversation_id=None,
        search_provider=options.search_provider,
        backend=options.backend,
        litert_backend=options.litert_backend,
        image_config=options.image_config,
        mesh3d_config=options.mesh3d_config,
        audio_config=options.audio_config,
        hf_home=options.hf_home,
        models_home=options.models_home,
        models_ini_path=options.models_ini_path,
        default_model=options.default_model,
    )
    return updated, f"Switched model to {_display_model_name(updated)} (starting a new conversation)."


def _handle_slash_command(
    line: str,
    options: RunOptions,
    agent: Any,
    session_store: SessionStore,
    tracker: SessionUsageTracker | None = None,
) -> str:
    """Handle REPL slash command. Returns 'continue', 'clear', or 'exit'."""
    parts = line.strip().split()
    cmd = parts[0].lower()
    if cmd in ("/exit", "/quit"):
        return "exit"
    if cmd == "/help":
        _print_repl_help()
        return "continue"
    if cmd == "/clear":
        return "clear"
    if cmd == "/usage":
        show_all = "--all" in parts[1:] or "all" in parts[1:]
        active_tracker = tracker or SessionUsageTracker(initial=_UsageSnapshot.from_agent(agent))
        print(f"\n{_format_usage_report(active_tracker, options, session_store, show_all=show_all)}\n")
        return "continue"
    if cmd == "/status":
        conv_id = getattr(agent, "conversation_id", None) or "N/A"
        mode = "auto" if options.auto_approve else "ask"
        search_label = options.search_provider.name if options.search_provider else "disabled"
        image_label = (
            f"on ({options.image_config.preset})"
            if options.image_config and options.image_config.enabled
            else "off"
        )
        mesh3d_label = (
            f"on ({options.mesh3d_config.preset})"
            if options.mesh3d_config and options.mesh3d_config.enabled
            else "off"
        )
        audio_label = (
            f"on ({options.audio_config.preset})"
            if options.audio_config and options.audio_config.enabled
            else "off"
        )
        active_tracker = tracker or SessionUsageTracker(initial=_UsageSnapshot.from_agent(agent))
        if active_tracker.usage_reported_turns > 0:
            hit = _format_cache_rate(active_tracker.prompt, active_tracker.cached)
            tokens_line = (
                f"{active_tracker.total:,} (cached: {active_tracker.cached:,}, "
                f"hit: {hit}, turns: {active_tracker.turns})"
            )
        elif active_tracker.turns > 0:
            tokens_line = f"N/A (not reported by backend; turns: {active_tracker.turns})"
        else:
            tokens_line = "0 (no completed turns yet)"

        backend_line = (
            f"Backend: litert ({options.litert_backend})"
            if options.backend == "litert"
            else f"Base URL: {options.base_url}"
        )
        threshold = effective_compaction_threshold(options)
        model_line = (
            f"Model: {_display_model_name(options)} ({options.resolved_model.model_id})"
            if options.backend == "litert"
            else f"Model: {options.resolved_model.model_id} ({options.resolved_model.source})"
        )
        print(
            f"\n{model_line}\n"
            f"{backend_line}\n"
            f"Context: {options.resolved_model.ctx_size:,} (compaction: {threshold:,})\n"
            f"Workspace: {options.workspaces[0].resolve()}\n"
            f"Mode: {mode}\n"
            f"Web search: {search_label}\n"
            f"Image gen: {image_label}\n"
            f"3D gen: {mesh3d_label}\n"
            f"Audio gen: {audio_label}\n"
            f"Session tokens: {tokens_line}\n"
            f"Conversation ID: {conv_id}\n"
        )
        return "continue"
    if cmd in ("/models", "/model"):
        ini_path = options.models_ini_path or (
            find_models_ini(None, options.workspaces[0]) if options.backend != "litert" else None
        )
        catalog = collect_model_catalog(
            backend=options.backend,
            base_url=options.base_url,
            models_ini_path=ini_path,
            active_model=options.resolved_model.model_id,
            default_model=options.default_model,
            litert_backend=options.litert_backend,
        )
        print(f"\n{format_model_catalog(catalog, active_model=options.resolved_model.model_id)}\n")
        return "continue"

    print(f"Unknown command: {cmd}. Type /help for available commands.")
    return "continue"


async def run_repl(options: RunOptions, session_store: SessionStore) -> int:
    """Run an interactive streaming REPL session."""
    from google.antigravity import Agent

    history_file = session_store.data_dir / "history"
    session_store.ensure_dirs()
    if history_file.is_file():
        try:
            readline.read_history_file(str(history_file))
        except OSError:
            pass

    mode_label = "auto" if options.auto_approve else "ask"
    search_label = options.search_provider.name if options.search_provider else "off"
    target_label = (
        f"litert:{options.litert_backend}"
        if options.backend == "litert"
        else f"@ {options.base_url}"
    )
    print(
        f"zerog ({_display_model_name(options)} {target_label}) "
        f"[mode: {mode_label}, search: {search_label}] — type /help or /exit"
    )
    if options.backend != "litert" and not options.resolved_model.server_reachable:
        print(
            f"Warning: could not reach llama.cpp server at {options.base_url}. "
            "Start it with 'zerog server start' if needed.",
            file=sys.stderr,
        )

    current_options = options
    pending_attachments: list[Path] = list(options.attachments)
    recorder = LiteRTTurnMetricsRecorder() if options.backend == "litert" else None
    patch_ctx = litert_usage_patch(recorder) if recorder is not None else None

    if patch_ctx is not None:
        patch_ctx.__enter__()
    try:
        while True:
            config = build_agent_config(current_options, session_store, interactive=True)
            should_clear = False
            async with Agent(config=config) as agent:
                if recorder is not None:
                    recorder.clear()
                tracker = SessionUsageTracker(initial=_UsageSnapshot.from_agent(agent))
                while True:
                    try:
                        user_input = input("\nzerog> ").strip()
                    except EOFError:
                        print()
                        return 0
                    except KeyboardInterrupt:
                        print()
                        continue

                    if not user_input:
                        continue

                    if user_input.startswith("/"):
                        parts = user_input.split()
                        if parts[0].lower() == "/attach":
                            if len(parts) == 1:
                                if pending_attachments:
                                    print("Queued attachments:", ", ".join(str(p) for p in pending_attachments))
                                else:
                                    print("No attachments queued. Usage: /attach <path1> [path2 ...]")
                            else:
                                new_paths = [Path(p) for p in parts[1:]]
                                pending_attachments = merge_attachments(pending_attachments, new_paths)
                                print(f"Queued {len(pending_attachments)} attachment(s).")
                            continue

                        if parts[0].lower() == "/model" and len(parts) > 1:
                            requested_model = " ".join(parts[1:])
                            new_opts, msg = _switch_model_options(current_options, requested_model)
                            if new_opts is None:
                                print(msg, file=sys.stderr)
                            else:
                                print(msg)
                                pending_attachments.clear()
                                current_options = new_opts
                                should_clear = True
                                break
                            continue

                        action = _handle_slash_command(
                            user_input,
                            current_options,
                            agent,
                            session_store,
                            tracker=tracker,
                        )
                        if action == "exit":
                            return 0
                        if action == "clear":
                            print("Starting a new conversation.")
                            pending_attachments.clear()
                            current_options = RunOptions(
                                base_url=current_options.base_url,
                                resolved_model=current_options.resolved_model,
                                workspaces=current_options.workspaces,
                                auto_approve=current_options.auto_approve,
                                show_thoughts=current_options.show_thoughts,
                                compaction_threshold=current_options.compaction_threshold,
                                continue_last=False,
                                conversation_id=None,
                                search_provider=current_options.search_provider,
                                backend=current_options.backend,
                                litert_backend=current_options.litert_backend,
                                image_config=current_options.image_config,
                                mesh3d_config=current_options.mesh3d_config,
                                audio_config=current_options.audio_config,
                                hf_home=current_options.hf_home,
                                models_home=current_options.models_home,
                                models_ini_path=current_options.models_ini_path,
                                default_model=current_options.default_model,
                            )
                            should_clear = True
                            break
                        continue

                    try:
                        readline.write_history_file(str(history_file))
                    except OSError:
                        pass

                    turn_files = merge_attachments(
                        pending_attachments,
                        extract_inline_attachments(user_input, current_options.workspaces[0]),
                    )
                    try:
                        payload = build_chat_payload(user_input, turn_files)
                    except (FileNotFoundError, ValueError) as exc:
                        print(f"Attachment error: {exc}", file=sys.stderr)
                        pending_attachments.clear()
                        continue

                    if turn_files:
                        print(
                            f"[attaching {len(turn_files)} file(s): {', '.join(p.name for p in turn_files)}]",
                            file=sys.stderr,
                        )
                    pending_attachments.clear()

                    print()
                    if recorder is not None:
                        recorder.clear()
                    started = time.monotonic()
                    status = "ok"
                    try:
                        await _stream_turn(agent, payload, show_thoughts=current_options.show_thoughts)
                    except KeyboardInterrupt:
                        status = "interrupted"
                        print("\n[interrupted]", file=sys.stderr)
                    except Exception as exc:
                        status = "error"
                        print(f"\nError: {exc}", file=sys.stderr)
                    finally:
                        litert_metrics = recorder.drain() if recorder is not None else None
                        tracker.record_turn(
                            agent,
                            time.monotonic() - started,
                            current_options,
                            session_store,
                            status=status,
                            litert_metrics=litert_metrics,
                        )

            if not should_clear:
                break
    finally:
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)
    return 0
