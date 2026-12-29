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
    load_workspace_instructions,
)
from zerog.media import (
    make_generate_3d_tool,
    make_generate_audio_tool,
    make_generate_image_tool,
)
from zerog.models import ResolvedModel, fetch_server_models, ServerConnectionError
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


def compute_compaction_threshold(ctx_size: int, override: int | None) -> int:
    """Choose compaction token_threshold aligned with llama.cpp ctx-size."""
    if override is not None:
        return override
    # Leave ~30% headroom for system prompt, tool definitions, and generation.
    return max(8192, int(ctx_size * 0.7))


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


def build_agent_config(options: RunOptions, session_store: SessionStore, *, interactive: bool) -> Any:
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
    instructions = load_workspace_instructions(options.workspaces)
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
    policies = build_policies(auto_approve=options.auto_approve, interactive=interactive)

    # Suppress noisy internal google_genai.types warning emitted by SDK callable parsing.
    logging.getLogger("google_genai.types").setLevel(logging.ERROR)

    common_kwargs: dict[str, Any] = {
        "workspaces": [str(ws.resolve()) for ws in options.workspaces],
        "system_instructions": instructions,
        "compaction_config": types.CompactionConfig(token_threshold=threshold),
        "policies": policies,
        "save_dir": str(session_store.save_dir),
    }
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

    @classmethod
    def from_agent(cls, agent: Any) -> "_UsageSnapshot":
        conversation = getattr(agent, "conversation", None)
        usage = getattr(conversation, "total_usage", None) if conversation else None
        if usage is None:
            return cls()
        return cls(
            prompt=int(getattr(usage, "prompt_token_count", 0) or 0),
            cached=int(getattr(usage, "cached_content_token_count", 0) or 0),
            candidates=int(getattr(usage, "candidates_token_count", 0) or 0),
            thoughts=int(getattr(usage, "thoughts_token_count", 0) or 0),
            total=int(getattr(usage, "total_token_count", 0) or 0),
        )


def _record_turn_telemetry(
    agent: Any,
    prev: _UsageSnapshot,
    duration_s: float,
    options: RunOptions,
    session_store: SessionStore,
) -> _UsageSnapshot:
    curr = _UsageSnapshot.from_agent(agent)
    conv_id = getattr(agent, "conversation_id", None)
    if conv_id:
        session_store.set_last_conversation_id(options.workspaces[0], conv_id)
    session_store.append_telemetry(
        conversation_id=conv_id,
        model=options.resolved_model.model_id,
        workspace=options.workspaces[0],
        duration_s=duration_s,
        prompt_tokens=max(0, curr.prompt - prev.prompt),
        cached_tokens=max(0, curr.cached - prev.cached),
        candidates_tokens=max(0, curr.candidates - prev.candidates),
        thoughts_tokens=max(0, curr.thoughts - prev.thoughts),
        total_tokens=max(0, curr.total - prev.total),
        session_total_tokens=curr.total,
    )
    return curr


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
    async with Agent(config=config) as agent:
        prev_usage = _UsageSnapshot.from_agent(agent)
        started = time.monotonic()
        await _stream_turn(agent, payload, show_thoughts=options.show_thoughts)
        _record_turn_telemetry(agent, prev_usage, time.monotonic() - started, options, session_store)
    return 0


def _print_repl_help() -> None:
    print(
        "\nSlash commands:\n"
        "  /help            Show this help message\n"
        "  /attach <files>  Queue image/PDF files for the next prompt (or list queued)\n"
        "  /model           Show active model and list server models\n"
        "  /status          Show current workspace, model, conversation ID, and mode\n"
        "  /usage           Show cumulative token/cache usage and telemetry log path\n"
        "  /clear           Start a fresh conversation\n"
        "  /exit            Exit zerog (also /quit or Ctrl+D)\n"
    )


def _handle_slash_command(
    line: str,
    options: RunOptions,
    agent: Any,
    session_store: SessionStore,
) -> str:
    """Handle REPL slash command. Returns 'continue', 'clear', or 'exit'."""
    cmd = line.strip().split()[0].lower()
    if cmd in ("/exit", "/quit"):
        return "exit"
    if cmd == "/help":
        _print_repl_help()
        return "continue"
    if cmd == "/clear":
        return "clear"
    if cmd == "/usage":
        snap = _UsageSnapshot.from_agent(agent)
        print(
            f"\nSession usage:\n"
            f"  Prompt tokens:     {snap.prompt}\n"
            f"  Cached tokens:     {snap.cached}\n"
            f"  Candidates tokens: {snap.candidates}\n"
            f"  Thoughts tokens:   {snap.thoughts}\n"
            f"  Total tokens:      {snap.total}\n"
            f"  Telemetry log:     {session_store.telemetry_path}\n"
        )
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
        snap = _UsageSnapshot.from_agent(agent)
        print(
            f"\nModel: {options.resolved_model.model_id} ({options.resolved_model.source})\n"
            f"Base URL: {options.base_url}\n"
            f"Workspace: {options.workspaces[0].resolve()}\n"
            f"Mode: {mode}\n"
            f"Web search: {search_label}\n"
            f"Image gen: {image_label}\n"
            f"3D gen: {mesh3d_label}\n"
            f"Audio gen: {audio_label}\n"
            f"Session tokens: {snap.total} (cached: {snap.cached})\n"
            f"Conversation ID: {conv_id}\n"
        )
        return "continue"
    if cmd == "/model":
        print(f"\nActive model: {options.resolved_model.model_id}")
        try:
            models = fetch_server_models(options.base_url)
            for m in models:
                marker = "*" if m.status == "loaded" else "-"
                print(f"  {marker} {m.id} ({m.status})")
        except ServerConnectionError as exc:
            print(f"  (server unreachable: {exc})")
        print()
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
    print(
        f"zerog ({options.resolved_model.model_id} @ {options.base_url}) "
        f"[mode: {mode_label}, search: {search_label}] — type /help or /exit"
    )
    if not options.resolved_model.server_reachable:
        print(
            f"Warning: could not reach llama.cpp server at {options.base_url}. "
            "Start it with ./llama-launcher if needed.",
            file=sys.stderr,
        )

    current_options = options
    pending_attachments: list[Path] = list(options.attachments)
    while True:
        config = build_agent_config(current_options, session_store, interactive=True)
        should_clear = False
        async with Agent(config=config) as agent:
            prev_usage = _UsageSnapshot.from_agent(agent)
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

                    action = _handle_slash_command(user_input, current_options, agent, session_store)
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
                started = time.monotonic()
                await _stream_turn(agent, payload, show_thoughts=current_options.show_thoughts)
                prev_usage = _record_turn_telemetry(
                    agent,
                    prev_usage,
                    time.monotonic() - started,
                    current_options,
                    session_store,
                )

        if not should_clear:
            break
    return 0
