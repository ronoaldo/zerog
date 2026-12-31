"""Command-line interface for zerog."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from zerog import __version__
from zerog.attachments import is_supported_attachment
from zerog.config import (
    DEFAULT_MEDIA_OUTPUT_DIR,
    ZerogConfig,
    apply_token_env_defaults,
    default_config_path,
    format_config_summary,
    init_config_file,
    load_config,
    resolve_value,
)
from zerog.context import SessionStore, aggregate_telemetry, format_telemetry_summary
from zerog.media import (
    MediaResult,
    find_backend_script,
    run_3d_generation,
    run_audio_generation,
    run_image_generation,
)
from zerog.models import (
    DEFAULT_BASE_URL,
    DEFAULT_LITERT_MODEL,
    collect_model_catalog,
    find_llama_backend_dir,
    find_models_ini,
    format_model_catalog,
    resolve_litert_model,
    resolve_model,
)
from zerog.search import SEARCH_PROVIDERS, detect_search_provider
from zerog.status import collect_status, format_status

_SERVER_SCRIPTS = {
    "start": "llama-launcher",
    "install": "llama-installer",
    "ping": "llama-ping",
    "free": "llama-free",
    "verify": "llama-verify",
}

_MEDIA_SERVER_BACKENDS: dict[str, tuple[str, dict[str, str]]] = {
    "sd": ("sd-cpp", {"install": "sd-installer", "run": "sd-run"}),
    "trellis": ("trellis-cpp", {"install": "trellis-installer", "run": "trellis-run"}),
    "audio": ("audio-cpp", {"install": "audio-installer", "run": "audio-run"}),
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with agy-like flags and subcommands."""
    parser = argparse.ArgumentParser(
        prog="zerog",
        description="Local Antigravity-compatible CLI harness for llama.cpp.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.toml (overrides ZEROG_CONFIG and XDG_CONFIG_HOME).",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Model alias or section name (e.g. google-gemma-4-26b-a4b, qwen-3.6-35b).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible server base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--models-ini",
        type=Path,
        default=None,
        help="Path to models.ini for alias resolution.",
    )
    parser.add_argument(
        "--add-dir",
        action="append",
        default=[],
        type=Path,
        help="Additional directory to include in the workspace (repeatable).",
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="print_prompt",
        metavar="PROMPT",
        help="Run a single prompt non-interactively and print the response.",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        help="Continue the most recent conversation for the current workspace.",
    )
    parser.add_argument(
        "-r",
        "--resume",
        "--conversation",
        dest="conversation_id",
        help="Resume a previous conversation by ID.",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        action="store_true",
        help="Auto-approve all tool permission requests without prompting.",
    )
    parser.add_argument(
        "--mode",
        choices=("ask", "auto"),
        default="ask",
        help="Tool permission mode (default: ask).",
    )
    parser.add_argument(
        "--show-thoughts",
        action="store_true",
        help="Stream model thoughts to stderr before the final response.",
    )
    parser.add_argument(
        "--compaction-threshold",
        type=int,
        default=None,
        help="Override conversation compaction token threshold.",
    )
    parser.add_argument(
        "--search-provider",
        choices=SEARCH_PROVIDERS,
        default=None,
        help="Web search provider (default: auto-detect from env vars or config.toml).",
    )
    parser.add_argument(
        "--image",
        "--attach",
        dest="attachments",
        action="append",
        default=[],
        type=Path,
        help="Attach an image or PDF file to the prompt (repeatable).",
    )
    parser.add_argument(
        "--backend",
        choices=("openai", "litert"),
        default=None,
        help="Inference backend: openai (llama.cpp/Ollama/LM Studio) or litert (Google LiteRT-LM).",
    )
    parser.add_argument(
        "--litert-backend",
        choices=("gpu", "npu"),
        default="gpu",
        help="Hardware backend when --backend litert is used (default: gpu).",
    )

    subparsers = parser.add_subparsers(dest="subcommand")
    subparsers.add_parser("models", help="List available local models from server and models.ini.")
    subparsers.add_parser(
        "status",
        help="Show zerog version, config, HF_HOME, ZEROG_MODELS_HOME, backends, and tools.",
    )
    stats_parser = subparsers.add_parser(
        "stats",
        aliases=["usage"],
        help="Show aggregated token, cache, and throughput stats from telemetry.jsonl.",
    )
    stats_parser.add_argument(
        "--backend",
        dest="stats_backend",
        choices=("openai", "litert"),
        default=None,
        help="Filter telemetry records by backend.",
    )
    stats_parser.add_argument(
        "--model",
        dest="stats_model",
        default=None,
        help="Filter telemetry records by model name/alias substring.",
    )
    stats_parser.add_argument(
        "--json",
        dest="stats_json",
        action="store_true",
        help="Output aggregated stats as JSON.",
    )

    server_parser = subparsers.add_parser(
        "server",
        help="Manage local backends (llama.cpp, sd, trellis, audio).",
    )
    server_parser.add_argument(
        "server_action",
        choices=(*_SERVER_SCRIPTS, *_MEDIA_SERVER_BACKENDS),
        help="Action for llama.cpp (start|install|ping|free|verify) or media backend (sd|trellis|audio).",
    )
    server_parser.add_argument(
        "server_args",
        nargs=argparse.REMAINDER,
        help="Sub-action/arguments forwarded to the underlying backend script.",
    )

    config_parser = subparsers.add_parser(
        "config",
        help="Initialize or inspect ~/.config/zerog/config.toml.",
    )
    config_sub = config_parser.add_subparsers(dest="config_action", required=True)
    config_init = config_sub.add_parser("init", help="Write a starter config.toml with 0600 permissions.")
    config_init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing config.toml file.",
    )
    config_sub.add_parser("path", help="Print the resolved config.toml path.")
    config_sub.add_parser("check", help="Validate config.toml and print masked effective values.")

    image_parser = subparsers.add_parser(
        "image",
        help="Generate or edit an image on-demand via stable-diffusion.cpp.",
    )
    image_parser.add_argument("prompt", help="Text prompt describing the image to generate.")
    image_parser.add_argument("-o", "--output", type=Path, default=None, help="Output PNG path.")
    image_parser.add_argument("--preset", default=None, help="Preset from sd-models.ini.")
    image_parser.add_argument("--width", type=int, default=512, help="Image width in pixels (default: 512).")
    image_parser.add_argument("--height", type=int, default=512, help="Image height in pixels (default: 512).")
    image_parser.add_argument("--steps", type=int, default=None, help="Inference step count.")
    image_parser.add_argument("--init-img", type=Path, default=None, help="Input image for editing.")
    image_parser.add_argument(
        "--no-unload",
        action="store_true",
        help="Skip unloading llama.cpp VRAM before running image generation.",
    )

    mesh_parser = subparsers.add_parser(
        "3d",
        help="Generate a 3D mesh (.glb) from an image via trellis.cpp.",
    )
    mesh_parser.add_argument("input_image", type=Path, help="Input image path.")
    mesh_parser.add_argument("-o", "--output", type=Path, default=None, help="Output GLB path.")
    mesh_parser.add_argument("--preset", default=None, help="Preset from trellis-presets.ini.")
    mesh_parser.add_argument("--faces", type=int, default=None, help="Target decimated face count.")
    mesh_parser.add_argument("--resolution", type=int, default=None, help="Voxel grid resolution.")
    mesh_parser.add_argument("--no-pbr", action="store_true", help="Disable PBR texture baking.")
    mesh_parser.add_argument(
        "--no-unload",
        action="store_true",
        help="Skip unloading llama.cpp VRAM before running 3D generation.",
    )

    audio_parser = subparsers.add_parser(
        "audio",
        help="Generate speech audio (.wav) via audio.cpp (VoxCPM2 TTS, voice design, cloning).",
    )
    audio_parser.add_argument("text", help="Text to synthesize into speech.")
    audio_parser.add_argument("-o", "--output", type=Path, default=None, help="Output WAV path.")
    audio_parser.add_argument("-p", "--preset", default=None, help="Preset from audio-models.ini.")
    audio_parser.add_argument(
        "--control",
        "--voice",
        dest="control",
        default=None,
        help="Voice design or style control description (prepended as '(<control>)<text>').",
    )
    audio_parser.add_argument(
        "--ref-audio",
        type=Path,
        default=None,
        help="Reference WAV audio path for voice cloning.",
    )
    audio_parser.add_argument(
        "--ref-text",
        default=None,
        help="Transcript of --ref-audio for continuation cloning (cannot be combined with --control).",
    )
    audio_parser.add_argument("--steps", type=int, default=None, help="Inference step count.")
    audio_parser.add_argument("--cfg", type=float, default=None, help="Guidance scale (CFG).")
    audio_parser.add_argument(
        "--no-unload-llm",
        "--no-unload",
        dest="no_unload_llm",
        action="store_true",
        help="Skip unloading llama.cpp VRAM before running audio generation.",
    )
    audio_parser.add_argument(
        "--base-url",
        dest="audio_base_url",
        default=None,
        help="Override OpenAI-compatible server base URL for VRAM unloading.",
    )
    audio_parser.add_argument(
        "--binary",
        default=None,
        help="Override audio-run or audiocpp_cli executable path.",
    )

    web_parser = subparsers.add_parser(
        "web",
        help="Start the slim local Web UI (threads, streaming chat, stats, and status).",
    )
    web_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    web_parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="TCP port to listen on (default: 8080).",
    )
    web_parser.add_argument(
        "--open",
        dest="web_open",
        action="store_true",
        help="Open the Web UI URL in your default browser on startup.",
    )
    web_parser.add_argument(
        "--token",
        dest="web_token",
        default=None,
        help="Optional access token required to view and call the Web UI API.",
    )

    return parser


def _default_media_output(output_dir: str, prefix: str, ext: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return Path(output_dir).expanduser() / f"{prefix}_{stamp}.{ext}"


def _report_media_result(result: MediaResult) -> int:
    if result.unloaded_models:
        print(f"Unloaded LLM models from VRAM: {', '.join(result.unloaded_models)}")
    if result.ok:
        print(result.message)
        return 0
    print(result.message, file=sys.stderr)
    return 1


def _cmd_models(
    base_url: str,
    models_ini: Path | None,
    *,
    backend: str = "openai",
    litert_backend: str = "gpu",
    default_model: str | None = None,
) -> int:
    ini_path = find_models_ini(models_ini, Path.cwd()) if backend != "litert" else None
    catalog = collect_model_catalog(
        backend=backend,
        base_url=base_url,
        models_ini_path=ini_path,
        default_model=default_model,
        litert_backend=litert_backend,
    )
    rendered = format_model_catalog(catalog)
    if not catalog.server_reachable:
        print(rendered, file=sys.stderr if not catalog.entries else sys.stdout)
        return 0 if catalog.entries else 1
    print(rendered)
    return 0


def _cmd_server(action: str, extra_args: list[str], cfg: ZerogConfig) -> int:
    env = apply_token_env_defaults(cfg)

    if action in _MEDIA_SERVER_BACKENDS:
        backend_dir_name, sub_scripts = _MEDIA_SERVER_BACKENDS[action]
        if not extra_args or extra_args[0] not in sub_scripts:
            choices = "|".join(sub_scripts)
            print(
                f"Usage: zerog server {action} {{{choices}}} [args...]",
                file=sys.stderr,
            )
            return 2
        script_name = sub_scripts[extra_args[0]]
        script = find_backend_script(backend_dir_name, script_name, Path.cwd())
        if script is None:
            print(
                f"Could not locate backends/{backend_dir_name}/{script_name} from current workspace or repo.",
                file=sys.stderr,
            )
            return 1
        completed = subprocess.run(
            [str(script), *extra_args[1:]],
            cwd=str(script.parent),
            env=env,
        )
        return completed.returncode

    backend_dir = find_llama_backend_dir(Path.cwd())
    if backend_dir is None:
        print(
            "Could not locate backends/llama-cpp/ directory from current workspace or repo.",
            file=sys.stderr,
        )
        return 1
    script = backend_dir / _SERVER_SCRIPTS[action]
    completed = subprocess.run([str(script), *extra_args], cwd=str(backend_dir), env=env)
    return completed.returncode


def _cmd_image(args: argparse.Namespace, cfg: ZerogConfig, base_url: str) -> int:
    output_path = (
        args.output.expanduser()
        if args.output is not None
        else _default_media_output(cfg.image.output_dir, "image", "png")
    )
    init_img = args.init_img.expanduser() if args.init_img is not None else None
    result = run_image_generation(
        args.prompt,
        output_path,
        preset=args.preset or cfg.image.preset,
        width=args.width,
        height=args.height,
        steps=args.steps,
        input_image=init_img,
        base_url=base_url,
        auto_unload_llm=False if args.no_unload else cfg.image.auto_unload_llm,
        binary=cfg.image.binary,
        cwd=Path.cwd().resolve(),
        env=apply_token_env_defaults(cfg),
    )
    return _report_media_result(result)


def _cmd_3d(args: argparse.Namespace, cfg: ZerogConfig, base_url: str) -> int:
    output_path = (
        args.output.expanduser()
        if args.output is not None
        else _default_media_output(cfg.mesh3d.output_dir, "mesh", "glb")
    )
    result = run_3d_generation(
        args.input_image.expanduser(),
        output_path,
        preset=args.preset or cfg.mesh3d.preset,
        faces=args.faces,
        resolution=args.resolution,
        pbr=not args.no_pbr,
        base_url=base_url,
        auto_unload_llm=False if args.no_unload else cfg.mesh3d.auto_unload_llm,
        binary=cfg.mesh3d.binary,
        cwd=Path.cwd().resolve(),
        env=apply_token_env_defaults(cfg),
    )
    return _report_media_result(result)


def _cmd_audio(args: argparse.Namespace, cfg: ZerogConfig, base_url: str) -> int:
    output_dir = cfg.audio.output_dir or DEFAULT_MEDIA_OUTPUT_DIR
    output_path = (
        args.output.expanduser()
        if args.output is not None
        else _default_media_output(output_dir, "audio", "wav")
    )
    ref_audio = args.ref_audio.expanduser() if args.ref_audio is not None else None
    effective_base_url = args.audio_base_url or base_url
    result = run_audio_generation(
        args.text,
        output_path,
        preset=args.preset or cfg.audio.preset,
        control=args.control,
        ref_audio=ref_audio,
        ref_text=args.ref_text,
        steps=args.steps if args.steps is not None else cfg.audio.steps,
        cfg=args.cfg if args.cfg is not None else cfg.audio.cfg,
        base_url=effective_base_url,
        auto_unload_llm=False if args.no_unload_llm else cfg.audio.auto_unload_llm,
        binary=args.binary or cfg.audio.binary,
        cwd=Path.cwd().resolve(),
        env=apply_token_env_defaults(cfg),
    )
    return _report_media_result(result)


def _cmd_status(cfg: ZerogConfig, base_url: str, search_provider: str) -> int:
    report = collect_status(cfg, base_url=base_url, search_provider=search_provider)
    print(format_status(report))
    return 0


def _cmd_stats(
    *,
    backend: str | None = None,
    model_filter: str | None = None,
    as_json: bool = False,
) -> int:
    store = SessionStore()
    records = store.load_telemetry()
    if as_json:
        summary = aggregate_telemetry(records, backend=backend, model_filter=model_filter)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    lines = format_telemetry_summary(records, backend=backend, model_filter=model_filter)
    print("\n".join(lines))
    print(f"Telemetry log: {store.telemetry_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for zerog."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "config":
        if args.config_action == "path":
            resolved_cfg_path = (
                args.config.expanduser() if args.config is not None else default_config_path()
            )
            print(resolved_cfg_path)
            return 0
        if args.config_action == "init":
            try:
                created = init_config_file(args.config, force=args.force)
            except FileExistsError as exc:
                print(f"{exc} (use --force to overwrite)", file=sys.stderr)
                return 1
            print(f"Created config file: {created}")
            return 0

    try:
        cfg = load_config(args.config)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    for warning in cfg.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    if args.subcommand == "config" and args.config_action == "check":
        print(format_config_summary(cfg))
        return 0

    base_url = str(
        resolve_value(args.base_url, ("ZEROG_BASE_URL",), cfg.defaults.base_url, DEFAULT_BASE_URL)
    )

    search_provider_name = str(
        resolve_value(
            args.search_provider,
            ("ZEROG_SEARCH_PROVIDER",),
            cfg.search.provider,
            "auto",
        )
    )

    backend = str(resolve_value(args.backend, ("ZEROG_BACKEND",), cfg.defaults.backend, "openai"))
    if backend not in ("openai", "litert"):
        print(f"Configuration error: Unsupported backend '{backend}'.", file=sys.stderr)
        return 2

    if args.subcommand == "models":
        default_model = (
            resolve_value(args.model, ("ZEROG_LITERT_MODEL",), cfg.defaults.litert_model, DEFAULT_LITERT_MODEL)
            if backend == "litert"
            else resolve_value(args.model, ("ZEROG_MODEL",), cfg.defaults.model, None)
        )
        return _cmd_models(
            base_url,
            args.models_ini,
            backend=backend,
            litert_backend=args.litert_backend,
            default_model=str(default_model) if default_model else None,
        )
    if args.subcommand == "status":
        return _cmd_status(cfg, base_url, search_provider_name)
    if args.subcommand in ("stats", "usage"):
        return _cmd_stats(
            backend=args.stats_backend,
            model_filter=args.stats_model,
            as_json=args.stats_json,
        )
    if args.subcommand == "server":
        return _cmd_server(args.server_action, args.server_args, cfg)
    if args.subcommand == "image":
        return _cmd_image(args, cfg, base_url)
    if args.subcommand == "3d":
        return _cmd_3d(args, cfg, base_url)
    if args.subcommand == "audio":
        return _cmd_audio(args, cfg, base_url)

    from zerog.agent_runner import RunOptions, run_print, run_repl

    cwd = Path.cwd().resolve()
    workspaces = [cwd, *[p.resolve() for p in args.add_dir]]
    ini_path: Path | None = None
    if backend == "litert":
        default_model = str(
            resolve_value(
                None,
                ("ZEROG_LITERT_MODEL",),
                cfg.defaults.litert_model,
                DEFAULT_LITERT_MODEL,
            )
        )
        model_ref = str(
            resolve_value(
                args.model,
                ("ZEROG_LITERT_MODEL",),
                cfg.defaults.litert_model,
                DEFAULT_LITERT_MODEL,
            )
        )
        resolved = resolve_litert_model(model_ref)
    else:
        default_model = resolve_value(None, ("ZEROG_MODEL",), cfg.defaults.model, None)
        requested_model = resolve_value(args.model, ("ZEROG_MODEL",), cfg.defaults.model, None)
        ini_path = find_models_ini(args.models_ini, cwd)
        resolved = resolve_model(requested_model, base_url, ini_path)
    auto_approve = args.dangerously_skip_permissions or args.mode == "auto"

    try:
        search_provider = detect_search_provider(search_provider_name, search_config=cfg.search)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    attachments: list[Path] = []
    for raw_path in args.attachments:
        resolved_path = raw_path.expanduser().resolve()
        if not resolved_path.is_file():
            print(f"Attachment not found: {raw_path}", file=sys.stderr)
            return 2
        if not is_supported_attachment(resolved_path):
            print(f"Unsupported attachment type: {raw_path}", file=sys.stderr)
            return 2
        attachments.append(resolved_path)

    options = RunOptions(
        base_url=base_url,
        resolved_model=resolved,
        workspaces=workspaces,
        auto_approve=auto_approve,
        show_thoughts=args.show_thoughts,
        compaction_threshold=args.compaction_threshold,
        continue_last=args.continue_last,
        conversation_id=args.conversation_id,
        search_provider=search_provider,
        attachments=tuple(attachments),
        backend=backend,
        litert_backend=args.litert_backend,
        image_config=cfg.image,
        mesh3d_config=cfg.mesh3d,
        audio_config=cfg.audio,
        hf_home=cfg.defaults.hf_home,
        models_home=cfg.defaults.models_home,
        models_ini_path=ini_path,
        default_model=str(default_model) if default_model else None,
    )
    session_store = SessionStore()

    if args.subcommand == "web":
        from zerog.web import serve_web
        from zerog.web_runtime import WebSessionManager

        web_options = options
        if web_options.conversation_id is None and web_options.continue_last:
            last_id = session_store.get_last_conversation_id(workspaces[0])
            if last_id:
                web_options = replace(
                    options,
                    continue_last=False,
                    conversation_id=last_id,
                )
        manager = WebSessionManager(web_options, session_store)
        try:
            return serve_web(
                manager=manager,
                config=cfg,
                search_provider_name=search_provider_name,
                host=args.host,
                port=args.port,
                open_browser=args.web_open,
                token=args.web_token,
            )
        except OSError as exc:
            print(f"Web UI server error: {exc}", file=sys.stderr)
            return 1

    try:
        if args.print_prompt is not None:
            return asyncio.run(run_print(args.print_prompt, options, session_store))
        return asyncio.run(run_repl(options, session_store))
    except KeyboardInterrupt:
        return 130
    except ImportError as exc:
        print(
            f"Missing dependency: {exc}. Install google-antigravity via pipx/pip.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
