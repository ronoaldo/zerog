"""Command-line interface for zerog."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import subprocess
import sys

from zerog import __version__
from zerog.attachments import is_supported_attachment
from zerog.context import SessionStore
from zerog.models import (
    DEFAULT_BASE_URL,
    ResolvedModel,
    ServerConnectionError,
    fetch_server_models,
    find_llama_backend_dir,
    find_models_ini,
    parse_models_ini,
    resolve_model,
)
from zerog.search import SEARCH_PROVIDERS, detect_search_provider

DEFAULT_LITERT_MODEL = "~/.litert-lm/models/gemma4-26b/model.litertlm"

_SERVER_SCRIPTS = {
    "start": "llama-launcher",
    "install": "llama-installer",
    "ping": "llama-ping",
    "free": "llama-free",
    "verify": "llama-verify",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with agy-like flags and subcommands."""
    parser = argparse.ArgumentParser(
        prog="zerog",
        description="Local Antigravity-compatible CLI harness for llama.cpp.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-m",
        "--model",
        help="Model alias or section name (e.g. google-gemma-4-26b-a4b, qwen-3.6-35b).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ZEROG_BASE_URL", DEFAULT_BASE_URL),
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
        default=os.environ.get("ZEROG_SEARCH_PROVIDER", "auto"),
        help="Web search provider (default: auto-detect from env vars).",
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
        default=os.environ.get("ZEROG_BACKEND", "openai"),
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
    server_parser = subparsers.add_parser(
        "server",
        help="Manage the local llama.cpp 16GB VRAM backend (start, install, ping, free, verify).",
    )
    server_parser.add_argument(
        "server_action",
        choices=tuple(_SERVER_SCRIPTS),
        help="Action to delegate to backends/llama-cpp/.",
    )
    server_parser.add_argument(
        "server_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded to the underlying llama-* script.",
    )
    return parser


def _cmd_models(base_url: str, models_ini: Path | None) -> int:
    ini_path = find_models_ini(models_ini, Path.cwd())
    ini_specs = parse_models_ini(ini_path) if ini_path else []
    alias_by_section = {spec.section.lower(): spec.alias for spec in ini_specs if spec.alias}
    section_by_alias = {spec.alias.lower(): spec.section for spec in ini_specs if spec.alias}

    try:
        server_models = fetch_server_models(base_url)
    except ServerConnectionError as exc:
        print(f"Server offline ({exc})", file=sys.stderr)
        if ini_specs:
            print(f"\nModels defined in {ini_path}:")
            for spec in ini_specs:
                alias_str = f" (alias: {spec.alias})" if spec.alias else ""
                print(f"  - {spec.section}{alias_str} [ctx: {spec.ctx_size}]")
            return 0
        return 1

    print(f"Models on {base_url}:")
    for m in server_models:
        marker = "*" if m.status == "loaded" else "-"
        ctx = m.ctx_size or "N/A"
        extra = alias_by_section.get(m.id.lower()) or section_by_alias.get(m.id.lower())
        extra_str = f" <-> {extra}" if extra else ""
        print(f"  {marker} {m.id} [{m.status}, ctx={ctx}]{extra_str}")
    return 0


def _cmd_server(action: str, extra_args: list[str]) -> int:
    backend_dir = find_llama_backend_dir(Path.cwd())
    if backend_dir is None:
        print(
            "Could not locate backends/llama-cpp/ directory from current workspace or repo.",
            file=sys.stderr,
        )
        return 1
    script = backend_dir / _SERVER_SCRIPTS[action]
    completed = subprocess.run([str(script), *extra_args], cwd=str(backend_dir))
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for zerog."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "models":
        return _cmd_models(args.base_url, args.models_ini)
    if args.subcommand == "server":
        return _cmd_server(args.server_action, args.server_args)

    from zerog.agent_runner import RunOptions, run_print, run_repl

    cwd = Path.cwd().resolve()
    workspaces = [cwd, *[p.resolve() for p in args.add_dir]]
    if args.backend == "litert":
        model_path = args.model or os.environ.get("ZEROG_LITERT_MODEL", DEFAULT_LITERT_MODEL)
        resolved = ResolvedModel(
            model_id=model_path,
            source="litert",
            ctx_size=65536,
            server_reachable=True,
        )
    else:
        ini_path = find_models_ini(args.models_ini, cwd)
        resolved = resolve_model(args.model, args.base_url, ini_path)
    auto_approve = args.dangerously_skip_permissions or args.mode == "auto"

    try:
        search_provider = detect_search_provider(args.search_provider)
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
        base_url=args.base_url,
        resolved_model=resolved,
        workspaces=workspaces,
        auto_approve=auto_approve,
        show_thoughts=args.show_thoughts,
        compaction_threshold=args.compaction_threshold,
        continue_last=args.continue_last,
        conversation_id=args.conversation_id,
        search_provider=search_provider,
        attachments=tuple(attachments),
        backend=args.backend,
        litert_backend=args.litert_backend,
    )
    session_store = SessionStore()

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
