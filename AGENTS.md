# Agent Instructions: zerog

## Overview & Architecture Intent
`zerog` is a self-contained local agentic CLI harness built on the **Google Antigravity SDK** (`google-antigravity`), designed to run open, local models with an `agy`-like terminal experience on Linux.
- **Primary Package**: Python CLI in [`src/zerog/`](src/zerog/) with unit tests in [`tests/`](tests/) and packaging in [`pyproject.toml`](pyproject.toml), using only the Python standard library besides `google-antigravity`.
- **Supported Inference Backends**:
  - `openai` (default): Connects via `LocalOpenAIAgentConfig` to any OpenAI-compatible server (such as `llama.cpp`, Ollama, or LM Studio).
  - `litert`: Runs `.litertlm` checkpoints directly via `LiteRTAgentConfig` (`gpu` or `npu`).
- **Validated 16 GB VRAM Runtime**: [`backends/llama-cpp/`](backends/llama-cpp/) provides a tested `llama.cpp` Vulkan x86_64 setup (`llama-installer`, `llama-launcher`, `models.ini`, `llama-ping`, `llama-free`, `llama-verify`) as a turnkey local backend.

## Core Workflow
- **Install CLI**: `pipx install -e .`
- **Run Tests**: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
- **Manage Local `llama.cpp` Server**: `zerog server {install,start,ping,free,verify}` (delegates to [`backends/llama-cpp/`](backends/llama-cpp/)).
- **List Models**: `zerog models`
- **Interact**: `zerog` (interactive REPL) or `zerog -p "<prompt>"` (print mode).

## Key Components
- [`src/zerog/cli.py`](src/zerog/cli.py): Argument parser (`--model`, `--backend`, `--image`, `--search-provider`, `-p`, `-c`, `-r`, `models`, `server`).
- [`src/zerog/agent_runner.py`](src/zerog/agent_runner.py): Configures `LocalOpenAIAgentConfig` / `LiteRTAgentConfig`, streaming REPL/print loop, `/usage`, `/attach`, and per-turn telemetry.
- [`src/zerog/models.py`](src/zerog/models.py): `/v1/models` discovery and [`models.ini`](backends/llama-cpp/models.ini) alias resolution.
- [`src/zerog/context.py`](src/zerog/context.py): Workspace instructions (`AGENTS.md`/`GEMINI.md`), skills discovery, session persistence, and `telemetry.jsonl`.
- [`src/zerog/policies.py`](src/zerog/policies.py): Interactive `[y/N/a]` approval for mutating tools (`run_command`, `edit_file`, `create_file`).
- [`src/zerog/search.py`](src/zerog/search.py): Zero-dependency `search_web` tool auto-detecting Brave, Exa, Tavily, or SearXNG.
- [`src/zerog/attachments.py`](src/zerog/attachments.py): Multimodal image/PDF loader and `@file` extractor.
