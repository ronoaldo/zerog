# zerog

**zerog** is a lightweight, self-contained local agentic CLI harness built on the **Google Antigravity SDK** (`google-antigravity`), designed to bring an `agy`-like terminal workflow to open, locally hosted models.

It works with any OpenAI-compatible local server (`llama.cpp`, Ollama, LM Studio) as well as Google's on-device **LiteRT-LM** runtime, and ships with a validated **`llama.cpp` Vulkan backend setup for 16 GB+ VRAM GPUs** under [`backends/llama-cpp/`](backends/llama-cpp/).

## Features

- **Interactive REPL & Print Mode**: Streaming responses (`zerog`), single-shot execution (`zerog -p "..."`), readline history, and slash commands (`/help`, `/model`, `/status`, `/usage`, `/attach`, `/clear`, `/exit`).
- **Multiple Backends**:
  - `openai` (default): Connects via `LocalOpenAIAgentConfig` to `llama.cpp`, Ollama, or LM Studio, with automatic model discovery and alias resolution from `models.ini`.
  - `litert`: Runs `.litertlm` checkpoints directly via `LiteRTAgentConfig` (`--backend litert --litert-backend gpu|npu`).
- **Workspace Context & Sessions**: Automatically loads `AGENTS.md` / `GEMINI.md`, discovers local Agent Skills (`.agents/skills`, `.gemini/skills`), configures context compaction, and supports `-c/--continue` and `-r/--resume`.
- **Safety Policies**: Interactive `[y/N/a]` approval for `run_command`, `edit_file`, and `create_file` by default, or `--dangerously-skip-permissions` / `--mode auto`.
- **Agentic Web Search**: Auto-detects `BRAVE_API_KEY` / `BRAVE_SEARCH_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY`, or `ZEROG_SEARXNG_URL` (zero extra dependencies) and pairs `search_web` with `read_url_content`.
- **Multimodal & Telemetry**: Attach multiple images or PDFs via `--image` / `--attach`, `/attach`, or `@file`, and log per-turn token/cache metrics to `~/.local/share/zerog/telemetry.jsonl`.

## Installation

Install globally on Linux/Debian with `pipx`:

```bash
pipx install -e .
```

For optional LiteRT-LM support:

```bash
pipx install -e ".[litert]"
```

## Quick Start

1. **(Optional) Start the validated 16 GB VRAM `llama.cpp` backend**:
   ```bash
   zerog server install   # Install/update Vulkan x64 llama.cpp binaries
   zerog server start     # Start llama serve on http://127.0.0.1:1234
   ```
2. **List available models**:
   ```bash
   zerog models
   ```
3. **Start an interactive session or single-shot prompt**:
   ```bash
   zerog --model google-gemma-4-26b-a4b
   zerog -p "Explain backends/llama-cpp/llama-launcher"
   zerog --image screenshot.png -p "Summarize what is on screen"
   ```

## Local `llama.cpp` Backend (16 GB VRAM / Vulkan)

The [`backends/llama-cpp/`](backends/llama-cpp/) directory contains the standalone toolkit for Linux x86_64 GPUs (AMD Radeon, NVIDIA GeForce/RTX, Intel Arc) with **16 GB+ VRAM**:

- [`backends/llama-cpp/llama-installer`](backends/llama-cpp/llama-installer): Installs/updates pre-compiled `vulkan-x64` `llama.cpp` releases.
- [`backends/llama-cpp/llama-launcher`](backends/llama-cpp/llama-launcher): Runs `llama serve` on `127.0.0.1:1234` with `--webui-mcp-proxy` and [`models.ini`](backends/llama-cpp/models.ini) presets (`q8_0` KV cache, 100k context).
- [`backends/llama-cpp/llama-ping`](backends/llama-cpp/llama-ping), [`llama-free`](backends/llama-cpp/llama-free), [`llama-verify`](backends/llama-cpp/llama-verify): Throughput testing, VRAM unloading, and preset verification.

You can invoke them directly or via `zerog server {start,install,ping,free,verify}`.
