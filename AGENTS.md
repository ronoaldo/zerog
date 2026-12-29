# Agent Instructions: zerog

## Overview & Architecture Intent
`zerog` is a self-contained local agentic CLI harness built on the **Google Antigravity SDK** (`google-antigravity`), designed to run open, local models with an `agy`-like terminal experience on Linux.
- **Primary Package**: Python CLI in [`src/zerog/`](src/zerog/) with unit tests in [`tests/`](tests/) and packaging in [`pyproject.toml`](pyproject.toml), using only the Python standard library besides `google-antigravity`.
- **Supported Inference Backends**:
  - `openai` (default): Connects via `LocalOpenAIAgentConfig` to any OpenAI-compatible server (such as `llama.cpp`, Ollama, or LM Studio).
  - `litert`: Runs `.litertlm` checkpoints directly via `LiteRTAgentConfig` (`gpu` or `npu`).
- **Validated 16 GB VRAM Runtimes**:
  - [`backends/llama-cpp/`](backends/llama-cpp/): Tested `llama.cpp` Vulkan x86_64 LLM server (`llama-installer`, `llama-launcher`, `models.ini`, `llama-ping`, `llama-free`, `llama-verify`).
  - [`backends/sd-cpp/`](backends/sd-cpp/): On-demand `stable-diffusion.cpp` Vulkan image generation (`sd-installer`, `sd-models.ini` with `qwen-image-2.1`, `sd-run`).
  - [`backends/trellis-cpp/`](backends/trellis-cpp/): On-demand `trellis.cpp` Vulkan TRELLIS.2 3D mesh generation (`trellis-installer`, `trellis-presets.ini` with `trellis2-balanced` PBR + mesh refinement, `trellis-run`).
  - [`backends/audio-cpp/`](backends/audio-cpp/): On-demand `audio.cpp` Vulkan VoxCPM2 speech/TTS generation (`audio-installer`, `audio-models.ini` with `voxcpm2`, `voxcpm2-q8`, `voxcpm2-f16`, `audio-run`).

## Core Workflow
- **Install CLI**: `pipx install -e .`
- **Run Tests**: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
- **Configure**: `zerog config {init,check,path}` (`~/.config/zerog/config.toml`, `0600` permissions, `CLI > env > config.toml > defaults`, including optional `[defaults] hf_home` for `HF_HOME` and `[defaults] models_home` for `ZEROG_MODELS_HOME`).
- **Inspect Status**: `zerog status` (reports `zerog` version, config path/warnings, `HF_HOME`, `ZEROG_MODELS_HOME`, and `sd`/`trellis`/`audio` model dirs, installed backends with symlink targets/versions/flavors, `llama.cpp` server reachability, search, and media tools).
- **Manage Local Backends**: `zerog server {install,start,ping,free,verify}` (`llama.cpp`), `zerog server sd ...` (`sd.cpp`), `zerog server trellis ...` (`trellis.cpp`), `zerog server audio ...` (`audio.cpp`).
- **List Models**: `zerog models`
- **Generate Media**: `zerog image "<prompt>"`, `zerog 3d <image>`, and `zerog audio "<text>"` (auto-unloads `llama.cpp` VRAM before running).
- **Interact**: `zerog` (interactive REPL) or `zerog -p "<prompt>"` (print mode).

## Key Components
- [`src/zerog/cli.py`](src/zerog/cli.py): Argument parser (`--model`, `--backend`, `--image`, `--search-provider`, `-p`, `-c`, `-r`, `status`, `models`, `config`, `server`, `image`, `3d`, `audio`).
- [`src/zerog/status.py`](src/zerog/status.py): Collects and formats `zerog status` diagnostics (config, `HF_HOME`/`ZEROG_MODELS_HOME`/model dirs, backend binaries, ROCm/Vulkan flavors, server status, tools).
- [`src/zerog/config.py`](src/zerog/config.py): XDG `config.toml` loader (`tomllib`), `CLI > env > config > default` precedence, `0600` checks, `[image]`/`[mesh3d]`/`[audio]` sections, and `HF_TOKEN`/`GITHUB_TOKEN`/`HF_HOME`/`ZEROG_MODELS_HOME` env forwarding.
- [`src/zerog/agent_runner.py`](src/zerog/agent_runner.py): Configures `LocalOpenAIAgentConfig` / `LiteRTAgentConfig`, registers `search_web`, `generate_image`, `generate_3d`, and `generate_audio` tools, REPL/print loop, `/usage`, `/attach`, and telemetry.
- [`src/zerog/media.py`](src/zerog/media.py): On-demand `sd-run` / `trellis-run` / `audio-run` orchestration, `unload_llama_vram` (`POST /models/unload`), and `make_generate_image_tool` / `make_generate_3d_tool` / `make_generate_audio_tool`.
- [`src/zerog/models.py`](src/zerog/models.py): `/v1/models` discovery and [`models.ini`](backends/llama-cpp/models.ini) alias resolution.
- [`src/zerog/context.py`](src/zerog/context.py): Workspace instructions (`AGENTS.md`/`GEMINI.md`), skills discovery, session persistence, and `telemetry.jsonl`.
- [`src/zerog/policies.py`](src/zerog/policies.py): Interactive `[y/N/a]` approval for mutating tools (`run_command`, `edit_file`, `create_file`).
- [`src/zerog/search.py`](src/zerog/search.py): Zero-dependency `search_web` tool auto-detecting Brave, Exa, Tavily, or SearXNG (with `SearchConfig` fallback).
- [`src/zerog/attachments.py`](src/zerog/attachments.py): Multimodal image/PDF loader and `@file` extractor.
