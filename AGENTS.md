# Agent Instructions: zerog

## Overview & Architecture Intent

`zerog` is a self-contained local agentic CLI harness built on the **Google Antigravity SDK** (`google-antigravity`), designed to run open, local models with an `agy`-like terminal experience on Linux.

- **Primary Package**: Python CLI in [`src/zerog/`](src/zerog/) with unit tests in [`tests/`](tests/) and packaging in [`pyproject.toml`](pyproject.toml), using only the Python standard library besides `google-antigravity`.
- **Supported Inference Backends**:
  - `openai` (default): Connects via `LocalOpenAIAgentConfig` to any OpenAI-compatible server (such as `llama.cpp`, Ollama, or LM Studio).
  - `litert`: Runs `.litertlm` checkpoints directly via `LiteRTAgentConfig` (`gpu` or `npu`).
- **Validated 16 GB VRAM Runtimes**:
  - [`backends/llama-cpp/`](backends/llama-cpp/): Tested `llama.cpp` Vulkan/ROCm x86_64 LLM server (`llama-installer`, `llama-launcher`, `models.ini`, `llama-ping`, `llama-free`, `llama-verify`). Grabs latest `bXXXX` build from `ggml-org/llama.cpp` by default (supports `stable` or pinned tags).
  - [`backends/sd-cpp/`](backends/sd-cpp/): On-demand `stable-diffusion.cpp` Vulkan/ROCm image generation (`sd-installer` from `leejet/stable-diffusion.cpp`, `sd-models.ini` tuned with `--offload-to-cpu`, `--diffusion-fa`, `--vae-tiling`; presets: `qwen-image-2.1` default, `qwen-image-2.1-edit`, `z-image-turbo`, `flux-schnell`; `sd-run`).
  - [`backends/trellis-cpp/`](backends/trellis-cpp/): On-demand `trellis.cpp` Vulkan/ROCm TRELLIS.2 3D mesh generation (`trellis-installer` from `pwilkin/trellis.cpp`, `trellis-presets.ini`: `trellis2-fast` 512³ untextured ~40s, `trellis2-balanced` 512³ PBR + hole-filling + xatlas UV + GPU QEM decimation ~150k faces ~2.5 min on RX 6800 XT ROCm, `trellis2-hq` 1024³ cascade PBR ~300k faces; `trellis-run`).
  - [`backends/audio-cpp/`](backends/audio-cpp/): On-demand `audio.cpp` Vulkan/ROCm VoxCPM2 speech/TTS generation (`audio-installer` from `0xShug0/audio.cpp`, `audio-models.ini` from `audio-cpp/audio.cpp-gguf`: `voxcpm2` default alias for `voxcpm2-q8_0.gguf` ~2.95 GB, `voxcpm2-q8`, `voxcpm2-f16` pointing to `voxcpm2-bf16.gguf` ~4.77 GB; upstream ships `q8_0`, `bf16`, and `orig`; `audio-run`).
- **Brand Assets**: Official monochrome keycap `0g` mark, horizontal lockups, and favicons live in [`assets/brand/`](assets/brand/).

## Backend Runtime Peculiarities

- **GPU Auto-Detection (ROCm & Vulkan)**: Installers pick **ROCm** when `/opt/rocm/lib` is present and fall back to **Vulkan** otherwise. On AMD RX 6800 XT (16 GB VRAM), ROCm is roughly **1.15×–2.6× faster** than Vulkan across LLM prompt processing, diffusion, and 3D PBR reconstruction.
  - **Debian 13+ (trixie) & ROCm**: Native ROCm builds from upstream `llama.cpp` and `stable-diffusion.cpp` target **ROCm 10+**; keep Vulkan otherwise.
  - **Override env vars**: `ZEROG_GPU_BACKEND` (global), `ZEROG_LLAMA_BACKEND`, `ZEROG_SD_BACKEND`, `ZEROG_TRELLIS_BACKEND`.
- **Binary Locations**: Prebuilt Linux x86_64 binaries install under `~/.local/share/{llama.cpp,sd.cpp,trellis.cpp,audio.cpp}/<tag>/` and symlink active executables into `~/.local/bin/`.
- **Media Model Directory Lookup Order** (for `sd`, `trellis`, `audio`):
  1. `$ZEROG_SD_MODELS_DIR` / `$ZEROG_TRELLIS_MODELS_DIR` / `$ZEROG_AUDIO_MODELS_DIR`
  2. `$ZEROG_MODELS_HOME/<kind>` when `ZEROG_MODELS_HOME` is set (falling back at runtime to `${XDG_DATA_HOME:-~/.local/share}/zerog/models/<kind>` if that legacy directory already exists)
  3. `${XDG_DATA_HOME:-~/.local/share}/zerog/models/<kind>`
- **VRAM Unloading**: Before invoking `sd-cli`, `trellis-cli`, or `audiocpp_cli`, `zerog` checks `GET /v1/models` on `llama-server` and sends `POST /models/unload` for loaded models (skipped via `--no-unload` / `--no-unload-llm` or `auto_unload_llm = false`).
- **VoxCPM2 Prompt Formatting**:
  - Voice Design prepends `(<control>)<text>` with **no space** after `)`.
  - Continuation / Ultimate Voice Cloning (`--ref-audio` + `--ref-text`) **cannot** be combined with `--control`.
- **Token & Path Forwarding**: `[tokens]` (`hf_token`, `github_token`) and `[defaults]` (`hf_home`, `models_home`) from `config.toml` are forwarded as `HF_TOKEN`, `GITHUB_TOKEN`, `HF_HOME`, and `ZEROG_MODELS_HOME` to backend scripts without overwriting values already exported in the shell.
- **Search Env Vars**: `search_web` checks `BRAVE_API_KEY` / `BRAVE_SEARCH_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY`, and `ZEROG_SEARXNG_URL` / `SEARXNG_URL` (plus `[search]` in `config.toml`).
- **Config Security**: `zerog` warns when `config.toml` has permissions looser than `0600`.
- **State & Discovery Paths**:
  - Workspace instructions: `AGENTS.md` and `GEMINI.md` in workspace directories.
  - Agent Skills: `.agents/skills` and `.gemini/skills` (both inside the project and under `~`).
  - Sessions: `~/.local/share/zerog/sessions`.
  - Telemetry: `~/.local/share/zerog/telemetry.jsonl`.

## Core Workflow

- **Install CLI**: `pipx install -e .`
- **Run Tests**: `PYTHONPATH=src python3 -m unittest discover -s tests -v`
- **Configure**: `zerog config {init,check,path}` (`~/.config/zerog/config.toml`, `0600` permissions, `CLI > env > config.toml > defaults`).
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

## Research & Tuning Notes

- [`docs/fable-5-optimizations.md`](docs/fable-5-optimizations.md): Initial RX 6800 XT tuning (`models.ini` safe/OBS vs `-performance` profiles for Gemma 4 26B A4B and Qwen 3.6 35B A3B).
- [`docs/qwen4-and-sampling-notes.md`](docs/qwen4-and-sampling-notes.md): Qwen 4 35B A3B engram `mmap` lazy offloading, `image-min-tokens = 1024`, and sampling temperature fix in `llama-ping`/`llama-verify`.
- [`docs/muse-glimmer-notes.md`](docs/muse-glimmer-notes.md): Muse Glimmer 1.5 30B evaluation (VRAM peaks, CPU vision `no-mmproj-offload`, `ctx-size` scaling, and DFlash-2 speculative decoding).
