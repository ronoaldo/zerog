# zerog

`zerog` is a terminal coding agent built on the `google-antigravity` SDK for running open models locally on Linux. It talks to `llama.cpp` (or Ollama, LM Studio, or local `.litertlm` checkpoints via LiteRT-LM) and includes optional on-demand image, 3D asset, and speech/audio generation.

I built it for my own daily workflow on a 16 GB Vulkan GPU (AMD/NVIDIA/Intel). Instead of juggling Conda environments, PyTorch wheels, or keeping heavy inference servers permanently parked in VRAM, `zerog` stays pure Python stdlib on top of `google-antigravity` and delegates inference to standalone C++/GGML Vulkan binaries.

## Quick Start

Install `zerog` globally with `pipx`:

```bash
pipx install -e .
```

If you also want to run `.litertlm` models directly on-device via Google LiteRT-LM:

```bash
pipx install -e ".[litert]"
```

Next, create your config file, install `llama.cpp`, and start the local server:

```bash
zerog config init       # creates ~/.config/zerog/config.toml (mode 0600)
zerog server install    # downloads the latest Vulkan x64 llama.cpp build
zerog server start      # runs llama serve on http://127.0.0.1:1234
```

In another terminal, check your setup, list configured models, and start chatting:

```bash
zerog status
zerog models
zerog
```

## Installing and Managing Backends

`zerog server` wraps the installer and helper scripts under [`backends/`](backends/). Each backend downloads prebuilt Linux x86_64 binaries into `~/.local/share/` and symlinks the active executables into `~/.local/bin/`.

### GPU Backend Auto-Detection (ROCm & Vulkan)

All three installers (`llama.cpp`, `stable-diffusion.cpp`, `trellis.cpp`) automatically pick **ROCm** when `/opt/rocm/lib` is present and fall back to **Vulkan** otherwise. On an AMD RX 6800 XT (16 GB VRAM), ROCm is roughly **1.15×–2.6× faster** across LLM prompt processing, image diffusion, and 3D PBR mesh reconstruction, while Vulkan remains the zero-setup fallback for NVIDIA, Intel, or older AMD GPUs.

> **Debian 13+ (trixie) & ROCm note:** For native ROCm support on Debian 13+, install **ROCm 10+** (or keep using Vulkan if your card or host driver is incompatible with ROCm). Official `llama.cpp` and `stable-diffusion.cpp` ROCm builds target ROCm 10+.

You can override the GPU flavor globally or per backend at install time:

```bash
ZEROG_GPU_BACKEND=vulkan zerog server install         # force Vulkan globally
ZEROG_LLAMA_BACKEND=rocm zerog server install         # override llama.cpp only
ZEROG_SD_BACKEND=vulkan zerog server sd install       # override sd.cpp only
ZEROG_TRELLIS_BACKEND=rocm zerog server trellis install
```

### `llama.cpp` (LLM server)

By default, `zerog server install` grabs the latest `bXXXX` build from `ggml-org/llama.cpp`. You can track the `stable` channel instead, pin a specific build/tag, check for updates, and switch between installed versions without re-downloading:

```bash
zerog server install              # install latest Vulkan build
zerog server install stable       # install latest stable release tag
zerog server install b10719       # install a specific build or tag (e.g. v0.3.0)

zerog server install --check-only # check latest/stable against active version
zerog server install --list       # list local versions and highlight active
zerog server install --use stable # switch ~/.local/bin/llama to another installed version
zerog server install --remove b10719
```

Day-to-day server commands live under `zerog server` too:

```bash
zerog server start    # start llama serve with presets from backends/llama-cpp/models.ini
zerog server ping     # list loaded/available models or send a test prompt
zerog server free     # unload active models from VRAM
zerog server verify   # one-shot Go compile benchmark across models.ini presets
```

### `stable-diffusion.cpp` (images)

Installs Vulkan `sd-cli` (and `sd-server` when present in the release) from `leejet/stable-diffusion.cpp` into `~/.local/share/sd.cpp/<tag>/`:

```bash
zerog server sd install              # latest Vulkan release
zerog server sd install --check-only
zerog server sd install --list
zerog server sd install --use <tag>
zerog server sd install --remove <tag>
```

Presets in [`backends/sd-cpp/sd-models.ini`](backends/sd-cpp/sd-models.ini) are tuned for 16 GB VRAM (`--offload-to-cpu`, `--diffusion-fa`, `--vae-tiling`) and cover `qwen-image-2.1` (default), `qwen-image-2.1-edit`, `z-image-turbo`, and `flux-schnell`. Model files resolve from `$ZEROG_SD_MODELS_DIR`, then `$ZEROG_MODELS_HOME/sd` when `ZEROG_MODELS_HOME` is set (falling back at runtime to `${XDG_DATA_HOME:-~/.local/share}/zerog/models/sd` if that directory already exists), and otherwise `${XDG_DATA_HOME:-~/.local/share}/zerog/models/sd`.

### `trellis.cpp` (3D PBR meshes)

Installs Vulkan `trellis-cli` from `pwilkin/trellis.cpp` (a C++/GGML port of TRELLIS.2) into `~/.local/share/trellis.cpp/<tag>/`:

```bash
zerog server trellis install              # latest release (or pass 'stable' / tag)
zerog server trellis install --check-only
zerog server trellis install --list
zerog server trellis install --use <tag>
zerog server trellis install --remove <tag>
```

Presets in [`backends/trellis-cpp/trellis-presets.ini`](backends/trellis-cpp/trellis-presets.ini) cover three levels of detail:
- `trellis2-fast`: 512³ geometry preview, untextured (~40s).
- `trellis2-balanced` (default): 512³ with full PBR textures, hole-filling, xatlas UV, and GPU QEM decimation (~150k faces, ~2.5 min on RX 6800 XT ROCm).
- `trellis2-hq`: 1024³ high-detail cascade with PBR textures and ~300k faces (significantly slower).

Weights follow the same lookup order: `$ZEROG_TRELLIS_MODELS_DIR`, then `$ZEROG_MODELS_HOME/trellis` (falling back at runtime to `${XDG_DATA_HOME:-~/.local/share}/zerog/models/trellis` if that directory already exists), and otherwise `${XDG_DATA_HOME:-~/.local/share}/zerog/models/trellis`.

### `audio.cpp` (speech / VoxCPM2 TTS & voice cloning)

Installs Vulkan `audiocpp_cli` (and `audiocpp_server` when present in the release) from `0xShug0/audio.cpp` into `~/.local/share/audio.cpp/<tag>/`:

```bash
zerog server audio install              # latest Vulkan release
zerog server audio install --check-only
zerog server audio install --list
zerog server audio install --use <tag>
zerog server audio install --remove <tag>
```

Presets in [`backends/audio-cpp/audio-models.ini`](backends/audio-cpp/audio-models.ini) configure **VoxCPM2** GGUF models from `audio-cpp/audio.cpp-gguf`:
- `voxcpm2` (default): `voxcpm2-q8_0.gguf` (Q8_0, ~2.95 GB) for fast 16 GB VRAM Vulkan inference.
- `voxcpm2-q8`: Explicit alias for the Q8_0 GGUF preset.
- `voxcpm2-f16`: Full-precision `voxcpm2-bf16.gguf` preset (BF16, ~4.77 GB; upstream ships `q8_0`, `bf16`, and `orig`).

Model files follow the same lookup order: `$ZEROG_AUDIO_MODELS_DIR`, then `$ZEROG_MODELS_HOME/audio` (falling back at runtime to `${XDG_DATA_HOME:-~/.local/share}/zerog/models/audio` if that directory already exists), and otherwise `${XDG_DATA_HOME:-~/.local/share}/zerog/models/audio`.

### Automatic Token & Path Forwarding

If you store `github_token` or `hf_token` under `[tokens]`—or `hf_home` / `models_home` under `[defaults]`—in `config.toml`, `zerog` forwards `GITHUB_TOKEN`, `HF_TOKEN`, `HF_HOME` (for Hugging Face Hub / `llama.cpp`), and `ZEROG_MODELS_HOME` (for local `sd`, `trellis`, and `audio` models) to backend scripts automatically (without overwriting values already exported in your shell). That keeps GitHub release checks from hitting anonymous rate limits, lets `llama-server` pull gated Hugging Face models, and keeps model directories on a shared disk without re-exporting variables in every terminal.

## Configuration

`zerog` checks `$ZEROG_CONFIG`, `$XDG_CONFIG_HOME/zerog/config.toml`, and `~/.config/zerog/config.toml`. Settings always resolve in this order:

```text
CLI flags  >  environment variables  >  config.toml  >  built-in defaults
```

Because environment variables beat `config.toml`, per-project `.env` files or shell exports keep working as expected.

```bash
zerog config init    # write starter config.toml with 0600 permissions (--force to overwrite)
zerog config check   # print effective settings (tokens/keys masked) and source of each value
zerog config path    # print the resolved config.toml path
zerog status         # inspect config, HF_HOME/ZEROG_MODELS_HOME/model dirs, installed backends, and server health
```

`zerog` warns if `config.toml` has permissions looser than `0600` so API keys aren't left world-readable. A typical config looks like this:

```toml
[defaults]
model = "google-gemma-4-26b-a4b"
backend = "openai"
base_url = "http://127.0.0.1:1234/v1"
hf_home = "/mnt/models/huggingface"
models_home = "/mnt/models/zerog"

[search]
provider = "auto"   # "auto", "brave", "exa", "tavily", "searxng", "none"
brave_api_key = "..."

[tokens]
hf_token = "hf_..."
github_token = "github_pat_..."

[image]
enabled = true
preset = "qwen-image-2.1"
output_dir = "assets/generated"
auto_unload_llm = true

[mesh3d]
enabled = true
preset = "trellis2-balanced"
output_dir = "assets/generated"
auto_unload_llm = true

[audio]
enabled = true
preset = "voxcpm2"
# steps = 10
# cfg = 2.0
output_dir = "assets/generated"
auto_unload_llm = true
```

Web search (`search_web` paired with `read_url_content`) requires no extra packages and auto-detects credentials from either env vars or `[search]`: Brave (`BRAVE_API_KEY` / `BRAVE_SEARCH_API_KEY`), Exa (`EXA_API_KEY`), Tavily (`TAVILY_API_KEY`), or a self-hosted SearXNG instance (`ZEROG_SEARXNG_URL` / `SEARXNG_URL`). Use `--search-provider` to force one or disable it with `none`.

## Generating Images, 3D Assets, and Speech Audio

On a 16 GB GPU, you cannot keep a 26B coding model, a diffusion model, a TRELLIS.2 pipeline, and a TTS model in VRAM at the same time. Rather than leaving image, 3D, and audio daemons resident in memory, `zerog` invokes `sd-cli`, `trellis-cli`, and `audiocpp_cli` on demand and lets them exit as soon as the file is written.

Before launching any of those binaries, `zerog` checks `GET /v1/models` on `llama-server` and sends `POST /models/unload` for any loaded model. Once generation finishes, `llama-server` loads your LLM back automatically on the next prompt. If you run on a multi-GPU setup or a separate host, pass `--no-unload` / `--no-unload-llm` (or set `auto_unload_llm = false` in `config.toml`) to skip unloading.

### From the CLI

```bash
# Text-to-image (saves to assets/generated/ by default unless -o is given)
zerog image "Isometric goblin workshop, hand-painted game art" -o goblin.png

# Edit an existing image with Qwen-Image-2.1 Edit
zerog image "Replace the lantern light with cold blue moonlight" \
  --preset qwen-image-2.1-edit \
  --init-img goblin.png \
  -o goblin_night.png

# Turn an image into a PBR .glb mesh
zerog 3d goblin.png -o goblin.glb

# Fast geometry preview or higher-detail mesh
zerog 3d goblin.png --preset trellis2-fast --no-pbr -o goblin_proxy.glb
zerog 3d goblin.png --preset trellis2-hq --faces 200000 -o goblin_hq.glb

# Plain TTS with VoxCPM2
zerog audio "Olá aventureiro! Seja bem-vindo ao nosso reino." -o greeting.wav

# Voice Design (prepends '(<control>)<text>' with no space after ')')
zerog audio "Olá aventureiro! Seja bem-vindo ao nosso reino." \
  --control "Middle-aged male fantasy RPG guard, warm deep voice, calm unhurried pace" \
  -o guard.wav

# Controllable Voice Cloning (reference audio + style control)
zerog audio "Olá aventureiro! Seja bem-vindo ao nosso reino." \
  --ref-audio guard.wav \
  --control "warm, calm, welcoming voice" \
  -o guard_clone.wav

# Continuation / Ultimate Voice Cloning (reference audio + exact transcript; cannot combine with --control)
zerog audio "A taverna fica logo após a ponte de pedra." \
  --ref-audio guard.wav \
  --ref-text "Olá aventureiro! Seja bem-vindo ao nosso reino." \
  -o guard_cont.wav
```

### Inside an agent session

When `[image]`, `[mesh3d]`, and `[audio]` are enabled, `zerog` exposes `generate_image`, `generate_3d`, and `generate_audio` as agent tools saving into `assets/generated/`. You can ask the agent to generate assets directly as part of a coding task:

```text
zerog> Generate a clean studio render of a weathered brass compass on a white background,
       then convert it to a PBR .glb under assets/generated/compass.glb and wire it into
       the Three.js scene in src/main.js.
```

The agent calls `generate_image`, feeds the resulting PNG into `generate_3d` (unloading and letting `llama-server` reload cleanly between steps), and edits your code with the actual output path.

## Daily REPL & CLI Essentials

Common flags:

```bash
zerog                                      # interactive streaming REPL
zerog -p "Explain backends/llama-cpp/llama-launcher"   # single-shot print mode
zerog -c                                   # continue the last session in this directory
zerog -r <conversation-id>                 # resume a specific conversation
zerog -m qwen-3.6-35b                      # pick model alias from models.ini or /v1/models
zerog --image ui.png -p "What's broken here?"          # attach images or PDFs (repeatable)
zerog --mode auto                          # skip [y/N/a] prompts for edits and shell commands
zerog --show-thoughts                      # stream model reasoning to stderr
zerog --add-dir ../shared-lib              # include extra workspace directories
zerog --backend litert --litert-backend gpu --model ~/models/gemma4.litertlm
```

You can also reference files inline in prompts using `@path/to/image.png` (or `.pdf`), or queue them inside the REPL with `/attach`.

Slash commands inside the REPL:

- `/model` — show the active model and list models on the server
- `/status` — workspace, model, conversation ID, approval mode, search, and media state
- `/usage` — cumulative prompt, cached, output, and thought token counts plus telemetry log path
- `/attach <files>` — queue images or PDFs for the next turn (or inspect what's queued)
- `/clear` — start a fresh conversation
- `/help`, `/exit` (also `/quit` or `Ctrl+D`)

At startup, `zerog` automatically loads `AGENTS.md` and `GEMINI.md` from your workspace directories and discovers Agent Skills in `.agents/skills` and `.gemini/skills` (both inside the project and under `~`). Session state lives in `~/.local/share/zerog/sessions`, and per-turn token/cache metrics are appended to `~/.local/share/zerog/telemetry.jsonl`.
