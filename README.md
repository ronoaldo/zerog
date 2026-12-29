<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/zerog-lockup-light.svg" />
    <img src="assets/brand/zerog-lockup-dark.svg" alt="zerog" width="240" />
  </picture>
</p>

# Local multimodal agent on your GPU

`zerog` is a terminal coding agent built on top of the `google-antigravity` SDK for running open models locally on Linux. It connects to `llama.cpp` (or Ollama, LM Studio, or local `.litertlm` checkpoints via LiteRT-LM) and brings on-demand image, 3D mesh, and speech generation to the same workflow.

I built it for my daily work on a single 16 GB GPU (AMD RX 6800 XT). Instead of managing Conda environments, PyTorch wheels, or leaving heavy daemons sitting in VRAM all day, `zerog` stays pure Python stdlib on top of `google-antigravity` and calls standalone C++/GGML binaries (`llama.cpp`, `stable-diffusion.cpp`, `trellis.cpp`, `audio.cpp`) only when needed.

That is also where the name comes from: "zero g" means no unnecessary weight left hanging around in memory.

## What it does

- **Coding & chat:** streaming terminal REPL and single-shot `-p` mode, with workspace instructions (`AGENTS.md`/`GEMINI.md`), Agent Skills, session resume, and optional web search.
- **Vision & documents:** attach screenshots, images, or PDFs directly to your prompts.
- **Image generation & editing:** local diffusion via `stable-diffusion.cpp` (Qwen-Image 2.1, Z-Image Turbo, FLUX Schnell).
- **3D PBR assets:** turn a reference image into a textured `.glb` mesh via `trellis.cpp` (TRELLIS.2).
- **Speech & voice cloning:** local TTS, voice design, and voice cloning via `audio.cpp` (VoxCPM2).

When you generate an image, 3D mesh, or audio file, `zerog` unloads the LLM from `llama-server` first, runs the media binary, writes the output, and lets `llama-server` reload your model on the next prompt. On a 16 GB card, that keeps everything usable without manual juggling.

## Quick Start (multimodal)

First, install the CLI globally with `pipx`:

```bash
pipx install -e .
```

If you want to run `.litertlm` checkpoints directly on-device via Google LiteRT-LM, install the optional extra instead:

```bash
pipx install -e ".[litert]"
```

Create your config file, install `llama.cpp`, and start the local server:

```bash
zerog config init       # writes ~/.config/zerog/config.toml (mode 0600)
zerog server install    # downloads the best GPU build for your machine (ROCm or Vulkan)
zerog server start      # runs llama serve on http://127.0.0.1:1234
```

Now install the on-demand media backends you want to use (you can skip any of them):

```bash
zerog server sd install        # stable-diffusion.cpp (images)
zerog server trellis install   # trellis.cpp (3D PBR meshes)
zerog server audio install     # audio.cpp (VoxCPM2 TTS & voice cloning)
```

In another terminal, check that everything looks healthy and see which models are available:

```bash
zerog status
zerog models
```

From here, you can try each modality on its own (outputs go to `assets/generated/` unless you pass `-o`):

```bash
# 1. Start the interactive coding REPL
zerog

# 2. Generate an image (and edit an existing one)
zerog image "Weathered brass compass, studio render on white background" -o compass.png
zerog image "Change the lighting to cold blue moonlight" \
  --preset qwen-image-2.1-edit \
  --init-img compass.png \
  -o compass_night.png

# 3. Convert the image into a PBR .glb mesh
zerog 3d compass.png -o compass.glb

# 4. Generate speech audio with VoxCPM2
zerog audio "Hello! Welcome back to the workshop." -o greeting.wav
```

You can also do voice design (describe the voice with `--control`) or voice cloning (pass `--ref-audio` with either `--control` for style or `--ref-text` for continuation):

```bash
zerog audio "Welcome back to the workshop." \
  --control "Calm, warm middle-aged narrator, unhurried pace" \
  -o narrator.wav

zerog audio "The lantern is on the table." \
  --ref-audio narrator.wav \
  --ref-text "Welcome back to the workshop." \
  -o narrator_cont.wav
```

### Chaining tools inside an agent session

When `[image]`, `[mesh3d]`, and `[audio]` are enabled in `config.toml`, `zerog` exposes `generate_image`, `generate_3d`, and `generate_audio` as agent tools. That lets you ask for the whole pipeline in one turn:

```text
zerog> Generate a clean studio render of a weathered brass compass on a white background,
       convert it to a PBR .glb at assets/generated/compass.glb, and wire it into the
       Three.js scene in src/main.js.
```

The agent calls `generate_image`, passes the PNG to `generate_3d` (unloading and reloading the LLM cleanly between steps), and updates your code with the real path.

For a quick geometry preview or a denser mesh during 3D generation, pass `--preset trellis2-fast --no-pbr` or `--preset trellis2-hq --faces 200000`.

## Managing Local Backends

All backend installers live under `zerog server`. Each one supports checking for updates, pinning a specific release or `stable`, and switching between installed versions without downloading again:

```bash
zerog server install --check-only     # compare local version against latest
zerog server install --list           # show installed versions
zerog server install --use stable     # switch active symlink
zerog server install stable           # install latest stable release tag
zerog server install --remove b10719
```

The same flags work for `zerog server sd install`, `zerog server trellis install`, and `zerog server audio install`. For day-to-day `llama.cpp` control, you also have `zerog server ping`, `zerog server free` (unload VRAM), and `zerog server verify` (quick Go compile check against `models.ini` presets).

Installers pick ROCm automatically when `/opt/rocm/lib` is present and fall back to Vulkan otherwise (which works out of the box on AMD, NVIDIA, and Intel GPUs). If you need to override the choice at install time, set `ZEROG_GPU_BACKEND=vulkan` or `rocm`.

## Configuration & Web Search

`zerog` looks for `$ZEROG_CONFIG`, `$XDG_CONFIG_HOME/zerog/config.toml`, and `~/.config/zerog/config.toml`. Values resolve in the usual order: CLI flags beat environment variables, which beat `config.toml`, which beat built-in defaults.

```bash
zerog config init    # create starter config.toml (0600 permissions)
zerog config check   # show effective settings (tokens masked) and where each came from
zerog config path    # print the resolved config path
```

A minimal configuration looks like this:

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
output_dir = "assets/generated"
auto_unload_llm = true
```

Storing `hf_home`, `models_home`, `hf_token`, or `github_token` in `config.toml` avoids re-exporting them in every shell (and values already exported in your environment always win). If you run media generation on a second GPU or a separate host, pass `--no-unload` or set `auto_unload_llm = false`.

Web search needs no extra dependencies and auto-detects Brave, Exa, Tavily, or a self-hosted SearXNG instance from either env vars or `[search]`. Pass `--search-provider none` if you want to keep sessions strictly offline.

## Daily REPL & CLI Tips

The commands I end up using most often:

```bash
zerog                                            # interactive streaming REPL
zerog -p "Explain backends/llama-cpp/llama-launcher"   # single-shot print mode
zerog -c                                         # continue the last session here
zerog -r <conversation-id>                       # resume a specific conversation
zerog -m qwen-3.6-35b                            # pick an alias from models.ini
zerog --image ui.png -p "What's broken here?"    # attach images or PDFs (repeatable)
zerog --mode auto                                # skip [y/N/a] approval prompts
zerog --show-thoughts                            # stream reasoning tokens to stderr
zerog --add-dir ../shared-lib                    # add extra workspace directories
zerog --backend litert --litert-backend gpu --model ~/models/gemma4.litertlm
```

Inside prompts, you can reference files inline with `@path/to/file.png` (or `.pdf`), or queue them in the REPL with `/attach`. The other slash commands are `/model`, `/status`, `/usage` (token and cache counts), `/clear`, `/help`, and `/exit` (also `/quit` or `Ctrl+D`).

## Research & Notes

Whenever I tune a new model, test a quantization, or fix a subtle runtime quirk, I leave the measurements and findings in [`docs/`](docs/):

- [`docs/fable-5-optimizations.md`](docs/fable-5-optimizations.md): VRAM and CPU tuning on a 16 GB RX 6800 XT (desktop/OBS-safe defaults vs. `-performance` profiles) for Gemma 4 26B A4B and Qwen 3.6 35B A3B.
- [`docs/qwen4-and-sampling-notes.md`](docs/qwen4-and-sampling-notes.md): running Qwen 4 35B A3B with lazy `mmap` offloading of the ~11 GiB engram table, vision setup, and the sampling temperature fix in `llama-ping` and `llama-verify`.
- [`docs/muse-glimmer-notes.md`](docs/muse-glimmer-notes.md): evaluation rounds for Muse Glimmer 1.5 (30B), covering real VRAM peaks, CPU vision offloading, context scaling, and DFlash-2 speculative decoding.

## Architecture & Contributing

If you are digging into the codebase, tweaking backend scripts, or running tests, see [`AGENTS.md`](AGENTS.md) for the package layout, backend quirks (ROCm/Vulkan overrides, model directory lookup order, GGUF preset details, and VRAM tuning flags), and test commands.

Happy hacking!
