# Muse Glimmer 1.5 (30B) Evaluation Notes — Round 1

Reference notes from adding and testing the experimental
`unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS` preset in
[`backends/llama-cpp/models.ini`](../backends/llama-cpp/models.ini)
(2026-12-29).

## Environment

- **GPU**: AMD Radeon RX 6800 XT, 16 GB VRAM (Vulkan/RADV, `16,363 MiB` total;
  `~14,429 MiB` free at load time with desktop running)
- **CPU/RAM**: AMD Ryzen 9 5900X (12 cores / 24 threads), 31 GiB RAM
- **llama.cpp**: `version: 1.2.0-dev (build 13735, commit fd36a77cf)` (vulkan-x64)
- **Model**: `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS`
  - File size: `13,124,419,872` bytes (`12.223 GiB` / `13.12 GB` dec.)
  - Architecture: `muse-glimmer` (dense, `52` layers, `6656` hidden,
    `32` Q heads / `2` KV heads, `head_dim = 128`, `1,048,576` max ctx,
    sliding window `2048` on 39 local layers + 13 global attention layers)
  - Supply chain check: `tokenizer.chat_template`, `bos_token`, and `eos_token`
    from `unsloth/Muse-Glimmer-1.5-30B-GGUF` match
    `meta-models/Muse-Glimmer-1.5-30B-GGUF` byte-for-byte.

## Configuration (`muse-glimmer-1.5-30b`)

- `hf = unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ3_XXS`
- `ctx-size = 102400`, `parallel = 1` *(raised from `65536` after Round 2)*
- `ubatch-size = 512`, `batch-size = 512`, `flash-attn = on`
- `cache-type-k = q8_0`, `cache-type-v = q8_0`
- `n-gpu-layers = 99`, `threads = 12`
- `temp = 1.0`, `top-p = 0.95`, `top-k = 64` (Meta official defaults)
- `reasoning-effort = medium` (official Jinja template defaults to `xhigh` /
  `512`; `medium` resolves to `Reasoning strength: 32`)
- `reasoning-budget = 4096`, `n-predict = 16384`
- `no-mmproj-offload = true` *(Round 2: runs vision encoder on CPU with zero
  weight VRAM; `llama-server` auto-selects `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  without hardcoding a local snapshot path)*

Notes on `llama.cpp` `b13735` flag support:
- Supported: `--no-mmproj` / `--no-mmproj-auto`, `--no-mmproj-offload`,
  `--reasoning-effort`, `--reasoning-budget`, `--spec-type draft-dflash2`.
- Not yet present in `b13735`: `--cache-type-k-swa` / `--cache-type-v-swa`.

## VRAM Measurements (Real Logs & Kernel Peak)

From `backends/llama-cpp/logs/server-20261229T000529.log` and
`/sys/class/drm/card0/device/mem_info_vram_used`:

| Component | Size |
|---|---:|
| `load_tensors: Vulkan0` (`53/53` layers on GPU) | `11,782.47 MiB` |
| `load_tensors: CPU_Mapped` (embeddings) | `721.42 MiB` |
| Non-SWA KV cache (`13` layers, `65,536` cells, `q8_0`) | `442.00 MiB` |
| SWA KV cache (`39` layers, `2,560` cells, `q8_0`) | `51.80 MiB` |
| `sched_reserve: Vulkan0` compute buffer (`35.40 ms`) | `186.52 MiB` |
| Projected total (`common_params_fit_impl`) | `12,489 MiB` (`1,939 MiB` free) |
| **Desktop baseline** | `1.87 GiB` (`1,918 MiB`) |
| **Peak total VRAM (desktop included)** | **`14.13 GiB` (`14,474 MiB` / `88.4%`)** |
| **VRAM after 11k-token prompt** | `14.11 GiB` (`14,449 MiB` / `88.3%`) |

All `53/53` layers offloaded to `Vulkan0` with zero PCIe spill and
`~1.85 GiB` of remaining headroom below the 16 GB ceiling.

## Benchmark Results

### 1. `llama-verify` (Go HTTP Server One-Shot Compilation)

| Model | Prefill (t/s) | Gen (t/s) | Code OK |
|---|---:|---:|:---:|
| `muse-glimmer-1.5-30b` (`UD-IQ3_XXS`, no DFlash) | `130.85` (255 tok) | `32.07` (861 tok) | **OK** |

### 2. Long-Prompt Prefill (~11k Tokens, PT-BR Summarization)

- **Prompt**: `10,996` tokens (`3×` `models.ini` + summarization instruction)
- **Prefill**: **`434.31 t/s`** (`25.32 s`)
- **Gen**: **`31.33 t/s`** (`753` tokens in `24.01 s`)
- **Finish reason**: `stop`
- **Quality note**: Correctly identified that Google/Unsloth Gemma 4 sections
  inherit global `q8_0` K/V despite the comment mentioning `f16` V cache.

### 3. End-to-End `zerog` Agent Test (`read_file` Tool Calling)

Command:
```bash
zerog --model muse-glimmer-1.5-30b -p "Leia backends/llama-cpp/models.ini e resuma em 3 bullets os padrões de KV cache usados por família de modelo."
```

- **Duration**: `78.814 s` (multi-turn tool call + final answer)
- **Tokens** (`telemetry.jsonl`): `30,357` prompt (`18,541` cached / `61.1%`
  reuse), `1,580` candidates, `31,937` total
- **Server timings** (agent turns):
  - `4,626` prompt tokens @ **`417.58 t/s`**, `543` gen tokens @ **`31.18 t/s`**
  - `231` prompt tokens @ **`313.91 t/s`**, `912` gen tokens @ **`30.67 t/s`**
  - `graph reallocs = 0 / 0`
- **Behavior**: Clean tool calling, no loops, accurate Portuguese summary with
  clickable `file://` citation, caught the Gemma `f16` comment vs effective
  `q8_0` config discrepancy.

### Comparison with Existing Models (from `docs/qwen4-and-sampling-notes.md`)

| Model | Type | Spec Decoding | Prefill (t/s) | Gen (t/s) | Code OK |
|---|---|---|---:|---:|:---:|
| `muse-glimmer-1.5-30b` (`UD-IQ3_XXS`) | Dense 30B | None | `130.85` (255t) / **`434.31`** (11kt) | `30.67–32.07` | **OK** |
| `qwen-3.8-27b` (`UD-Q3_K_XL`) | Dense 27B | `draft-mtp` | `115.27` | `45.91` | OK |
| `qwen-4-35b-perf` (`UD-Q4_K_XL`) | MoE 35B A3B | `draft-mtp` | `28.43–44.92` | `39.01–39.49` | OK |
| `unsloth-gemma-4-26b-perf` (`UD-Q4_K_XL`) | MoE 26B A4B | `draft-mtp` | `187.83` | `63.92` | OK |

## Round 2 — CPU Vision (`no-mmproj-offload`) & `ctx-size` Scaling

Tested with `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`1.914 GiB`, worst-case
`2,222.49 MiB` RAM) running on CPU (`mtmd_backends: using CPU backend`,
`CPU compute buffer size = 262.45 MiB`, image capped to `1024` tokens by
default) against `assets/generated/bau_ouro_base.png` (`1024×1024`):

| `ctx-size` | KV Global (`q8_0`) | KV SWA (`q8_0`) | Vulkan0 Compute (init → img) | `fit_impl` Projected / Free | Peak Total VRAM (c/ desktop) | Offload | Gen (t/s) |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| `65,536` *(R1, no vision)* | `442.00 MiB` | `51.80 MiB` | `186.52 MiB` | `12,489` / `1,939 MiB` | **`14.13 GiB`** (`88.4%`) | `53/53` | `32.07` |
| **`102,400` (`100k`)** | `690.62 MiB` | `51.80 MiB` | `222.52 → 261.52 MiB` | `12,774` / `1,532 MiB` | **`14.58 GiB`** (`91.2%`) | `53/53` | **`31.91`** |
| `131,072` (`128k`) | `884.00 MiB` | `51.80 MiB` | `250.52 → 289.52 MiB` | `12,995` / `1,373 MiB` | **`14.80 GiB`** (`92.6%`) | `53/53` | `31.76` |
| `196,608` (`192k`) | `1,326.00 MiB` | `51.80 MiB` | `314.52 → 353.52 MiB` | `13,501` / `need -266 MiB` | **`15.28 GiB`** (`95.6%`) | `53/53` | `31.88` |

Key Round 2 findings:
- **Zero decode penalty from CPU vision**: `31.76–31.91 t/s` across `100k`–`192k`.
  Image encoding on the Ryzen 9 5900X took `~29 s` for a `1024×1024` image
  (`1024` image tokens); GPU image-token prefill took `~1.1 s`. Text-only
  requests do not invoke `mmproj` and pay zero encoding overhead.
- **Small GPU compute bump**: decoding image batches adds `+39 MiB` to the
  `Vulkan0` compute buffer even with `no-mmproj-offload = true`.
- **Chosen preset (`100k`)**: `ctx-size = 102400` keeps peak VRAM at
  `14.58 GiB` (within the project's `~14.7 GiB` desktop-safe ceiling) and
  aligns with the global default in `models.ini`.
- **Auto-selected projector**: Without a hardcoded `mmproj` path,
  `llama-server` automatically picked and cached
  `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1.55 GiB`, worst-case
  `1,849.60 MiB` RAM — matches the official Meta `INT4` projector size) on CPU,
  leaving `1,632 MiB >= 1,024 MiB` free on `Vulkan0`.
  *(Note: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` remains in the HF cache from
  the Round 2 probe and can be removed anytime if not needed.)*
- **End-to-end `zerog --image` check** (`assets/generated/bau_ouro.png`,
  `100k`, `1m4s` wall): accurately described *"Um baú de madeira marrom,
  aberto, com detalhes metálicos. Ele está cheio de moedas de ouro, sobre fundo
  branco."*

## Round 3 — DFlash-2 Speculative Decoding (`muse-glimmer-1.5-30b-perf`)

Added `[unsloth/muse-glimmer-1.5-30B-performance]`
(`alias = muse-glimmer-1.5-30b-perf`) using `UD-IQ3_XXS` +
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`1,883,987,232` bytes / `1.755 GiB`)
with `ctx-size = 32768`, `ubatch-size = 256`, `batch-size = 256`,
`no-mmproj = true`, `spec-type = draft-dflash2`, `spec-draft-ngl = 99`,
`spec-draft-type-k/v = q8_0`, and `spec-draft-n-max = 7`.

### VRAM Breakdown (`server-20261229T003354.log`)

| Component | Size |
|---|---:|
| Target `Vulkan0` (`53/53` layers) | `11,782.47 MiB` |
| DFlash-2 draft `Vulkan0` (`6/6` layers, 5 blocks) | `1,784.23 MiB` |
| DFlash-2 SWA KV cache (`5` layers, `2,304` cells, `q8_0`) | `23.91 MiB` |
| DFlash target feature buffer (`5` layers) | `32.50 MiB` |
| `Vulkan0` compute buffer (target + draft) | `211.47 MiB` |
| **Desktop baseline** | `1.81 GiB` (`1,855 MiB`) |
| **Peak total VRAM (desktop included)** | **`15.67 GiB` (`16,049 MiB` / `98.1%`)** |
| **Remaining free VRAM** | **`~314 MiB`** *(very tight for heavy desktop/OBS)* |

### Performance & Acceptance

| Test | Prefill (t/s) | Gen (t/s) | DFlash-2 Mean Len / Acc | Result |
|---|---:|---:|---:|:---:|
| `llama-verify` (Go one-shot, 255/743 tok) | **`225.31`** | **`59.75`** *(peak `104.30`)* | **`4.56`** (`580/1141`, `50.8%`) | **OK** |
| `zerog -p` `read_file` turn 1 (5,020/393 tok) | **`405.00`** | **`49.47`** | `3.50` (`280/784`, `35.7%`) | Clean |
| `zerog -p` `read_file` turn 2 (228/835 tok) | `299.35` | **`45.00`** | `3.17` (`571/1841`, `31.0%`) | Clean |

Total `zerog -p` wall time dropped from `78.8 s` to **`67.8 s`** (including
cold model load; `31,121` prompt tokens / `18,921` cached, `1,326` candidates,
`graph reallocs = 0 / 0`).

### Side-by-Side Summary

| Profile | `ctx-size` | Vision | DFlash-2 | Peak VRAM | Gen (t/s) | Best For |
|---|---:|:---:|:---:|---:|---:|---|
| `muse-glimmer-1.5-30b` | `102,400` | CPU (`Q4_K_M`) | No | `14.58 GiB` (`91.2%`) | `30.7–32.1` | Long context, multimodal, desktop safe |
| `muse-glimmer-1.5-30b-perf` | `32,768` | No | Yes (`n_max=7`) | `15.67 GiB` (`98.1%`) | **`45.0–59.8`** | Fast coding, chat & tool calling (light desktop) |

### Final Consolidated Presets (`models.ini`)

Temporary Round 2/3/3b aliases were removed, leaving two clean profiles:

| Profile (`alias`) | Quant | `ctx-size` | Vision | DFlash-2 | Peak VRAM (c/ desktop) | Free VRAM | `llama-verify` (Go) | DFlash Acc | Best For |
|---|---|---:|:---:|:---:|---:|---:|---:|---:|---|
| **`muse-glimmer-1.5-30b`** *(base)* | `UD-Q2_K_XL` | `65,536` | CPU (`Q4_K_M` auto) | Yes (`n_max=7`) | **`15.09 GiB`** (`94.4%`) | `919 MiB` | **`78.04 t/s`** (`OK`) | **`5.09`** (`58.4%`) | Fast chat, research, vision & tool calling |
| **`muse-glimmer-1.5-30b-quality`** | `UD-IQ3_XXS` | `102,400` | CPU (`Q4_K_M` auto) | No | **`14.58 GiB`** (`91.2%`) | `1,400 MiB` | `32.07 t/s` *(64k)* (`OK`) | — | Long-context agentic coding & vision |

### `muse-glimmer-1.5-30b` (`UD-Q2_K_XL` + DFlash-2 + CPU Vision @ `64k`) Log Summary
- Offloaded: `53/53` target layers + `6/6` DFlash-2 layers on `Vulkan0`
- Vision: `mtmd_backends: using CPU backend` (`mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` auto-selected; `Vulkan0` compute stayed flat at `211.47 MiB` during image decode!)
- KV cache (`q8_0`): `442.00 MiB` global + `46.62 MiB` SWA (target) + `23.91 MiB` SWA (draft)
- Compute (`Vulkan0`): `211.47 MiB` (target + draft + image decode)
- `llama-verify` (text/Go, before enabling `no-mmproj-offload`): `255` prompt tok @ **`232.77 t/s`**, `957` gen tok @ **`78.04 t/s`**, Go one-shot **`OK`**, draft acceptance `768 / 1,316` (`58.4%`), mean len **`5.09`**
- Multimodal probe (`assets/generated/bau_ouro.png`, `1024×1024`): `53.9 s` wall (`37.68 s` CPU encode + prefill), **`54.59 t/s`** gen (`mean len = 3.69`, `38.5%`), peak **`15.09 GiB`** (`94.4%`, `919 MiB` free, `delta = 13.56 GiB`), accurate PT-BR description.

Note: `UD-IQ2_M` and `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` remain in the local
HF cache from the evaluation probes and can be removed if desired.
- **Tight VRAM margin (`~314 MiB`)**: See Round 3b below comparing
  `UD-Q2_K_XL` and `UD-IQ2_M` with DFlash-2 to restore `1+ GiB` of headroom.
- **Hardcoded `spec-draft-model` path**: Currently points to the local HF
  snapshot path in `models.ini`; consider testing `spec-draft-hf` if committing
  for portability across machines.

## Round 3b — `UD-Q2_K_XL` vs `UD-IQ2_M` + DFlash-2 Comparison

Both 2-bit targets tested with the exact same DFlash-2 config (`ctx-size = 32768`,
`ubatch/batch = 256`, `no-mmproj = true`, `spec-draft-n-max = 7`,
`spec-draft-type-k/v = q8_0`):

| Target (+ DFlash-2) | `Vulkan0` target | VRAM Delta | Peak Total VRAM | Free VRAM | `llama-verify` (Go) | DFlash Acc (Go) | `zerog -p` Gen (t/s) | DFlash Acc (agent) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UD-IQ3_XXS` | `11,782.47 MiB` | `13.86 GiB` | `15.67 GiB` (`98.1%`) | `~314 MiB` | `59.75 t/s` (`OK`) | `4.56` (`50.8%`) | `45.0–49.5` | `3.17–3.50` |
| **`UD-Q2_K_XL`** | `11,129.12 MiB` | `13.12 GiB` | `14.88 GiB` (`93.1%`) | `1,133 MiB` | **`74.47 t/s`** (`OK`) | `4.81` (`54.5%`) | **`48.7–57.1`** | `3.34–4.46` |
| **`UD-IQ2_M`** | **`10,950.06 MiB`** | **`13.03 GiB`** | **`14.55 GiB` (`91.0%`)** | **`1,473 MiB`** | **`76.81 t/s`** (`OK`) | **`4.92`** (`56.0%`) | `49.6–54.2` | `3.39–4.41` |

Notes:
- All 3 targets offloaded `53/53` + `6/6` layers to `Vulkan0` and passed
  `llama-verify` Go one-shot compilation (`OK`).
- Both 2-bit targets ran **~25–29% faster** than `UD-IQ3_XXS` on
  `llama-verify` (`74.47` / `76.81 t/s` vs `59.75 t/s`) and **higher** per-token
  decode in `zerog -p` (`48.7–57.1 t/s` vs `45.0–49.5 t/s`). *(Note: total
  `zerog -p` wall time was longer — `85.8 s` / `83.1 s` vs `67.8 s` — only
  because `models.ini` grew with the extra temporary test sections, increasing
  prompt tokens from `5,020` to `5,790` / `6,953`.)*
- Both produced clean tool calls and accurate PT-BR summaries (catching the
  Gemma `f16` comment vs `q8_0` override mismatch); `UD-IQ2_M` even cited exact
  line ranges (`#L4-L9`, `#L242-L259`, `#L340-L363`).
- `UD-Q2_K_XL` has slightly lower community KLD (`0.0711` vs `0.0749`), while
  `UD-IQ2_M` saves an extra **`~180 MiB`** VRAM (`10,950` vs `11,129 MiB`) and
  was fastest on `llama-verify` (`76.81 t/s`).
