# Qwen 4 35B A3B Tuning & Sampling Temperature Notes

Reference notes from adding `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` and
fixing the `llama-ping` / `llama-verify` sampling behavior (2026-12-06).

## Environment

- **GPU**: AMD Radeon RX 6800 XT, 16 GB VRAM (Vulkan/RADV, ~14,728 MiB free at startup)
- **CPU/RAM**: AMD Ryzen 9 5900X (12 cores / 24 threads), 32 GB RAM
- **llama.cpp**: `v1.1.1-dev` (build `13037`, commit `a97b37999`)
- **Model**: `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (33.74 GiB total, including ~10.99 GiB `per_layer_token_embd.weight` engram table + `qwen3vl_merger` vision projector)

## Qwen 4 35B A3B Configuration

### Engram & Vision Support

- **Engram lazy offloading**: `load-mode = mmap`, `lazy-mode = on`, and
  `override-tensor = per_layer_token_embd=CPU` keep the `10,986 MiB`
  `per_layer_token_embd.weight` table memory-mapped and read on demand instead
  of consuming VRAM or pinning all ~11 GiB in RAM.
- **Vision**: `image-min-tokens = 1024` avoids the Qwen-VL minimum image token
  warning for grounding/multimodal tasks (`mtmd_model_loader` loads the
  vision encoder automatically).

### Tuning Progression (`qwen-4-35b` & `qwen-4-35b-perf`)

| Profile | Key Settings | Prefill (t/s) | Gen (t/s) | Notes |
|---|---|---:|---:|---|
| `qwen-4-35b` (initial) | `n-cpu-moe=32`, `batch/ubatch=256`, `parallel=4` (auto), `ctx=102400` | 6.60 | 22.83 | ~8.87 GiB VRAM |
| `qwen-4-35b` (tuned) | `n-cpu-moe=28`, `batch/ubatch=512`, `parallel=1`, `ctx=102400` | 37.46–73.28 | 25.88–26.32 | Much faster prefill, desktop headroom preserved |
| `qwen-4-35b-perf` (initial) | `n-cpu-moe=24`, `batch/ubatch=1024`, `parallel=4`, `ctx=102400`, `spec-draft-n-max=2` | 15.58 | 32.41 | Tight VRAM (`sched_reserve` = `3822 ms`), MTP mean len `2.46` |
| `qwen-4-35b-perf` (tuned) | `n-cpu-moe=22`, `batch/ubatch=512`, `parallel=1`, `ctx=65536`, `spec-draft-n-max=3` | 28.43–44.92 | 39.01–39.49 | Fits cleanly in ~14.58 GiB (`sched_reserve` = `48.7 ms`), MTP mean len `2.68` |

Key takeaways:
- Setting `parallel = 1` avoids allocating 4 KV-cache slots by default, saving
  ~1.1 GiB of VRAM and allowing 2 more MoE layers on GPU (`n-cpu-moe = 22`).
- Lowering `batch-size` / `ubatch-size` from `1024` to `512` (paired with
  `ctx-size = 65536`) cut the Vulkan compute buffer from `1063 MiB` to `446 MiB`.

## Sampling Temperature Fix (`llama-ping` / `llama-verify`)

`llama-ping` previously hardcoded `temperature: 0` in every `/v1/chat/completions`
request to keep `llama-verify` deterministic. However, forcing greedy decoding
(`temperature: 0`) overrides the `temp` configured in `models.ini` (`1.0` for
Gemma 4 and Qwen 4 thinking mode, `0.6` for Qwen 3.6):

- Reasoning models tuned for `temp = 1.0` can degrade or get stuck on suboptimal
  paths under `temperature: 0`, and tiny floating-point differences from CPU vs.
  Vulkan offloading (`n-cpu-moe`) flip greedy token choices.
- Updating `llama-ping` to omit `temperature` by default (while still allowing
  `LLAMA_PING_TEMP=0` when explicit determinism is desired) lets `llama-verify`
  evaluate each model with its actual configured sampling parameters.

### Full `llama-verify` Run (After Removing Forced `temperature: 0`)

20 of 21 presets compiled one-shot (`OK`), including smaller models (Gemma 4 E2B
up to `306.82 t/s` and E4B up to `213.04 t/s`):

| Model | Prefill (t/s) | Gen (t/s) | Code OK |
|---|---:|---:|:---:|
| `google-gemma-4-26b-a4b` | 102.77 | 34.85 | OK |
| `google-gemma-4-26b-a4b-perf` | 178.46 | 41.43 | OK |
| `google-gemma-4-12b` | 460.57 | 51.79 | OK |
| `google-gemma-4-12b-perf` | 596.16 | 51.69 | OK |
| `google-gemma-4-e4b` | 273.64 | 101.94 | OK |
| `google-gemma-4-e4b-perf` | 1466.86 | 101.47 | OK |
| `google-gemma-4-e2b` | 3160.05 | 168.07 | OK |
| `google-gemma-4-e2b-perf` | 3036.59 | 166.97 | OK |
| `unsloth-gemma-4-26b` | 136.91 | 35.69 | OK |
| `unsloth-gemma-4-26b-perf` | 187.83 | 63.92 | OK |
| `unsloth-gemma-4-12b` | 590.40 | 53.47 | OK |
| `unsloth-gemma-4-12b-perf` | 578.77 | 122.53 | OK |
| `unsloth-gemma-4-e4b` | 1400.18 | 106.91 | OK |
| `unsloth-gemma-4-e4b-perf` | 1364.52 | 213.04 | OK |
| `unsloth-gemma-4-e2b` | 3047.46 | 175.42 | OK |
| `unsloth-gemma-4-e2b-perf` | 2630.19 | 306.82 | OK |
| `qwen-3.8-27b` | 115.27 | 45.91 | OK |
| `qwen-3.6-35b` | 79.35 | 28.28 | OK |
| `qwen-3.6-35b-perf` | 99.09 | 49.30 | OK |
| `qwen-4-35b` | 73.28 | 26.09 | FAIL |
| `qwen-4-35b-perf` | 28.43 | 39.01 | OK |
