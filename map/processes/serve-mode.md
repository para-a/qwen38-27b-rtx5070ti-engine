---
type: process
status: verified
verified_date: 2026-12-05
consumes:
  - ../objects/runtime/qwen-serve.md
  - ../objects/runtime/process-and-power.md
  - ../objects/configs/champion-registry.md
produces:
  - ../objects/engines/tabbyapi-webui.md
description: Launch any of the 8 serving modes with live VRAM auto-fit, DDR5 cache, and eager 1-token warmup
---

# serve-mode

Starts or switches the live inference server on `http://127.0.0.1:8000` (Web UI at `/`, OpenAI API at `/v1`) with automatic live-VRAM sizing and end-to-end warmup verification.

## Input → Movement → Output

Takes a `--mode` selector (plus optional `--ctx`, `--cache-ram`, `--port`) and live `nvidia-smi` free VRAM. Stops any prior server, auto-sizes context and micro-batch with an `~800 MiB` VMM/desktop cushion, launches Track B (`llama-server`) or Track A (`TabbyAPI` via mutated `logs/active-tabby.yml`) inside `qwen38-engine`, and fires a 1-token warmup completion. Outputs a verified live HTTP endpoint ready for Firefox or API clients.

## Why this shape

Measuring VRAM before stopping the previous server gives a false reading, and skipping the 1-token warmup lets `ggml_cuda_pool_vmm::alloc` (`cuMemCreate`) OOM on the user's first chat message.

## Steps

1. Drain any prior server via `scripts/stop_server.sh` (`bin/qwen-serve:78`).
2. Read live `free_mib` from `nvidia-smi` (`bin/qwen-serve:79`) and select mode tier (`bin/qwen-serve:87-249`).
3. For Track A (`tabby`): copy champion YAML to `logs/active-tabby.yml`, set `web_ui: true` and `sysmem_*` cache split, and launch via `scripts/launch_tabby.sh` with `EXL3_AUTOSPLIT_MARGIN_MB=96` (`bin/qwen-serve:286-310`).
4. For Track B (`llama`): append `--cache-ram "$CACHE_RAM"` and launch `llama-server` inside `qwen38-engine` with `GGML_CUDA_FA_VEC_QUANT_MAX_Q=2` (`bin/qwen-serve:312-322`).
5. Poll `/v1/models`, run eager 1-token `/v1/chat/completions` warmup (`bin/qwen-serve:326-335`), and print Web UI + OpenAI API URLs with remaining free GPU VRAM.

## If you change this

- **Hits:** All interactive local serving UX, `~/.local/bin/qwen-serve`, and `logs/active-tabby.yml`.
- **Does not hit:** Offline benchmark runs in `configs/*.json`.

## Surfaces

| Surface | Role |
|---|---|
| `para-a` | Invokes `qwen-serve [--mode ...]` and `qwen-stop` |

## See

- Objects: [qwen-serve](../objects/runtime/qwen-serve.md), [process-and-power](../objects/runtime/process-and-power.md), [champion-registry](../objects/configs/champion-registry.md)
- Source: [bin/qwen-serve](../../bin/qwen-serve)
