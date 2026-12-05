---
type: object
cluster: runtime
universe: live
status: verified
verified_date: 2026-12-06
verified_ref: cf83ac0
entity: bin/qwen-serve
description: Unified 8-mode local serving launcher with live VRAM auto-fit, DDR5 cache, and 1-token warmup
---

# qwen-serve

Host-callable CLI (`bin/qwen-serve`, symlinked at `~/.local/bin/qwen-serve`) that routes across all 8 Track B (`llama.cpp`) and Track A (`ExLlamaV3 + TabbyAPI`) serving modes inside `qwen38-engine`.

## Why this shape

Desktop GPU usage on this workstation fluctuates between `1.5` and `3.5 GiB` (Hyprland, Quickshell, Firefox, Discord). `qwen-serve` stops any prior server first, measures true live `free_mib`, selects a context tier with `~800 MiB` runtime VMM/browser cushion, and runs an eager 1-token warmup before reporting `READY` so prompt #1 never triggers `cuMemCreate` OOM.

## Shape

- Live VRAM probe: `free_mib=$(nvidia-smi ...)` (`bin/qwen-serve:79`)
- 8 mode dispatchers with step-down context/`-ub`/`chunk_size` tiers (`bin/qwen-serve:87-249`)
- DDR5 prompt/KV cache default `CACHE_RAM="12288"` passed as `--cache-ram` (Track B, `bin/qwen-serve:312`) or split 1/3 recurrent + 2/3 KV (`sysmem_kv_cache` / `sysmem_recurrent_cache`, Track A, `bin/qwen-serve:294-302`)
- Track A live YAML mutation (`logs/active-tabby.yml`) forcing `web_ui: true` (`bin/qwen-serve:291`) and `EXL3_AUTOSPLIT_MARGIN_MB=96` (`bin/qwen-serve:309`)
- Track B fixed `GGML_CUDA_FA_VEC_QUANT_MAX_Q=2` and Phase 6 `LLAMA_DRAFT_HEAD_PROXY` (`256` on `fast`, `128` + `n=5` on `max-iq`/`llama-long`, `0` on `llama-256k` and tight-VRAM fallback, `bin/qwen-serve:84-185`)
- Eager 1-token warmup check before printing Web UI (`http://127.0.0.1:8000/`) and OpenAI API (`/v1`) (`bin/qwen-serve:326-341`)

Citations: `bin/qwen-serve:79-341`

## Connected to

- **owns:** `logs/active-tabby.yml` (generated per Track A launch)
- **owned-by:** external host symlink `~/.local/bin/qwen-serve`
- **joins:** [process-and-power](process-and-power.md), [llama-cpp-patches](../engines/llama-cpp-patches.md), [exllamav3-patches](../engines/exllamav3-patches.md), [tabbyapi-webui](../engines/tabbyapi-webui.md), [champion-registry](../configs/champion-registry.md)
- **looks-like-but-is-not:** `scripts/launch_llama.sh` (used only by benchmark harness; `qwen-serve` invokes `distrobox enter` directly for Track B)

## If you change this

- **Hits:** `~/.local/bin/qwen-serve` (live symlink), [serve-mode](../../processes/serve-mode.md), interactive Web UI/API startup reliability across all 8 modes.
- **Does not hit:** Benchmark harness runs in `configs/*.json` (those call `scripts/launch_llama.sh` directly) or compiled engine binaries in `engines/`.

## Surfaces

| Surface | Role |
|---|---|
| `para-a` (host shell) | Runs `qwen-serve [--mode ...] [--ctx N] [--cache-ram N] [--status]` |
| Browser & OpenAI clients | Consumes `http://127.0.0.1:8000/` and `/v1` |

## See

- Source: [bin/qwen-serve](../../../bin/qwen-serve)
