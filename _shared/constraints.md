# Constraints - locked hardware, compiler, quality, and privacy rules

Stable factory rules that apply to every run in this workspace. Do not copy into stage contracts; link here instead.

## 1. Target Model Geometry (Locked)
- **Primary model:** `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` (RVN — double-refined Heretic ARA, KL ~0.0085, text-only `qwen3_5_text` / `Qwen3_5ForCausalLM`).
- **Architecture:** 64 layers = 48 Gated DeltaNet (constant ~74 MiB FP16 recurrent state) + 16 Full-Attention GQA (`24` Q heads, `4` KV heads, `head_dim = 256`, `hidden_size = 5120`, `intermediate_size = 17408`, untied `vocab_size = 248,320`, native `262,144` context).
- **Speculative drafters:** Native 1-layer `mtp.*` (grafted from `Qwen/Qwen3.8-27B` shard 18 / `-mtp.gguf` twins) and `incoai/Qwen3.8-27B-DFlash2` (5 layers, `sliding_window = 2048`, `block_size = 8`).

## 2. Hard Resource Caps & Live Desktop Safety
- **Model VRAM cap:** **`<= 14.0 GiB`** (measured via `scripts/mem_probe.sh` over LLM PIDs only; hard total GPU guard `<= 16,050 MiB` out of `16,303 MiB`).
- **Runtime VMM + desktop cushion:** Interactive `bin/qwen-serve` auto-fit tiers must keep **`~800 MiB`** free VRAM headroom above static model+KV load so `ggml_cuda_pool_vmm::alloc`, CUDA graphs, and live desktop apps (Hyprland, Quickshell, Firefox, Discord) never OOM on prompt #1.
- **Host RAM cap:** **`<= 24.5 GiB`** out of `30.89 GiB` DDR5, strictly **`0` `zram0` swap spill** (`--cache-ram 12288` default allocates lazily).
- **Power hygiene:** Lock host CPU/GPU profile to `performance` during controlled benchmarks via `scripts/power_guard.sh`, and **always restore `balanced`** afterward (`bin/qwen-stop` / `EXIT` trap).
- **Process hygiene:** Never kill servers with `pkill -f`; always use `scripts/stop_server.sh` (PID-file graceful drain).

## 3. Environment & Compiler Isolation (`paru -Syu`-Immune)
- **Frozen container:** All builds and serving run inside the `qwen38-engine` Podman Distrobox (`Ubuntu 24.04` + pinned **CUDA `13.0.2`** + isolated `box-home/venv` Python 3.12). Never install host CUDA or touch host Python 3.14.
- **Confirmed compiler hazard (`nvcc 13.2.78`):** `nvcc 13.2.78` on `sm_120a` miscompiles `llama.cpp` `IQ1_S`/`IQ2_S`/`IQ3_S` `MUL_MAT` (`ERR = 0.43–1.07`). Always compile both engines against `/usr/local/cuda-13.0` (`TORCH_CUDA_ARCH_LIST=12.0`).
- **Storage:** Keep `models/` on Btrfs NOCOW (`chattr +C`) for `7.31 GB/s` cold NVMe reads.

## 4. Benchmarking & Quality Discipline
- **Metrics priority:** (1) `c1` single-user decode tok/s (median of `>= 6` diverse prompts; **Thinking OFF and Thinking ON reported separately**), (2) verified long-context recall up to `262,144`, (3) cold prefill tok/s (4K / 32K / full depth), (4) TTFT & cold startup time.
- **Acceptance bar:** Every kernel edit passes unit tests (`test-backend-ops` / greedy token equivalence) and beats interleaved controls cleanly; every promoted mode passes `scripts/quality_gate.py` (**6/6 gates**: `load`, `chat_nothink`, `reasoning_think`, `tools`, `abliteration_sanity`, 50% + 100% `3/3` needles).

## 5. GitHub Privacy Guardrails
- **Never commit:** `box-home/` (HF tokens, venv, shell history), `models/`, `engines/`, `skill/`, runtime `logs/*.log` / `*.pid`, `_archive/raw-run-logs/`, `.env`, or personal emails.
- **Public git identity:** Commit as `para-a <para-a@users.noreply.github.com>` (with `gemini-code-assist[bot]` co-author where applicable). Export engine changes exclusively as `git format-patch` series under `patches/`.
