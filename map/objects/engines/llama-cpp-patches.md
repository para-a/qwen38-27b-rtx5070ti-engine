---
type: object
cluster: engines
universe: live
status: verified
verified_date: 2026-12-06
verified_ref: cf83ac0
entity: patches/llama.cpp/UPSTREAM_BASE.txt
description: Seven custom Blackwell sm_120 llama.cpp patches (mmq-few INT8 MMA, DFlash2 skip, Q4_0 KV FA, 1-bit head proxy)
---

# llama-cpp-patches

Track B engine (`engines/llama.cpp` branch `custom-rtx5070ti @ cf83ac0`, exported as 7 patches in `patches/llama.cpp/`) and its benchmark launcher `scripts/launch_llama.sh`.

## Why this shape

Stock `llama.cpp` lacked `mmq-few` INT8 MMA decoders for 66.2% of `GSQ-RCO` weights (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`Q2_K`), wasted 12.5% of DFlash2's 248K `lm_head` on anchor row 0, and forced a `400–1,024 MiB` F16 KV scratchpad on quantized `q4_0` KV prefill. These 6 patches lift decode `+123%` (`56.2 → 125.4 tok/s`) and long-context ingestion `3.16×–5.18×` with zero F16 KV scratchpad.

## Shape

- Upstream base: `ggml-org/llama.cpp @ a07831a` (`patches/llama.cpp/UPSTREAM_BASE.txt:1-3`)
- Patch series (`patches/llama.cpp/0001`–`0007`):
  - `0001`–`0002` + `0005`: `mmq-few.cu` INT8 MMA decoders (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`Q2_K`), RTX 5070 Ti `min_ncols`, half-LUT `LDG.E.64`, `L2::256B` `cp.async` prefetch (`0` spills)
  - `0003`: `dflash2.cpp` unused anchor-row skip before `lm_head` and `top_k`
  - `0004`: `GGML_CUDA_FA_VEC_QUANT_MAX_Q` routing knob (`fattn.cu`)
  - `0006`: Native in-place `Q4_0` KV Tensor-Core `fattn-mma-f16` for `DKQ=256, DV=256` (`4,532/4,532` PASS)
  - `0007`: 1-bit full-vocab (`248,320`) Blackwell INT8 Tensor Core draft head proxy (`GGML_OP_HEAD_PROXY_1BIT`, `head-proxy.cu`, `REG:40, SMEM:0, SPILL:0`, `152.5 MiB`, `626.4 GB/s`, `LLAMA_DRAFT_HEAD_PROXY`) for MTP & DFlash2
- Runtime flag coupling: `GGML_CUDA_FA_VEC_QUANT_MAX_Q=2` routes `q <= 2` decode to `fattn-vec` and `q >= 3` to native `Q4_0` Tensor-Core MMA (`bin/qwen-serve:84`); `LLAMA_DRAFT_HEAD_PROXY` activates the 1-bit proxy (`256` on `fast`, `128` + `n=5` on `max-iq` and `llama-long`).

Citations: `patches/llama.cpp/UPSTREAM_BASE.txt:1-3`, `scripts/launch_llama.sh:1-25`, `bin/qwen-serve:84`

## Connected to

- **owns:** `patches/llama.cpp/0001`–`0007`, `engines/llama.cpp/build/bin/llama-server` *(local gitignored)*
- **owned-by:** [container-box](../runtime/container-box.md) (must compile with CUDA `13.0` inside `qwen38-engine`)
- **joins:** [qwen-serve](../runtime/qwen-serve.md), [rebuild-engine](../../processes/rebuild-engine.md)
- **looks-like-but-is-not:** [exllamav3-patches](exllamav3-patches.md) (Track A EXL3 engine; different weights and API wrapper)

## If you change this

- **Hits:** All 4 Track B modes (`fast`, `max-iq`, `llama-long`, `llama-256k`), `scripts/build_engines.sh`, and `patches/llama.cpp/` (must re-export via `git format-patch` before GitHub push).
- **Does not hit:** Track A modes (`exl3-fast`, `exl3-maxiq`, `long`, `256k`), `configs/tabby/*.yml`, or `box-home/venv`.

## Surfaces

| Surface | Role |
|---|---|
| `bin/qwen-serve` | Launches `llama-server` directly for `fast`, `max-iq`, `llama-long`, `llama-256k` |
| `scripts/launch_llama.sh` | Invoked by 40 benchmark specs in `configs/*.json` |

## See

- Source: [patches/llama.cpp/UPSTREAM_BASE.txt](../../../patches/llama.cpp/UPSTREAM_BASE.txt)
- Source: [scripts/launch_llama.sh](../../../scripts/launch_llama.sh)
- Source: [scripts/build_engines.sh](../../../scripts/build_engines.sh)
