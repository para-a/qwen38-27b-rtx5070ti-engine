---
type: process
status: verified
verified_date: 2026-12-05
consumes:
  - ../objects/runtime/container-box.md
  - ../objects/engines/llama-cpp-patches.md
  - ../objects/engines/exllamav3-patches.md
produces:
  - ../objects/engines/llama-cpp-patches.md
  - ../objects/engines/exllamav3-patches.md
description: Edit, compile inside frozen CUDA 13.0 container, unit-test, and export custom engine patches
---

# rebuild-engine

Compiles custom `sm_120` kernel or Python changes inside `qwen38-engine` (pinned CUDA `13.0`), runs correctness tests, and re-exports clean `git format-patch` files into `patches/`.

## Input → Movement → Output

Takes a code edit on branch `custom-rtx5070ti` inside local `engines/llama.cpp`, `engines/exllamav3`, or `engines/tabbyAPI`. Compiles strictly against `/usr/local/cuda-13.0` (never `nvcc 13.2.78`), runs `test-backend-ops` / `cuobjdump` / greedy `temp=0` equivalence, commits cleanly in the engine repo, and regenerates `patches/<engine>/*.patch`. Outputs verified binaries and reproducible GitHub patches.

## Why this shape

`engines/` is gitignored (8,000+ upstream files & multi-GB build artifacts). Exporting every custom commit via `git format-patch` keeps the public repo small (`< 1 MiB`) while preserving 100% reproducible, `git am`-appliable diffs.

## Steps

1. Edit source inside `engines/<engine>/` on branch `custom-rtx5070ti`.
2. Build inside `qwen38-engine` with CUDA `13.0`:
   - `llama.cpp`: `distrobox enter qwen38-engine -- cmake --build /home/para/llm-engine/engines/llama.cpp/build -j16` (`scripts/build_engines.sh`)
   - `exllamav3`: `bash scripts/rebuild_exl3_cuda130.sh` (Python-only edits apply immediately via editable install).
3. Run unit tests (`test-backend-ops -o MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`) and check `0` register spills via `cuobjdump`.
4. Commit inside `engines/<engine>/` and export patches from the base SHA in `patches/<engine>/UPSTREAM_BASE.txt` via `git format-patch -o patches/<engine> <BASE>..HEAD`.

## If you change this

- **Hits:** Local binaries in `engines/`, `patches/<engine>/`, and [02_weights-and-patches](../../stages/02_weights-and-patches/CONTEXT.md).
- **Does not hit:** `models/` weights or `bin/qwen-serve` unless new env flags are introduced.

## Surfaces

| Surface | Role |
|---|---|
| Developer / Agent | Runs builds and exports patches inside `qwen38-engine` |

## See

- Objects: [container-box](../objects/runtime/container-box.md), [llama-cpp-patches](../objects/engines/llama-cpp-patches.md), [exllamav3-patches](../objects/engines/exllamav3-patches.md)
- Source: [scripts/build_engines.sh](../../scripts/build_engines.sh), [scripts/rebuild_exl3_cuda130.sh](../../scripts/rebuild_exl3_cuda130.sh)
