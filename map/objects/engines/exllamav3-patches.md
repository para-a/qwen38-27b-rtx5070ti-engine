---
type: object
cluster: engines
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 13dad37
entity: patches/exllamav3/UPSTREAM_BASE.txt
description: Six custom ExLlamaV3 sm_120 patches (-384 MiB leak fix, R<=2 INT8 GEMV bypass, SparseHead fixes) and seeder
---

# exllamav3-patches

Track A engine (`engines/exllamav3` branch `custom-rtx5070ti @ 13dad37`, editable-installed in `box-home/venv`, exported as 6 patches in `patches/exllamav3/`), its launcher `scripts/launch_tabby.sh`, and `scripts/seed_sparse_head.py`.

## Why this shape

Stock `ExLlamaV3 v1.6.7` could not load native `mtp.*` on text-only `Qwen3_5ForCausalLM`, leaked `384 MiB` across 48 dead `qkvz_carrier` GDN tensors, missed fast `exl3_gemv_int8_sq` on `R<=2` projections, and spiked `320 + 150 MiB` during pre-seeded `SparseHead` rebuilds. Pre-seeding `SparseHead` (`seed_sparse_head.py`) also flipped `sdh=16384` from `-39.5%` cold loss into `+6.7%` to `+21.6%` speedup.

## Shape

- Upstream base: `turboderp-org/exllamav3 @ 8c593e4 (v1.6.7)` (`patches/exllamav3/UPSTREAM_BASE.txt:1-3`)
- Patch series (`patches/exllamav3/0001`–`0006`):
  - `0001`–`0003`: Text-only `Qwen3_5MTPModel`, `model.*` prefix auto-detect, GDN FP32→BF16 weight normalization
  - `0004`: Zero-stride `qkvz_carrier` fix (`-384 MiB` VRAM) + `EXL3_MGEMM_INT8_BYPASS` routing `R<=2` to `exl3_gemv_int8_sq` (`+13.8%` MTP, `+19.5%` 256K)
  - `0005`–`0006`: `reconstruct_columns` `max_blocks 64->8` (`-280 MiB`) + `SparseHead._install` 1,024-col chunking (`-150 MiB`)
- Launcher margin: `EXL3_AUTOSPLIT_MARGIN_MB="${EXL3_AUTOSPLIT_MARGIN_MB:-96}"` (`scripts/launch_tabby.sh:16`) recovers `160 MiB` on single-GPU loads.
- Shortlist seeder: `scripts/seed_sparse_head.py` writes `box-home/.cache/exllamav3/token_stats/e431518ee9ad94cd.pt`.

Citations: `patches/exllamav3/UPSTREAM_BASE.txt:1-3`, `scripts/launch_tabby.sh:15-16`, `scripts/seed_sparse_head.py:1-30`

## Connected to

- **owns:** `patches/exllamav3/0001`–`0006`, `box-home/.cache/exllamav3/token_stats/e431518ee9ad94cd.pt` *(local gitignored)*
- **owned-by:** [container-box](../runtime/container-box.md) (`box-home/venv` editable install pointing at `engines/exllamav3/`)
- **joins:** [tabbyapi-webui](tabbyapi-webui.md), [qwen-serve](../runtime/qwen-serve.md), [colab-quantizer](../configs/colab-quantizer.md)
- **looks-like-but-is-not:** [llama-cpp-patches](llama-cpp-patches.md) (Track B GGUF engine)

## If you change this

- **Hits:** All 4 Track A modes (`exl3-fast`, `exl3-maxiq`, `long`, `256k`), `scripts/launch_tabby.sh` (46 refs), and `patches/exllamav3/` (C++/CUDA changes require `rebuild_exl3_cuda130.sh`; Python-only edits take effect immediately via editable install).
- **Does not hit:** Track B `llama.cpp` modes or GGUF weights.

## Surfaces

| Surface | Role |
|---|---|
| `scripts/launch_tabby.sh` | Runs TabbyAPI with `ExLlamaV3` backend inside `qwen38-engine` |
| `scripts/seed_sparse_head.py` | Regenerates cached 248K token frequency profile |

## See

- Source: [patches/exllamav3/UPSTREAM_BASE.txt](../../../patches/exllamav3/UPSTREAM_BASE.txt)
- Source: [scripts/launch_tabby.sh](../../../scripts/launch_tabby.sh)
- Source: [scripts/seed_sparse_head.py](../../../scripts/seed_sparse_head.py)
- Source: [scripts/rebuild_exl3_cuda130.sh](../../../scripts/rebuild_exl3_cuda130.sh)
