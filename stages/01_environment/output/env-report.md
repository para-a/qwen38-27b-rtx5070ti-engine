# Environment Report - Phase 5 verified container & roof-lines

- **Date verified:** 2026-11-27 (re-verified 2026-12-01)
- **Container:** `qwen38-engine` Distrobox (`Ubuntu 24.04` + pinned **CUDA `13.0.2`** via [Containerfile](../../../container/Containerfile); `nvcc 13.2.78` avoided per [_shared/constraints.md](../../../_shared/constraints.md))
- **Isolated Python:** `box-home/venv` (uv Python `3.12.16`, `TORCH_CUDA_ARCH_LIST=12.0`)
- **Host isolation:** Zero host CUDA or host Python `3.14` modifications (`paru -Syu`-immune)
- **Storage:** `models/` Btrfs NOCOW (`chattr +C`), `7.31 GB/s` cold read / `4.36 GB/s` write
- **Measured GPU ceilings:** RTX 5070 Ti (`sm_120`, 70 SMs, `16,303 MiB`), `754.7 GB/s` GDDR7 copy, `97.39 TFLOPS` BF16, `52.06 / 58.10 GB/s` PCIe Gen5 × 16 — full tables in [_shared/hardware-ceilings.md](../../../_shared/hardware-ceilings.md).
