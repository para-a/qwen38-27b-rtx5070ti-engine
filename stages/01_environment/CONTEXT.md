# 01_environment - provision container and measure ceilings

One job: verify the frozen CUDA 13.0 `qwen38-engine` Distrobox container, Btrfs NOCOW storage, and measured RTX 5070 Ti hardware ceilings.

## Inputs
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../_shared/hardware-ceilings.md`
- Reference (every run): `../../container/Containerfile`
- Reference (every run): `../../container/setup_box.sh`

Do NOT load: `stages/02`–`05`, `configs/`, `patches/`, `logs/`, or `_archive/`.

## Process
1. Confirm `container/Containerfile` pins CUDA `13.0` (never `nvcc 13.2.78`, per `_shared/constraints.md`).
2. Run `bash container/setup_box.sh` if the `qwen38-engine` Distrobox does not yet exist.
3. Verify Btrfs NOCOW (`lsattr -d models/`) and measure live hardware roof-lines: `distrobox enter qwen38-engine -- /home/para/llm-engine/box-home/venv/bin/python scripts/gpu_microbench.py`.
4. Record container image, CUDA/PyTorch versions, and measured bandwidth/GEMM/NVMe baselines into `output/env-report.md` (updating `_shared/hardware-ceilings.md` only if hardware changes).

## Outputs
- `env-report.md` -> `output/`
- `check.md` -> `output/`

## Check
Verify inside `qwen38-engine` that `nvcc --version` reports `13.0` (not `13.2.78`), PyTorch sees RTX 5070 Ti `sm_120`, and measured GDDR7 D2D copy bandwidth is within 5% of `754.7 GB/s`. Write `output/check.md` starting with `pass` or `fail: <why>`.
