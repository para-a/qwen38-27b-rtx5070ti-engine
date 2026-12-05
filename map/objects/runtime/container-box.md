---
type: object
cluster: runtime
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 25b9181
entity: container/Containerfile
description: Frozen paru-Syu-immune Ubuntu 24.04 + CUDA 13.0.2 Distrobox and Btrfs NOCOW runtime anchors
---

# container-box

Rootless Podman Distrobox `qwen38-engine` defined by `container/Containerfile` and `container/setup_box.sh`, isolating CUDA `13.0.2` and Python `3.12` (`box-home/venv`) from CachyOS rolling updates.

## Why this shape

CachyOS rolling `paru -Syu` upgrades host Python (`3.14`) and host libraries; additionally `nvcc 13.2.78` on `sm_120a` miscompiles `llama.cpp` `IQ1_S`/`IQ2_S`/`IQ3_S` `MUL_MAT` (`ERR > 0.43`). Pinning `nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04` inside a dedicated Distrobox with isolated `--home /home/para/llm-engine/box-home` guarantees reproducible `sm_120` builds and zero host pollution.

## Shape

- Base image pin: `FROM docker.io/nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04` + `TORCH_CUDA_ARCH_LIST="12.0"` (`container/Containerfile:4,8`)
- Hardcoded Distrobox mounts: `--home /home/para/llm-engine/box-home` and `--volume /home/para/llm-engine:/home/para/llm-engine:rw` (`container/setup_box.sh:24-28`)
- Note: `container/setup_box.sh:8,39` still shows the initial `cuda132` image tag/comment from Day 1; live `Containerfile:4` and `/usr/local/cuda-13.0` inside `qwen38-engine` are authoritative (code wins over stale script comments).
- Local gitignored runtime mounts: `box-home/` (venv + `SparseHead` cache + HF cache), `models/` (`chattr +C` Btrfs NOCOW, 65 GB), `engines/` (compiled binaries).

Citations: `container/Containerfile:4-11`, `container/setup_box.sh:22-40`

## Connected to

- **owns:** `qwen38-engine` container, `box-home/venv`, `box-home/.cache/exllamav3/token_stats/`
- **owned-by:** Host Podman + NVIDIA CDI (`nvidia.com/gpu=all`)
- **joins:** [qwen-serve](qwen-serve.md), [llama-cpp-patches](../engines/llama-cpp-patches.md), [exllamav3-patches](../engines/exllamav3-patches.md)
- **looks-like-but-is-not:** Host Arch/CachyOS `/usr/bin/python3` (`3.14`), which runs only lightweight host harness scripts (`quality_gate.py`, `links.py`)

## If you change this

- **Hits:** `box-home/` mount path, all `distrobox enter qwen38-engine` callers (`bin/qwen-serve`, `scripts/launch_*.sh`, `scripts/build_engines.sh`), and `sm_120` kernel compilation correctness.
- **Does not hit:** Model weights stored in `models/` or exported patches in `patches/`.

## Surfaces

| Surface | Role |
|---|---|
| Host Podman / Distrobox | Mounts `box-home/` and `/home/para/llm-engine` into `qwen38-engine` |
| `bin/qwen-serve` & `scripts/launch_*.sh` | Executes inference servers inside `qwen38-engine` |

## See

- Source: [container/Containerfile](../../../container/Containerfile)
- Source: [container/setup_box.sh](../../../container/setup_box.sh)
