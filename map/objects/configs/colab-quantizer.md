---
type: object
cluster: configs
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 25b9181
entity: colab/quantize_exl3.py
description: Resumable Colab EXL3 3.00/3.45 bpw quantizer and official shard-18 native MTP tensor grafter
---

# colab-quantizer

Resumable Google Colab quantization pipeline (`colab/quantize_exl3.py`, `colab/01_quantize_0bserverx_exl3.ipynb`, `colab/run_in_existing_l4_tab.py`) that converts `0bserverx` RVN BF16 weights to `3.00` & `3.45 bpw` EXL3 while grafting the 15 source (39 EXL3-split) native `mtp.*` tensors from `Qwen/Qwen3.8-27B` shard 18.

## Why this shape

`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` ships text-only without `mtp.*` weights, and quantizing a 27B BF16 checkpoint locally exceeds 16 GB VRAM. Running resumable quantization on Colab A100/L4 while grafting shard 18 `mtp.*` produces single-GPU `3.00 bpw` (full 262K ctx) and `3.45 bpw` (max-IQ) EXL3 models with native MTP drafting.

## Shape

- Key prefix handling for text-only vs multimodal `Qwen3_5ForCausalLM` (`colab/quantize_exl3.py:102-121`)
- Exact 15-tensor `mtp.*` graft assertion from shard 18 (`colab/quantize_exl3.py:154-164`)
- Configurable bitrates (`--bitrates 3.00,3.45 --embed-bits 8 --head-bits 6 --mtp-bits 4`) and Google Drive checkpoint resume + auto-unassign (`colab/01_quantize_0bserverx_exl3.ipynb:56-73`).

Citations: `colab/quantize_exl3.py:102-164,206`, `colab/01_quantize_0bserverx_exl3.ipynb:56-73`

## Connected to

- **owns:** Produced `models/exl3/0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-{3.00,3.45}bpw/` *(local gitignored)*
- **owned-by:** [02_weights-and-patches](../../../stages/02_weights-and-patches/CONTEXT.md)
- **joins:** [exllamav3-patches](../engines/exllamav3-patches.md) (requires `0001`–`0003` MTP/prefix/BF16 GDN patches to load!)
- **looks-like-but-is-not:** `scripts/download_mtp_longctx.sh` (downloads pre-built Track B `GSQ-RCO` GGUFs directly from Hugging Face)

## If you change this

- **Hits:** Output directory naming expected by `configs/tabby/037*`–`040*` (`model_name: 0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-*bpw`) and `scripts/seed_sparse_head.py:20`.
- **Does not hit:** Track B GGUF modes or `llama.cpp` patches.

## Surfaces

| Surface | Role |
|---|---|
| Google Colab (A100/L4) | Runs `01_quantize_0bserverx_exl3.ipynb` / `quantize_exl3.py` |
| Local `models/exl3/` | Receives downloaded quantized safetensors |

## See

- Source: [colab/quantize_exl3.py](../../../colab/quantize_exl3.py)
- Source: [colab/01_quantize_0bserverx_exl3.ipynb](../../../colab/01_quantize_0bserverx_exl3.ipynb)
