# Hardware Ceilings - measured RTX 5070 Ti roof-lines and KV budgets

Measured on **2026-11-27** inside frozen container `qwen38-engine` (`nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, host driver `620.73.04`, CPU profile locked to `performance`, GPU idle before run).

## 1. Measured Hardware Microbenchmarks

| Metric | Measured (Median) | Measured (Peak) | Datasheet / Notes |
| :--- | ---: | ---: | :--- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (`sm_120`, 70 SMs) | — | 15.5 GiB CUDA addressable; **14.21 GiB free** with Hyprland desktop |
| **GDDR7 Copy Bandwidth** (512 MiB D2D) | **754.7 GB/s** | 765.1 GB/s | 84.2% of 896 GB/s spec @ 14,001 MHz |
| **BF16 GEMM (4096³)** | **97.39 TFLOPS** | 97.77 TFLOPS | 2827 MHz SM clock, 37 °C |
| **BF16 GEMM (8192³)** | **96.47 TFLOPS** | 97.15 TFLOPS | <1% thermal/clock drop under sustained load |
| **FP16 GEMM (4096³ / 8192³)** | **97.11 / 92.41 TFLOPS** | 97.62 / 95.83 TFLOPS | — |
| **PCIe Gen 5 × 16 Pinned H2D / D2H** | **52.06 / 58.10 GB/s** | — | Confirmed PCIe Gen 5 × 16 link active under load |
| **Crucial T705 NOCOW Cold Read / Write** | **7.31 / 4.36 GB/s** | — | `/home/para/llm-engine/models/` (`chattr +C`); startup floor **~1.5–2.0 s** for 10–12 GB weights |

## 2. Model Geometry (`Qwen3.8-27B` / `0bserverx` RVN, `qwen3_5_text`)
- **Layers:** 64 total = **48 Gated DeltaNet** (constant recurrent state ~148 MiB/slot in FP32, ~74 MiB in FP16) + **16 Full-Attention GQA** (`24` Q heads, `4` KV heads, `head_dim = 256`, `hidden_size = 5120`, `intermediate_size = 17408`).
- **Vocabulary / LM Head:** `vocab_size = 248,320` (`tie_word_embeddings = false` $\rightarrow$ `lm_head` is **1.271B params**, ~0.85–0.95 GB!).
- **Exact KV Bytes / Token (16 full-attn layers):**
  - `FP16`: **65,536 B/tok** (8.59 GB @ 128K, 17.18 GB @ 256K)
  - `Q8`: **32,768 B/tok** (4.29 GB @ 128K, 8.59 GB @ 256K)
  - `Q4`: **16,384 B/tok** (**2.15 GB @ 128K**, **4.29 GB @ 256K**)
  - `Q3` / `4,2` (`EXL3`): **12,288 B/tok** (**1.61 GB @ 128K**, **3.22 GB @ 256K**)
- **Speculative Drafters:**
  - Native 1-layer MTP (`mtp_num_hidden_layers = 1`, `mtp_use_dedicated_embeddings = false`): ~0.35–0.45 GB layer + shared LM head (prime target for draft vocab pruning!).
  - `incoai/Qwen3.8-27B-DFlash2`: 5 layers, **all `sliding_window = 2048`** (constant ~16 MiB draft KV even at 262K!), `block_size = 8`, `1.14 GB` (`Q4_K_M` GGUF) / `~0.95 GB` (`EXL3 4.0 bpw`).

## 3. Theoretical Ceilings (`scripts/ceiling.py`, 754.7 GB/s, 96.5 TFLOPS BF16, MFU 0.5)

### Track B1: `0bserverx` GSQ-RCO `IQ3_S-mtp` (12.25 GB, Q8 KV)
| Mode | 4K Ctx | 32K Ctx | 64K Ctx | 128K Ctx | 256K Ctx |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Decode `c1`, no spec (`a=1.0`) | **63 tok/s** | 59 tok/s | 54 tok/s | 47 tok/s | 37 tok/s |
| Decode `c1`, MTP $k=1$ (`a=1.75`) | **100 tok/s** | 93 tok/s | 87 tok/s | 76 tok/s | 61 tok/s |
| Decode `c1`, MTP $k=2$ (`a=2.25`) | **117 tok/s** | 110 tok/s | 103 tok/s | 91 tok/s | 74 tok/s |
| Decode `c1`, MTP $k=3$ (`a=2.60`) | **124 tok/s** | 117 tok/s | 110 tok/s | 98 tok/s | 81 tok/s |
| Practical Prefill (BF16 50% MFU) | **880 tok/s** | **798 tok/s** | 721 tok/s | 605 tok/s | 457 tok/s |

### Track B2: `0bserverx` GSQ-RCO `IQ3_XXS` (10.12 GB) + `DFlash2 Q4_K_M` (1.14 GB, Q4 KV)
| Mode | 4K Ctx | 32K Ctx | 64K Ctx | 128K Ctx | 256K Ctx |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Decode `c1`, no spec (`a=1.0`) | **74 tok/s** | 71 tok/s | 67 tok/s | 62 tok/s | 52 tok/s |
| Decode `c1`, `DFlash2` (`a=3.0`) | **200 tok/s** | 192 tok/s | 184 tok/s | 169 tok/s | 146 tok/s |
| Decode `c1`, `DFlash2` (`a=4.0`) | **267 tok/s** | 256 tok/s | 245 tok/s | 225 tok/s | 194 tok/s |

### Track A1: Custom Colab `0bserverx` RVN `EXL3 3.00 bpw` (~9.5 GB VRAM + Q3/4,3 KV $\rightarrow$ Full 262K!)
| Mode | 4K Ctx | 32K Ctx | 128K Ctx | 256K Ctx |
| :--- | ---: | ---: | ---: | ---: |
| Decode `c1`, no spec (`a=1.0`) | **74 tok/s** | 72 tok/s | 64 tok/s | 57 tok/s |
| Decode `c1`, MTP $k=2$ (`a=2.30`) | **136 tok/s** | 132 tok/s | 121 tok/s | 109 tok/s |
| Decode `c1`, `DFlash2 EXL3` (`a=3.50`) | **231 tok/s** | 224 tok/s | 203 tok/s | **181 tok/s** |
| Practical Prefill (BF16 50% MFU) | **924 tok/s** | **834 tok/s** | 625 tok/s | 469 tok/s |

### Track A2: Custom Colab `0bserverx` RVN `EXL3 3.45 bpw` (~10.9 GB VRAM + Q4 KV $\rightarrow$ 128K–192K Max-IQ!)
| Mode | 4K Ctx | 32K Ctx | 128K Ctx | 192K Ctx |
| :--- | ---: | ---: | ---: | ---: |
| Decode `c1`, no spec (`a=1.0`) | **65 tok/s** | 63 tok/s | 55 tok/s | 51 tok/s |
| Decode `c1`, MTP $k=2$ (`a=2.30`) | **123 tok/s** | 119 tok/s | 107 tok/s | 100 tok/s |

*(Note: Practical prefill assumes 50% of measured 96.5 TFLOPS BF16 GEMM; INT8/FP8 prefill kernels can exceed this ceiling by up to ~1.7–2×.)*
