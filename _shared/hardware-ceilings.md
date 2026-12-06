# Hardware Ceilings - measured RTX 5070 Ti roof-lines and KV budgets

Measured on **2026-11-27** inside frozen container `qwen38-engine` (`nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`, `PyTorch 2.15.0+cu132`, `CUDA 13.2`, host driver `620.73.04`, CPU profile locked to `performance`, GPU idle before run).

## 1. Measured Hardware Microbenchmarks

| Metric | Measured (Median) | Measured (Peak) | Datasheet / Notes |
| :--- | ---: | ---: | :--- |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (`sm_120`, 70 SMs) | — | 15.5 GiB CUDA addressable; **14.21 GiB free** with Hyprland desktop |
| **GDDR7 Copy Bandwidth** (512 MiB D2D, stock) | **754.7 GB/s** | 765.1 GB/s | 84.2% of 896 GB/s spec @ 14,001 MHz |
| **GDDR7 Copy Bandwidth** (`+3000 MHz` mem OC, 2026-12-06) | **915.2 GB/s** | **927.3 GB/s** | **+21.3%**, `902.3 GB/s` worst of 150 runs (`0` bit errors, `16,801 MHz` CUDA P1 / `17,001 MHz` max, `3,007 MHz` SM, `43.6 °C`) |
| **BF16 GEMV Read Bandwidth** (512 MiB, `+3000 MHz` OC) | **989.9 GB/s** | **997.3 GB/s** | 92.7% of 1,075.3 GB/s P1 spec (~1 TB/s) |
| **BF16 GEMM (4096³)** | **97.39 TFLOPS** | 97.77 TFLOPS | 2827 MHz SM clock, 37 °C |
| **BF16 GEMM (8192³)** | **96.47 TFLOPS** | 97.15 TFLOPS | <1% thermal/clock drop under sustained load |
| **FP16 GEMM (4096³ / 8192³)** | **97.11 / 92.41 TFLOPS** | 97.62 / 95.83 TFLOPS | — |
| **PCIe Gen 5 × 16 Pinned H2D / D2H** | **52.06 / 58.10 GB/s** | — | Confirmed PCIe Gen 5 × 16 link active under load |
| **Crucial T705 NOCOW Cold Read / Write** | **7.31 / 4.36 GB/s** | — | `/home/para/llm-engine/models/` (`chattr +C`); startup floor **~1.5–2.0 s** for 10–12 GB weights |

### 1b. Measured Blackwell `sm_120` Quantized `MUL_MAT` & FP4 Roofline (`test-backend-ops`, `m=4096, k=14336`, 2026-12-05)

Clean single-process RTX 5070 Ti (`sm_120a`, CUDA `13.0.2`) kernel timings across decode (`n=1`), MTP verify (`n=4,5`), DFlash2 verify (`n=8`), and compute-bound prefill (`n=512`):

| Quant Format | Bits/wt | Matrix Size | `n=1` | `n=4` | `n=5` | `n=8` | `n=512` (Prefill) | Prefill TFLOPS | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`nvfp4`** (Blackwell W4A4) | `4.50` | `33.03 MB` | `19.63 us` | `31.51 us` | `38.73 us` | `54.84 us` | **`253.31 us`** | **`237.37`** | **2.44× BF16** at prefill, **2.94× slower** than `q4_K` at `n=8` (no `mmq-few`) |
| **`mxfp4`** (Blackwell W4A4) | `4.25` | `31.20 MB` | `27.56 us` | `41.51 us` | `43.19 us` | `62.96 us` | **`305.12 us`** | **`197.07`** | **2.02× BF16** at prefill, **3.38× slower** than `q4_K` at `n=8` |
| **`q4_K`** (`mmq-few` INT8) | `4.50` | `33.03 MB` | `19.37 us` | **`18.37 us`** | **`19.57 us`** | **`18.63 us`** | `511.34 us` | `117.59` | Used by `DFlash2-Q4_K_M` and `IQ3_S-mtp` `output.weight` |
| **`iq4_xs`** (`mmq-few` INT8) | `4.25` | `31.20 MB` | `19.69 us` | `25.31 us` | `26.48 us` | `24.85 us` | `471.62 us` | `127.50` | Used by `IQ3_XXS` `output.weight` (`675.4 MB`) |
| **`q3_K`** (`mmq-few` INT8) | `3.44` | `25.23 MB` | `20.93 us` | `24.60 us` | `23.88 us` | `23.79 us` | `673.55 us` | `89.27` | Pure bit-unpack (no LUT) |
| **`iq3_s`** (`mmq-few` INT8) | `3.44` | `25.23 MB` | `28.24 us` | `39.04 us` | `35.79 us` | `38.16 us` | `541.18 us` | `111.11` | `max-iq` primary quant (`32.5%` of weights) |
| **`iq3_xxs`** (`mmq-few` INT8) | `3.06` | `22.48 MB` | `25.84 us` | `34.98 us` | `35.11 us` | `35.96 us` | `560.63 us` | `107.25` | `fast` primary quant (`20.8%` of weights) |
| **`iq2_s`** (`mmq-few` INT8) | `2.56` | `18.81 MB` | `27.36 us` | `42.86 us` | `42.07 us` | `39.23 us` | `739.94 us` | `81.26` | `llama-256k` primary quant |
| **`q2_K`** (`mmq-few` INT8) | `2.625` | `19.27 MB` | **`11.90 us`** | `19.56 us` | `20.52 us` | `20.57 us` | `856.30 us` | `70.22` | Custom Phase 5 commit `172def9` |
| **1-bit `head-proxy` (`cf83ac0`)** | **`1.00`** | **`152.5 MiB`** *(full 248K head)* | `~255 us` | — | — | **`255.3 us`** *(n=7)* | — | **`626.4 GB/s`** | Custom Phase 6 `mma.sync.m16n8k32` (`REG:40, SMEM:0, SPILL:0`), 99.3–100% top-1 recall |

*Key insight:* Blackwell `NVFP4` W4A4 Tensor Cores double compute-bound prefill (`237.4 TFLOPS`), but single-user decode (`n=1..8`) is GDDR7 memory-bandwidth bound (`754.7 GB/s`)—even `jesdga95/basalt` converts FP4→BF16 for decode and never runs W4A4 during decode. Full-model `NVFP4` (`25.625B × 4.50 bpw = 13.42 GiB` weights alone; Basalt packs `14.0 GiB` no-drafter / `16.0 GiB` with DFlash2 before KV) physically exceeds a 16 GB RTX 5070 Ti (`12.6–14.2 GiB` desktop-free) and is bandwidth-capped at `~52 tok/s` plain (`~82–110 tok/s` DFlash2).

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
