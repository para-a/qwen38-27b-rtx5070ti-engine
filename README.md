# Qwen3.8-27B Personalized Blackwell (`sm_120`) Local Inference Engine

A self-contained, update-proof, custom-kernel local LLM serving stack engineered specifically for **`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` (RVN)** on an **NVIDIA GeForce RTX 5070 Ti (16 GB GDDR7, Blackwell `sm_120`, 70 SMs)** + **AMD Ryzen 7 9850X3D** running CachyOS Linux (Hyprland / Caelestia desktop).

Built through systematic, noise-controlled hill-climbing following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill), this project combines **two custom-patched CUDA inference engines** inside a frozen **`paru -Syu`-immune** container, custom Colab-quantized `EXL3` weights with grafted native `MTP`, local `DFlash2` block-diffusion drafting, and **13 custom Blackwell `sm_120` kernel and memory patches** (`7` on `llama.cpp`, `6` on `ExLlamaV3`) — including a **1-bit full-vocab INT8 Tensor Core draft head proxy** (`152.5 MiB`, `626.4 GB/s`, `0` register spills) inspired by [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and a corpus-frequency-seeded `SparseHead` shortlist inspired by [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090).

### Headline Achievements (Strict `<= 14.0 GiB` Model VRAM Cap, `0` Host Swap)

| Metric | Baseline (`000`) | Phase 6 Champion | Net Gain |
| :--- | ---: | ---: | ---: |
| **Single-User Decode (`c1`, Thinking OFF)** | `56.20 tok/s` | **`122.8–125.4 tok/s`** (`198 tok/s` Python) | **`2.23×` (+123%)** |
| **Single-User Decode (`c1`, Thinking ON)** | — | **`105.3–112.9 tok/s`** (`fast`) / **`100.9 tok/s`** (`max-iq`) | Verified separately |
| **Max-IQ GGUF `IQ3_S-mtp5` (`64K`, `+0.95%` PPL)** | `94.0–96.3 tok/s` (Ph. 5) | **`110.99 tok/s`** OFF (`154.2` Py) / **`100.85`** ON | **`+18.1%`** (`+11%` ON, TTFT `-30%`) |
| **Long-Context `160K` `IQ3_XXS-mtp5` (`llama-long`)** | `99.0–102.3 tok/s` (Ph. 5) | **`114.63 tok/s`** (`150.8` Py, `719` @ 154K) | **`+12.1%`** clock-matched (6/6 prompts) |
| **Max-IQ `EXL3 3.45 bpw` Decode (`32K`)** | `98.06 tok/s` (Ph. 4) | **`119.21 tok/s`** (`195.2 tok/s` Python) | **`+21.6%`** |
| **Full Native `262,144` Context Decode** | `47.11 tok/s` (`EXL3`) | **`63.32 tok/s`** (`llama-256k`) / **`56.28 tok/s`** (`EXL3 3.00`) | **`+19.5%`** on EXL3 (`99%` of ceiling!) |
| **93K / 154K / 216K Needle Ingestion (`llama.cpp`)** | `266 / 172 / 118 tok/s` | **`1,085 / 719 / 612 tok/s`** | **`4.08× / 4.18× / 5.18×` faster** |
| **VRAM Reclaimed by Custom Patches** | — | **`-384 MiB` (`ExLlamaV3`) / `-430 to -1,024 MiB` (`llama.cpp`)** | Zero F16 KV scratchpad |
| **Quality & Full-Context Needle Gates** | — | **6/6 PASS** on all 8 modes (up to `246,438` real tokens) | `3/3` needles recalled |

---

## 1. Quick Start

Host wrappers are symlinked into `~/.local/bin/` (`qwen-serve` and `qwen-stop`):

```bash
# Start the default overall champion (Track B `fast`: 125.4 tok/s, 96K ctx, 13.03 GiB)
qwen-serve

# Switch modes cleanly (automatically stops any prior server & adapts to live desktop VRAM)
qwen-serve --mode exl3-maxiq   # Highest EXL3 precision (3.45 bpw + DFlash2, 119.2 tok/s, 32K)
qwen-serve --mode exl3-fast    # Fast EXL3 3.00 bpw + DFlash2 (115.5 tok/s, 1759 prefill, 96K)
qwen-serve --mode max-iq       # Highest GGUF IQ3_S precision (+0.95% PPL, 111.0 tok/s, 64K)
qwen-serve --mode llama-long   # 160K ctx + MTP5 + 1-bit Proxy (114.6 tok/s, 719 tok/s @ 154K)
qwen-serve --mode long         # 160K ctx EXL3 3.00 bpw + MTP (94.6 tok/s, 808 tok/s @ 93K)
qwen-serve --mode 256k         # Full native 262,144 ctx at 3.00 bpw EXL3 (56.3 tok/s)
qwen-serve --mode llama-256k   # Full native 262,144 ctx at IQ2_S (63.3 tok/s, 612 tok/s @ 216K)

# Override context window, DDR5 prompt cache (default 12288 MiB), or port explicitly
qwen-serve --mode fast --ctx 65536 --cache-ram 12288 --port 8000

# Check server health, loaded model, temperature, power & VRAM
qwen-serve --status

# Stop server and ensure host power profile is restored to `balanced`
qwen-stop
```

### Browser Chat UI & OpenAI-Compatible API

- **Browser Chat UI (all 8 modes):** Open **`http://127.0.0.1:8000/`** in your browser (serves `llama.cpp`'s built-in Llama Chat on Track B, and redirects to TabbyAPI's built-in chat client `/ui/` + `/ui/status` on Track A).
- **OpenAI API Base URL (for apps/clients/curl):** `http://127.0.0.1:8000/v1` (note: `/v1` is an API prefix for `/v1/models` and `/v1/chat/completions`, not a browser webpage).

```bash
# Thinking OFF (fast direct answers)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-RVN-fast",
    "messages": [{"role": "user", "content": "Write a concise Python quicksort."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": false}
  }'

# Thinking ON (deep reasoning in `<think>...</think>` / `reasoning_content`)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-RVN-fast",
    "messages": [{"role": "user", "content": "Prove sqrt(2) is irrational."}],
    "temperature": 0.6,
    "max_tokens": 1024,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

---

## 2. All 8 Serving Modes (Complete Phase 6 Benchmarks)

All decode speeds are **medians of 6 diverse prompts** (Python, C++, creative prose, reasoning, bash, JSON) at `temperature=0.6`, measured with GPU power profile locked to `performance` and restored to `balanced` afterward. **Thinking OFF** and **Thinking ON** are always measured and reported separately.

| Mode (`--mode`) | Track / Engine | Quantization & Drafter | Max Ctx | `c1` Decode OFF (Py Peak) | `c1` Decode ON | Prefill 4K / 32K | Long-Ctx Needle Speed | Peak Model VRAM | Quality Gate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fast`** *(default)* | Track B (`llama.cpp @ cf83ac0`) | `GSQ-RCO IQ3_XXS` + `DFlash2 Q4_K_M` + **1-bit Proxy `K=256`** | **96K** | **`122.8–125.4`** (`198.3`) | **`105.3–112.9`** | **`1,718–1,760 / 1,590–1,658`** | **`1,085 tok/s`** (`92.6K`, `85.3s`) | **`~13.18 GiB`** | **6/6 PASS** (`3/3`) |
| **`exl3-maxiq`** | Track A (`ExLlamaV3 @ 13dad37`) | `EXL3 3.45 bpw` + `DFlash2 4.0 bpw` (seeded `sdh=16k`) | **32K** | **`119.21`** (`195.2`) | — | `1,043 / 1,030`* | `869 tok/s` (`30.9K`) | `13.73 GiB` | **6/6 PASS** (`3/3`) |
| **`exl3-fast`** | Track A (`ExLlamaV3 @ 13dad37`) | `EXL3 3.00 bpw` + `DFlash2 4.0 bpw` (`cs=1024`, `sdh=16k`) | **96K** | **`115.52`** (`183.2`) | **`96.41`** | **`1,668 / 1,759`** | `1,138 tok/s` (`92.6K`, `81.3s`) | `13.52 GiB` | **6/6 PASS** (`3/3`) |
| **`llama-long`** | Track B (`llama.cpp @ cf83ac0`) | `GSQ-RCO IQ3_XXS-mtp5` + **1-bit Proxy `K=128`** (`q4_0` KV) | **160K** | **`114.63`** (`150.8`, **+12.1%**) | — | **`1,602 / 1,489`** | **`719 tok/s`** (`154.1K`, `214.3s`) | **`~13.60 GiB`** | **6/6 PASS** (`3/3`) |
| **`max-iq`** | Track B (`llama.cpp @ cf83ac0`) | `GSQ-RCO IQ3_S-mtp5` + **1-bit Proxy `K=128`** (`+0.95%` PPL) | **64K** | **`110.99`** (`154.2`, **+18.1%**) | **`100.85`** (**+11%**) | **`1,750 / 1,593`** | **`1,138 tok/s`** (`61.7K`, `54.2s`) | **`~13.27 GiB`** | **6/6 PASS** (`3/3`) |
| **`long`** | Track A (`ExLlamaV3 @ 13dad37`) | `EXL3 3.00 bpw` + native `MTP` (`sdh=0`, `R<=2` bypass) | **160K** | **`94.59`** (`118.3`) | — | `1,298 / 1,441` | **`808 tok/s`** (`92.6K`) / `790` (`154K`) | `13.38 GiB` | **6/6 PASS** (`3/3`) |
| **`llama-256k`** | Track B (`llama.cpp @ cf83ac0`) | `GSQ-RCO IQ2_S` non-spec (`q4_0` KV MMA, `-ub 256/128`) | **262,144** | **`63.32`** | — | **`1,742 / 1,618`** | **`612 tok/s`** (`215.8K`, `352.6s`) | `13.58 GiB` | **6/6 PASS** (`3/3`) |
| **`256k`** | Track A (`ExLlamaV3 @ 13dad37`) | `EXL3 3.00 bpw` non-spec (`"3,2"` KV, `R<=2` bypass) | **262,144** | **`56.28`** | — | `1,070 / 995` | `579 tok/s` (`123K`) / `520` (`246.4K`) | `13.42 GiB` | **6/6 PASS** (`3/3`) |

*\*`exl3-maxiq` long prefill measured at 24K (16,219 prompt tokens inside 32K window).*  
*Note on Live Desktop VRAM:* Both tracks in `qwen-serve` automatically read live `nvidia-smi` free VRAM before launch and gracefully down-step context or micro-batch (`-ub` / `chunk_size`) if heavy desktop apps (Firefox + Discord + Quickshell) consume `2.5–3.5 GiB` of GPU memory, unless you explicitly pass `--ctx N`.

### Which Mode Should I Use?
- **Everyday coding, chat & reasoning (`<= 96K`):** **`qwen-serve --mode fast`** (`125.4 tok/s` OFF / `112.9` ON, `1,760` prefill, lowest VRAM `13.03 GiB`).
- **Maximum precision for tough coding/reasoning (`<= 32K`):** **`qwen-serve --mode exl3-maxiq`** (`3.45 bpw` EXL3, `119.2 tok/s`, `195 tok/s` Python!).
- **Maximum precision up to `64K`:** **`qwen-serve --mode max-iq`** (`IQ3_S-mtp5 + 1-bit Proxy`, `+0.95%` PPL vs F16, **`111.0 tok/s`** OFF / **`100.9`** ON, `1,750 tok/s` prefill).
- **Large repos / docs (`100K–160K`):** **`qwen-serve --mode llama-long`** (**`114.6 tok/s`**, `151 Py`, `1,602` prefill) or **`--mode long`** (`EXL3 3.00 bpw` + MTP, `94.6 tok/s`).
- **Entire codebases / books (`160K–262,144`):** **`qwen-serve --mode 256k`** (higher `3.00 bpw` EXL3 weight quality at `56.3 tok/s` = 99% of theoretical bandwidth ceiling!) or **`--mode llama-256k`** (fastest `256K` decode `63.3 tok/s` and prefill `1,742 tok/s`).

---

## 3. Hardware Baseline & Theoretical Ceilings

Measured directly via [`scripts/gpu_microbench.py`](scripts/gpu_microbench.py) (see [`_shared/hardware-ceilings.md`](_shared/hardware-ceilings.md) for full derivations):

- **GPU:** NVIDIA GeForce RTX 5070 Ti (`GB203`, Blackwell `sm_120`, 70 SMs, 16,303 MiB GDDR7, Driver `620.73.04`, CUDA UMD `13.5`)
  - **GDDR7 Copy Bandwidth (512 MiB D2D):** **`754.7 GB/s`** median (`765.1 GB/s` peak, 84.2% of 896 GB/s spec)
  - **BF16 / FP16 GEMM (`4096³`):** **`97.39 / 97.11 TFLOPS`** (`96.47 TFLOPS` sustained at `8192³`, <1% thermal throttle)
  - **PCIe Gen 5 × 16 Pinned H2D / D2H:** **`52.06 / 58.10 GB/s`**
- **CPU & RAM:** AMD Ryzen 7 9850X3D (8C/16T Zen 5, AVX-512 VNNI/BF16, 96 MiB L3), 30.89 GiB DDR5 + 30.9 GiB `zram0` (kept strictly at `0` swap spill)
- **Storage:** Crucial T705 4 TB PCIe Gen 5 × 4 NVMe — `/home/para/llm-engine/models/` configured with Btrfs `chattr +C` (NOCOW): **`7.31 GB/s` cold read / `4.36 GB/s` write** (2–8s cold server startup).

### Model Architecture (`0bserverx/Qwen3.8-27B` RVN, `qwen3_5_text`)
- **64 layers hybrid:** **48 Gated DeltaNet (GDN)** linear-recurrent layers (constant ~74 MiB FP16 state regardless of context length!) + **16 Full-Attention GQA** layers (`24` Q heads, `4` KV heads, `head_dim = 256`, `hidden_size = 5120`, `intermediate_size = 17408`).
- **Untied 248,320 vocabulary:** `lm_head` alone is `1.271B` parameters (~0.85–0.95 GB) — making `DFlash2` anchor-row pruning and pre-seeded `SparseHead` shortlist huge wins.
- **Tiny KV footprint (only 16 attention layers!):** `Q4` KV is only **`16,384 B/tok`** (`2.15 GB` at 128K, `4.29 GB` at 256K), and `EXL3 "3,2"` KV is only **`~10.2 KB/tok`** (`~2.68 GB` at 262,144!), which is why a **27B model fits full native 262,144 context on a 16 GB GPU**!

---

## 4. `paru -Syu`-Immune Architecture & Model Pipeline

### Frozen Container (`qwen38-engine`)
- Built from [`container/Containerfile`](container/Containerfile) (`nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04`) as a rootless Podman Distrobox with isolated `$HOME` (`/home/para/llm-engine/box-home`) and isolated Python `3.12` `uv` venv (`/home/para/llm-engine/box-home/venv`).
- **Zero host pollution:** Neither host Python `3.14` nor host CachyOS CUDA packages are touched. Running `paru -Syu` on the host cannot break PyTorch, `exllamav3_ext`, or `llama-server`.
- **Critical Compiler Finding — Why CUDA `13.0` (Not `13.2.78`):** Our initial `test-backend-ops` check caught a confirmed **`nvcc 13.2.78` `sm_120a` miscompilation bug** on `IQ1_S`/`IQ2_S`/`IQ3_S` `MUL_MAT` (`ERR = 0.43–1.07`). Pinning CUDA **`13.0.2`** inside `qwen38-engine` passed **`2,791 / 2,791` `MUL_MAT` tests** cleanly.

### Custom Model & Quantization Pipeline
- **Track A (`ExLlamaV3` Custom Colab Quants):** Quantized `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` directly from BF16 on Google Colab (`A100`/`L4`) using [`colab/quantize_exl3.py`](colab/quantize_exl3.py), grafting the official 39 `mtp.*` native Multi-Token Prediction tensors from `Qwen/Qwen3.8-27B` shard 18:
  - `0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw` (`11 GB` on disk, `~9.8 GB` GPU weights)
  - `0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.45bpw` (`13 GB` on disk, `~11.1 GB` GPU weights)
  - `Qwen3.8-27B-DFlash2-EXL3-4.0bpw` (`1.1 GB` local EXL3 conversion of `incoai/Qwen3.8-27B-DFlash2`, 5 layers, `sliding_window = 2048` → constant ~16 MiB draft KV even at 256K)
- **Track B (`llama.cpp` `GSQ-RCO` GGUFs):**
  - `RVN-GSQ-RCO-IQ3_XXS.gguf` (`9.5 GB`) + `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (`1.1 GB`)
  - `RVN-GSQ-RCO-IQ3_S-mtp.gguf` (`12 GB`, `+0.95%` PPL vs F16)
  - `RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_XXS-mtp.gguf` (`9.9 GB`)
  - `RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf` (`9.1 GB`)
  - All Track B modes offload `token_embd.weight=CPU` (`~1.2 GB` saved on VRAM, negligible single-row gather over PCIe Gen 5 × 16).

---

## 5. Deep Dive: All 13 Custom Blackwell `sm_120` Patches

### Track B — `llama.cpp` (`branch: custom-rtx5070ti @ cf83ac0`, 7 commits, `+1,095 / -80` lines across 24 files)

1. **`ef7c1d4` — Blackwell `mmq-few.cu` INT8 Tensor-Core Decoders (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`) + RTX 5070 Ti `min_ncols`:**  
   Profiling `RVN-GSQ-RCO-IQ3_XXS.gguf` showed **66.2% of model weights** lacked `mmq-few` INT8 MMA (`mma.sync.m16n8k32`) decoders and fell back to scalar `MMVQ` during `DFlash2` `ncols=8` verification! Adding native `mmq_few` decoders + retuning `min_ncols` from RTX 5090 (170 SMs) to RTX 5070 Ti (70 SMs) cut `N=8` kernel latency by **47–69%** (`568/568 test-backend-ops PASS`), lifting decode from `100.3 → 121.6 tok/s` (+21%).
2. **`7c3f449` — Half-LUT `LDG.E.64` + Warp Shuffle (`mmq-few.cu`):**  
   Optimized `IQ2`/`IQ3_XXS` grid lookups to 64-bit coalesced loads and warp-level exchanges, reducing register pressure and improving throughput further (`124.0 tok/s`).
3. **`69b2660` — DFlash2 Unused Anchor-Row Elimination (`src/models/dflash2.cpp`):**  
   `graph_dflash2` computed the giant `5120 × 248,320` `lm_head` and `top_k(248320, 16)` across all 8 rows, then immediately discarded row 0. Slicing rows `1..7` before `build_logits` & `build_dflash2_selector` is 100% bit-exact lossless (verified 256/256 greedy tokens) and cuts 12.5% of draft head work.
4. **`e351b4f` — `GGML_CUDA_FA_VEC_QUANT_MAX_Q` Env Knob (`fattn.cu`):**  
   Enabled direct routing of quantized-KV FlashAttention queries without forcing F16 KV scratchpad dequantization, initially unlocking `144K–256K` inside `14.0 GiB` VRAM.
5. **`172def9` — `Q2_K` INT8 MMA Decoder + `L2::256B` Streaming `cp.async` Prefetch (`mmq-few.cu`):**  
   Completed the final 7.1% of `GSQ-RCO` weights (`Q2_K`), folding `q * sc` (`0..45`, positive signed `int8`, zero carry) and `min * 0x01010101` directly into `mma.sync.m16n8k32` (`45.83 TFLOPS`, `20.50 us` at `N=8`, ~4× faster than `MMVQ`, `56/56 MUL_MAT` + `11/11 MUL_MAT_ID PASS`, **0 register spills** via `cuobjdump`). Upgraded `cp_async_cg_16<0>` → `cp_async_cg_16<256>` (inspired by `squid5090`), gaining `-1.5% to -1.85%` on `IQ3_XXS`.
6. **`7157581` — Native In-Place `Q4_0` KV Tensor-Core `fattn-mma-f16` for `DKQ=256, DV=256` (`fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, `fattn-mma-f16-instance-q4_0-q4_0-256.cu`):**  
   Implemented direct in-register `block_q4_0 → half2` dequantization inside `fattn-mma-f16` with `nstages = 0` and `need_f16_K/V = false`, verified **`4,532 / 4,532` `test-backend-ops -o FLASH_ATTN_EXT` PASS**. Completely eliminates the `400–1,024 MiB` F16 KV scratchpad allocation while running full Tensor-Core MMA on quantized `Q4_0` KV — lifting `pp512 @ 32K` by **`3.53×`**, `pp8 @ 32K` DFlash2 verify by **`+61.8%`**, 93K ingestion by **`4.08×`**, 154K ingestion by **`4.18×`**, and 216K ingestion by **`5.18×`**!
7. **`cf83ac0` — 1-Bit Full-Vocab (`248,320`) Blackwell INT8 Tensor Core Draft Head Proxy (`head-proxy.cu`, `llama-model.cpp`, `dflash.cpp`, `dflash2.cpp`, `qwen35.cpp`):**  
   Inspired by [`jesdga95/basalt`](https://github.com/jesdga95/basalt)'s `head_proxy.cuh` (`341 MiB` 2-bit screener), shrunk **2.2×** to **`152.5 MiB`** for 16 GB GPUs using a 1-bit `sign(W)` + per-row scale proxy built automatically from `output.weight` at load time (`0` external files, `0%` vocab truncation across all languages/domains). Uses the algebraic identity $\sum (2b_k - 1) x_k = 2\sum b_k x_k - \sum x_k$ with 2-instruction 4-bit→INT8 unpacking into Blackwell `mma.sync.aligned.m16n8k32` + PDL (`REG:40, SMEM:0, SPILL:0`, **`255.3 us` @ `626.4 GB/s`** for all `248,320 × 5,120 × 7`), followed by exact `output.weight` reranking on top-`K` (`98.6%–100%` exact top-1 recall, `100.0%` identical draft acceptance & bit-exact greedy SHA-256). Unlocks `--spec-draft-n-max 5` on MTP, lifting **`max-iq` `+18.1%`** (`94.0 → 111.0 tok/s` OFF, `+11.0%` ON, TTFT `-30%`), **`llama-long` `+12.1%`** (`102.3 → 114.6 tok/s`, 6/6 prompts), and cutting `fast` (`DFlash2`) draft latency **`-21.8%`** (`2.80 → 2.19 ms/round`)!

### Track A — `ExLlamaV3` (`branch: custom-rtx5070ti @ 13dad37`, 6 commits, `+82 / -22` lines across 9 files)

1. **`8e22a1a` & `7cc1d44` — Native Text-Only `Qwen3_5MTPModel` & `model.*` Auto-Prefix (`qwen3_5.py`):**  
   Enabled native `MTP` loading on text-only `Qwen3_5ForCausalLM` checkpoints (`0bserverx` RVN) by auto-detecting `model.*` vs multimodal `model.language_model.*` weight prefixes.
2. **`c08d7a6` — GDN `float32 → bfloat16` Weight Normalization (`gated_delta_net.py`):**  
   Normalized FP32 `dt_bias` and `conv1d.weight` tensors to BF16 during load so Colab-quantized RVN checkpoints execute the fast fused GDN CUDA path.
3. **`1620876` — Fix Genuine Upstream `384 MiB` GDN `qkvz_carrier` Leak + Per-`R<=2` INT8 GEMV Bypass (`gated_delta_net.cpp`, `attention.cpp`, `mlp.cpp`, `exl3_gemv_int8.cu/.cuh`):**  
   - Found and fixed a real upstream bug in `gated_delta_net.cpp:209`: `qkvz_carrier` allocated `8.00 MiB × 48 GDN layers = 384.0 MiB` of unread dead VRAM (`at::empty({slices, MAX_BSZ*MAX_QLEN, width})`). Replacing it with a zero-stride `at::empty({1, 1, 1}).expand(...)` (matching `attention.cpp`) immediately reclaimed **`384.0 MiB` VRAM** across every Qwen3.5/3.8 EXL3 mode!
   - Added `exl3_mgemm_int8_bypass(R, K, mul1, device)` (`EXL3_MGEMM_INT8_BYPASS`, default ON): routes `R <= 2` projections (`N=1` decode & MTP drafting) to the faster `exl3_gemv_int8_sq` kernel while keeping fused `exl3_mgemm` for `R >= 3` (`DFlash2` `R=8` verify), lifting **`256k` decode `+19.5%`** (`47.1 → 56.3 tok/s`, 99% of bandwidth ceiling!) and **`long` MTP `+13.8%`** (`83.1 → 94.6 tok/s`)!
4. **`a1b04b6` & `13dad37` — Eliminate `320 + 150 MiB` `SparseHead` Startup OOM Spikes (`exl3.py`, `sparse_head.py`):**  
   Reduced `reconstruct_columns` `max_blocks` from `64 → 8` (`320 → 40 MiB` peak) and chunked `SparseHead._install` staging buffers to `1,024` columns (`160 → 10 MiB` peak), letting pre-seeded `sdh=16384` load cleanly in `4.1s` even on a busy 16 GB desktop GPU.
5. **Corpus-Frequency-Seeded `SparseHead` Shortlist ([`scripts/seed_sparse_head.py`](scripts/seed_sparse_head.py), inspired by `squid5090` Lever 19):**  
   Pre-populates `~/.cache/exllamav3/token_stats/e431518ee9ad94cd.pt` (`971 KiB`) using multi-domain calibration corpora (1.38M tokens: code, technical, wiki, C4, multilingual) + Qwen3.8 BPE merge-rank Zipf prior + 33 pinned control/reasoning/tool tokens (`evidence=32768.0`, `91.88%` held-out hit rate at 24K, `0.0%` live miss rate). Flipped `sparse_draft_head: 16384` from a `-39.5%` cold-start regression into **`+6.7%` (`exl3-fast`: `108.2 → 115.5 tok/s`)** and **`+21.6%` (`exl3-maxiq`: `98.1 → 119.2 tok/s`)** — 100% lossless because verification always scores the full 248,320 `lm_head`.

---

## 6. Key Lessons, NVFP4 / Basalt 16 GB Analysis & Rejected Levers

### Why Not Full-Model `NVFP4` / `jesdga95/basalt` on a 16 GB RTX 5070 Ti? (Measured)

Measured cleanly on this exact RTX 5070 Ti (`sm_120a`, `test-backend-ops`, `m=4096, k=14336`, see [`_shared/hardware-ceilings.md`](_shared/hardware-ceilings.md)):

| Quant | Bits/wt | 27B Weights (no embd) | `n=1` | `n=8` (DFlash2 verify) | `n=512` (Prefill) | 16 GB Desktop Viability |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`nvfp4`** (Blackwell W4A4) | `4.50` | `13.42 GiB` (`16.0 GiB` w/ DFlash2) | `19.63 us` | `54.84 us` *(no `mmq-few`)* | **`253.3 us` (`237.4 TFLOPS`)** | **OOM on 16 GB** (targets 24–32 GB 5090 / Pro 6000) |
| **`mxfp4`** (Blackwell W4A4) | `4.25` | `12.68 GiB` (`13.8 GiB` w/ DFlash2) | `27.56 us` | `62.96 us` *(no `mmq-few`)* | **`305.1 us` (`197.1 TFLOPS`)** | **OOM w/ KV + slower decode** |
| **`q4_K`** (`mmq-few` INT8) | `4.50` | — *(used by DFlash2 & `lm_head`)* | `19.37 us` | **`18.63 us` (`2.94×` faster!)** | `511.3 us` (`117.6 TFLOPS`) | Optimal for `DFlash2-Q4_K_M` |
| **`iq3_xxs`** (`mmq-few` INT8) | `3.06` | **`9.03 GiB`** (`10.09 GiB` w/ DFlash2) | `25.84 us` | `35.96 us` | `560.6 us` (`107.3 TFLOPS`) | **Fits 96K–160K + `125 tok/s`** |

1. **Blackwell FP4 Tensor Cores only accelerate compute-bound prefill (`237.4 TFLOPS` at `n=512`), NOT single-user decode:** Even Basalt explicitly documents that *"Decode never uses [W4A4]"* — single-user decode is GDDR7 memory-bandwidth bound (`754.7 GB/s`), where `4.50 bpw` `NVFP4` physically caps plain decode at `~52 tok/s` (`~82–110 tok/s` with DFlash2), slower than our `3.06 bpw IQ3_XXS + DFlash2` (`125 tok/s`) and `3.45 bpw EXL3` (`119 tok/s`).
2. **Hard 16 GB VRAM wall:** Basalt's QUASAR NVFP4 pack takes `14.0 GiB` without a drafter and `16.0 GiB` with DFlash2 *before* KV cache (our 16 GB card has `12.6–14.2 GiB` desktop-free).
3. **What *did* transfer from Basalt & Blackwell to 16 GB:** (a) **Blackwell PDL** (`GGML_CUDA_PDL=1`, already active in our `llama.cpp` build: measured `+2.9%` to `+8.2%`), and (b) our **1-bit full-vocab Blackwell INT8 MMA Head Proxy (`cf83ac0`, `152.5 MiB`)**, which delivers Basalt's `head_proxy` win at **2.2× lower VRAM** (`+18.1%` on `max-iq`, `+12.1%` on `llama-long`, `-21.8%` draft ms on `fast`)!

### Other Rejected Levers

Every rejected experiment is logged in [`_shared/rejected-levers.md`](_shared/rejected-levers.md), [`stages/03_benchmark/output/experiment-log.md`](stages/03_benchmark/output/experiment-log.md), and [`ledger.jsonl`](ledger.jsonl):

- **`nvcc 13.2.78` on `sm_120a`:** Miscompiles `IQ1_S`/`IQ2_S`/`IQ3_S` `MUL_MAT` (`ERR > 0.43`). Always compile `llama.cpp` with CUDA `13.0` inside `qwen38-engine`.
- **Cold (unseeded) `SparseHead` (`022/022c/022d`):** Starting at `evidence=0` caused `-39.5%` decode loss on diverse prompts. Pre-seeding with `seed_sparse_head.py` completely solved it.
- **`hybrid_draft_tokens: 16` (`squid5090` Lever 13, `037d`):** Slightly regressed decode (`107.67 → 107.28 tok/s`) and dropped 4K prefill `-12.3%` at `temp=0.6`, confirming prompt-lookup drafting hurts stochastic `T > 0` generation.
- **`-ub 512` at 262,144 context (`035`):** Allocates a `256 MiB` attention mask buffer at 256K; `-ub 256` / `-ub 128` (`035b`) keeps 100% Tensor-Core `Q4_0` MMA while staying comfortably inside 16 GB VRAM.
- **`EXL3_INT8_GEMV=0`:** Regressed RTX 5070 Ti `3.00 bpw` decode by `-18%`. Keep `EXL3_INT8_GEMV=2` + our `EXL3_MGEMM_INT8_BYPASS=1`.
- **Stretch Contexts (`029d` 128K `3.00+DFlash2`, `038b` 48K `3.45+DFlash2`, `039d` 160K `MTP+sdh=16k`, `032b` 256K `MTP`):** Exceed 16 GB desktop VRAM (on MTP, `SparseHead` mirrors both `lm_head` and `embed_tokens` = `+320 MiB`).
- **Why Custom CUDA Kernels > Rewriting Python in Rust/C++:** On `ExLlamaV3 + TabbyAPI`, ~95%+ of wall time is already inside C++/CUDA (`exllamav3_ext` + PyTorch). Writing new Blackwell `sm_120` CUDA kernels (`fattn-mma-f16` `Q4_0`, `mmq-few` INT8 MMA, `exl3_gemv_int8_sq` bypass) yielded `+14% to +518%` gains, whereas porting TabbyAPI's HTTP/Python wrapper to Rust would gain <2%.

---

## 7. ICM Workspace Layout & Maintenance

This repository follows the **ICM (Interpretable Context Methodology)** **Pipeline + System Map** layout so any person or AI agent can navigate tasks, state, and change-impact in ≤2 hops (<8k tokens): start at [`AGENTS.md`](AGENTS.md) (`GEMINI.md` / `CLAUDE.md` point there).

```text
/home/para/llm-engine/
├── AGENTS.md                # L0 catalog (<60 lines): identity + task router
├── GEMINI.md / CLAUDE.md    # One-line agent entry pointers to AGENTS.md
├── CONTEXT.md               # L1 pipeline overview & factory/product map
├── README.md                # Human/GitHub project guide
├── _shared/                 # Factory (stable rules): hardware-ceilings, constraints, rejected-levers
├── _templates/              # Blank starters (stage, object/process cards, bench JSON, Tabby YAML)
├── _tools/                  # ICM verifiers: links.py, index.py, viz.py
├── stages/                  # 5-stage gated pipeline (each: CONTEXT.md + output/ + check.md)
│   ├── 01_environment/      # Frozen CUDA 13.0 Distrobox + roof-line baselines
│   ├── 02_weights-and-patches/ # Quants, 13 sm_120 patches, SparseHead, kernel tests
│   ├── 03_benchmark/        # Controlled 6-rep A/B runs -> output/experiment-log.md
│   ├── 04_quality-gate/     # 6/6 quality + 50%/100% needles -> output/gate-summary.md
│   └── 05_serve-and-publish/# Promote champions + live warmup + GitHub privacy audit
├── map/                     # System Map: live/leftover/ghost nouns, verbs & change-impact
│   ├── AGENTS.md            # Map catalog + naming collisions (fast vs exl3-fast, etc.)
│   ├── objects/{runtime,engines,configs}/  # Verified object cards + generated _index.md
│   ├── processes/           # Verified verb cards + generated _index.md
│   └── effects/CONTEXT.md   # Change-impact index (internal + external consumers)
├── _archive/                # Superseded Wave 3–6 scripts, legacy PLAN.md & raw logs
├── best-config.json         # Machine-readable Phase 5 champion metrics across all 8 modes
├── ledger.jsonl             # Raw 6-rep benchmark telemetry for every run
├── bin/                     # Unified launchers: qwen-serve, qwen-stop (symlinked in ~/.local/bin)
├── container/               # Frozen Ubuntu 24.04 + CUDA 13.0.2 Containerfile & setup_box.sh
├── colab/                   # Resumable Colab EXL3 3.00/3.45 bpw quantizer + MTP grafter
├── configs/                 # Benchmark specs & active Track A TabbyAPI YAMLs (037–040)
├── patches/                 # Exported git format-patch series for all 14 custom commits:
│   ├── llama.cpp/           #   0001–0007 on ggml-org/llama.cpp @ a07831a (`git am`)
│   ├── exllamav3/           #   0001–0006 on turboderp-org/exllamav3 @ 8c593e4 (`git am`)
│   └── tabbyAPI/            #   0001 root `/` -> `/ui/` redirect on d5ed1fe (`git am`)
├── scripts/                 # 12 live operational scripts (launch, stop, probe, gate, seed, build)
├── logs/                    # Verified 6/6 gate JSON records (`gate_*.json`; runtime logs gitignored)
└── [gitignored runtime]     # engines/, models/ (NOCOW), box-home/ (Distrobox home + venv)
```

### Common Maintenance Commands

```bash
# Validate every ICM link, @-pointer, and contract Input path
python3 -I _tools/links.py

# Regenerate System Map _index.md files after editing map cards
python3 -I _tools/index.py map/objects/runtime map/objects/engines map/objects/configs map/processes

# Re-seed ExLlamaV3 SparseHead token frequency cache
distrobox enter qwen38-engine -- /home/para/llm-engine/box-home/venv/bin/python /home/para/llm-engine/scripts/seed_sparse_head.py

# Rebuild llama.cpp after editing kernels (inside frozen CUDA 13.0 container)
distrobox enter qwen38-engine -- cmake --build /home/para/llm-engine/engines/llama.cpp/build -j16

# Rebuild ExLlamaV3 C++/CUDA extension after editing kernels
distrobox enter qwen38-engine -- bash -c 'cd /home/para/llm-engine/engines/exllamav3 && CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.0 /home/para/llm-engine/box-home/venv/bin/pip install --no-build-isolation --no-deps -e .'

# Run full 6/6 quality + needle recall gate against live server on port 8000
python3 /home/para/llm-engine/scripts/quality_gate.py --base-url http://127.0.0.1:8000 --model Qwen3.8-27B-RVN-fast --needle-tokens 98304
```

---

## Contributors
- **[`para-a`](https://github.com/para-a)** — Hardware provisioning, direction, Colab quantization runs, testing & project ownership
- **Antigravity (Google DeepMind)** — AI Systems Engineering co-author (Blackwell `sm_120` CUDA kernels, `llama.cpp` & `ExLlamaV3` patches, benchmarking harness, containerization, launchers & documentation) — all done with **Gemini 4 Neon xhigh**

## Credits & References
- **Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)
- **Blackwell Inspiration:** [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) (corpus-frequency draft shortlist Lever 19, `L2::256B` streaming prefetch, stochastic prompt-lookup analysis)
- **Upstream Engines:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), [`theroyallab/tabbyAPI`](https://github.com/theroyallab/tabbyAPI)
- **Models:** [`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored`](https://huggingface.co/0bserverx), [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen) (native MTP head), [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai)
