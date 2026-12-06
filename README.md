# Qwen3.8-27B RTX 5070 Ti Engine (`sm_120`)

A self-contained, update-proof local inference stack for **`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` (RVN)** on an **RTX 5070 Ti (16 GB GDDR7)** + **Ryzen 7 9850X3D** (CachyOS Linux).

Combines custom-patched **`llama.cpp`** (7 Blackwell `sm_120` patches) and **`ExLlamaV3` / TabbyAPI** (7 patches) inside a frozen CUDA `13.0` Distrobox (`paru -Syu`-immune) — scaling from a `56.2 tok/s` baseline to **`125.4 tok/s` stock / `136.9 tok/s` OC** (`226 tok/s` Python), up to **262,144 native context**, strictly under `14.0 GiB` VRAM and `0` host swap.

---

## Quick Start

```bash
qwen-serve                    # Default `fast` mode (96K ctx, DFlash2 + 1-bit Proxy)
qwen-serve --mode max-iq      # Highest GGUF precision (IQ3_S + MTP-5, 64K)
qwen-serve --mode exl3-maxiq  # Highest EXL3 precision (3.45 bpw + DFlash2, 32K)
qwen-serve --mode llama-long  # 160K ctx (IQ3_XXS + MTP-5 + 1-bit Proxy)
qwen-serve --mode 256k        # Full native 262,144 ctx (EXL3 3.00 bpw, 3,2 KV)
qwen-serve --status           # Live health, temp, power & GPU VRAM
qwen-stop                     # Stop server & restore `balanced` host profile
```

* **Browser Chat UI:** `http://127.0.0.1:8000/` (works on all 8 modes)
* **OpenAI API:** `http://127.0.0.1:8000/v1` (pass `"chat_template_kwargs": {"enable_thinking": false|true}`)
* Automatically adapts context/micro-batch to live free desktop VRAM unless `--ctx N` is passed.

---

## Serving Modes & Benchmarks

6-prompt median decode (`temperature=0.6`, Thinking OFF & ON measured separately, all **6/6 quality + 50%/100% needle gates PASS**):

| Mode | Engine / Quant | Max Ctx | Stock OFF (Py) | `+3000 MHz` OC OFF (Py) | Thinking ON | Prefill 4K / 32K | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fast`** *(default)* | `llama.cpp` `IQ3_XXS` + `DFlash2` + 1bProxy | **96K** | **`125.4`** (`198`) | **`136.9`** (**`226`**) | `105–113` / **`114.6` OC** | `1,760` (`1,875` OC) / `1,658` | `13.18 GiB` |
| **`exl3-maxiq`** | `ExLlamaV3` `3.45 bpw` + `DFlash2` (`sdh=16k`) | **32K** | **`119.2`** (`195`) | — | — | `1,043 / 1,030`* | `13.73 GiB` |
| **`exl3-fast`** | `ExLlamaV3` `3.00 bpw` + `DFlash2` (`sdh=16k`) | **96K** | **`115.5`** (`183`) | — | `96.4` | `1,668 / 1,759` | `13.52 GiB` |
| **`llama-long`** | `llama.cpp` `IQ3_XXS-mtp5` + 1bProxy | **160K** | **`114.6`** (`151`) | **`115.3`** (**`178`**) | — | `1,602` (`1,746` OC) / `1,489` | `13.60 GiB` |
| **`max-iq`** | `llama.cpp` `IQ3_S-mtp5` + 1bProxy (`+0.95%` PPL) | **64K** | **`111.0`** (`154`) | **`111.8`** (**`173`**) | **`100.9`** | `1,750` (**`1,901` OC**) / **`1,745`** | `13.27 GiB` |
| **`long`** | `ExLlamaV3` `3.00 bpw` + native `MTP` | **160K** | **`94.6`** (`118`) | — | — | `1,298 / 1,441` | `13.38 GiB` |
| **`llama-256k`** | `llama.cpp` `IQ2_S` non-spec (`Q4_0` KV MMA) | **262K** | **`63.3`** | **`66.2`** (`67.4`) | — | `1,742` (`1,827` OC) / `1,618` | `13.58 GiB` |
| **`256k`** | `ExLlamaV3` `3.00 bpw` non-spec (`3,2` KV) | **262K** | **`56.3`** | — | — | `1,070 / 995` | `13.42 GiB` |

*\*`exl3-maxiq` long prefill measured at 24K. OC runs measured with Discord actively using `~1.0–1.6 GiB` GPU memory (`gate_oc_fast.json`: 6/6 PASS, `1,618 / 1,409 tok/s` needles).*

---

## Hardware & `+3000 MHz` GDDR7 Overclock

| Metric | Stock (`14,001 MHz`) | `+3000 MHz` Mem OC (`16,801 MHz` CUDA P1) |
| :--- | ---: | ---: |
| **GDDR7 512 MiB D2D Copy** | `754.7 GB/s` med (`765.1` peak) | **`915.2 GB/s`** med (`927.3` peak, `902.3` worst, **`+21.3%`**, `0` errors) |
| **BF16 GEMV Read (512 MiB)** | — | **`989.9 GB/s`** med (**`997.3 GB/s`** peak — ~1 TB/s!) |
| **Compute / Bus / Storage** | `97.4 TFLOPS` BF16 (`2,827 MHz`) | `3,007 MHz` SM (`43.6 °C`), PCIe5 `52.1/58.1 GB/s`, T705 NOCOW `7.31 GB/s` |

---

## What's Under the Hood

All 14 custom patches are exported via `git format-patch` under [`patches/`](patches/):

* **`llama.cpp` (`0001`–`0007` @ `cf83ac0`):**
  * Blackwell `mmq-few` INT8 Tensor-Core decoders for `IQ2_*`, `IQ3_XXS`, and `Q2_K` + `L2::256B` `cp.async` (`+21%` decode).
  * Native in-place `Q4_0` KV Tensor-Core `fattn-mma-f16` (`DKQ=256`, `4,532/4,532` PASS) — eliminates F16 KV scratchpads (`-430 to -1,024 MiB` VRAM) and speeds long-context ingestion **`3.5×–5.2×`**.
  * **1-bit full-vocab (`248,320`) Blackwell INT8 Tensor-Core draft head proxy** (`152.5 MiB`, `626.4 GB/s`, `0` spills, `0%` vocab truncation) inspired by [`jesdga95/basalt`](https://github.com/jesdga95/basalt) — **`+18.1%` on `max-iq`**, **`+12.1%` on `llama-long`**, `-21.8%` draft ms on `fast`.
  * DFlash2 anchor-row pruning + automatic Walsh-Hadamard KV rotation (`attn_rot`) + CUDA `13.0.2` pin (avoids confirmed `nvcc 13.2.78` `sm_120a` miscompilation).
* **`ExLlamaV3` (`0001`–`0006` @ `13dad37`) & `TabbyAPI` (`0001`):**
  * Fixed upstream **`384 MiB`** GDN `qkvz_carrier` VRAM leak + per-`R<=2` INT8 GEMV bypass (`+19.5%` on `256k`, `+13.8%` on `long`).
  * Native text-only `Qwen3_5MTP` + Colab EXL3 `3.00`/`3.45 bpw` pipeline ([`colab/quantize_exl3.py`](colab/quantize_exl3.py)) + corpus-seeded `SparseHead` (`+21.6%` on `exl3-maxiq`, [`scripts/seed_sparse_head.py`](scripts/seed_sparse_head.py)).
* **Why not full `NVFP4` / Basalt on 16 GB?** Measured `237.4 TFLOPS` at `n=512` prefill, but `13.4–16.0 GiB` weights before KV OOM on 16 GB and single-user decode is bandwidth-bound (`~52 tok/s` plain; `nvfp4` is `2.94×` slower than `q4_K` at `n=8`). See [`_shared/hardware-ceilings.md`](_shared/hardware-ceilings.md) and [`_shared/rejected-levers.md`](_shared/rejected-levers.md).

---

## Documentation & Workspace Map (ICM)

This repo uses the **ICM (Interpretable Context Methodology)** layout for fast human & agent navigation:

* **Start / Router:** [`AGENTS.md`](AGENTS.md) · [`CONTEXT.md`](CONTEXT.md) · [`map/AGENTS.md`](map/AGENTS.md)
* **Hardware, Constraints & Dead Ends:** [`_shared/hardware-ceilings.md`](_shared/hardware-ceilings.md) · [`_shared/rejected-levers.md`](_shared/rejected-levers.md)
* **Full Patch Manifest, Benchmarks & Gates:** [`patch-manifest.md`](stages/02_weights-and-patches/output/patch-manifest.md) · [`experiment-log.md`](stages/03_benchmark/output/experiment-log.md) · [`gate-summary.md`](stages/04_quality-gate/output/gate-summary.md) · [`best-config.json`](best-config.json) · [`ledger.jsonl`](ledger.jsonl)

---

## Contributors & Credits
- **[`para-a`](https://github.com/para-a)** — Hardware provisioning, OC tuning, direction, Colab runs & project ownership
- **Antigravity (Google DeepMind)** — AI Systems Engineering co-author (Blackwell `sm_120` kernels, patches, benchmarks & docs) — all done with **Gemini 4 Neon xhigh**
- **Built on / Inspired by:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) · [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) · [`theroyallab/tabbyAPI`](https://github.com/theroyallab/tabbyAPI) · [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) · [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`0bserverx/Qwen3.8-27B`](https://huggingface.co/0bserverx) · [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai)
