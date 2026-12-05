# Rejected Levers - verified dead ends never to rerun blindly

Do not re-test any entry below unless an underlying kernel, compiler, or hardware constraint actually changes.

| Lever / Run ID | Track | Measured Outcome | Root Cause & Replacement |
| :--- | :--- | :--- | :--- |
| `nvcc 13.2.78` on `sm_120a` (`voided-cuda132`) | Track B | `MUL_MAT` `ERR = 0.43–1.07` on `IQ1_S`/`IQ2_S`/`IQ3_S` | Confirmed compiler miscompilation. Pinned CUDA `13.0.2` in `qwen38-engine` (`2,791/2,791` PASS). |
| `003` FP16 32K KV (`IQ3_XXS + DFlash2`) | Track B | `13.80 GiB` — OOM under `1.87 GiB` desktop load | FP16 KV costs `65.5 KB/tok`. Replaced by native in-place `q4_0` KV Tensor-Core MMA (`16.4 KB/tok`). |
| `004` / `006` `IQ3_S-mtp` @ `96K`–`128K` | Track B | OOM (missed by `82 MiB` at `96K`) | `12.25 GB` weights + KV + MTP exceeds `14.2 GiB` free. Cap `max-iq` at `64K`; use `IQ3_XXS-mtp` or `EXL3 3.00` for `160K–256K`. |
| `008` `-ub 512` (pre-Phase 5) | Track B | `98.78` vs `101.19` ctl, `-9%` 4K prefill, `+220 MiB` VRAM | Pre-`7157581` F16 KV scratchpad overhead. Re-enabled safely only after native `Q4_0` MMA (`7157581`) on `<= 96K` with `>= 14 GiB` free. |
| `009` `--spec-draft-sampling probabilistic` | Track B | `103.44 < 107.62` ctl-a (within noise) | Greedy DFlash2 selector wins cleanly. |
| `010` `--no-mmap` | Track B | CLI flag removed | Replaced by `--load-mode none` in modern `llama.cpp`. |
| `011` `IQ3_XXS + DFlash2` @ `128K` | Track B | Tripped `14.0 GiB` `MEM_CAP` during prefill | `96K` is the clean ceiling for `IQ3_XXS + DFlash2`. |
| `035` `llama-256k` with `-ub 512` @ `262,144` | Track B | OOM during prefill | `512 × 262,144 × 2 B = 256 MiB` attention mask. Use `-ub 256` (`035b`) or `-ub 128` under heavier desktop load. |
| `022 / 022c / 022d` cold/unseeded `sparse_draft_head=16384` | Track A | `-39.5%` decode (`107.2 → 64.8 tok/s` OFF) | Cold `evidence=0` shortlist misses 248K vocab. **Solved** in Phase 5 via `scripts/seed_sparse_head.py` (`+6.7%` to `+21.6%`!). |
| `037d` `hybrid_draft_tokens: 16` (`squid5090` Lever 13) | Track A | `107.28 < 107.67` decode, `-12.3%` 4K prefill (`1,464 → 1,284`) | Prompt-lookup hurts stochastic `temperature = 0.6` drafting. |
| `EXL3_INT8_GEMV=0` | Track A | `-18%` non-spec decode (`47.07 → 38.60 tok/s`) | Keep default `EXL3_INT8_GEMV=2` + Phase 5 `EXL3_MGEMM_INT8_BYPASS=1`. |
| `024 / 032b` (`3.00+MTP @ 256K`), `025 / 038b` (`3.45+DFlash2 @ 48K`), `026 / 029d` (`3.00+DFlash2 @ 128K`), `039d` (`3.00+MTP @ 160K + sdh=16k`) | Track A | Failed ExLlamaV3 `_load_autosplit` (`>14.0 GiB`) | Exceed 16 GB desktop headroom (on MTP, `SparseHead` mirrors both `lm_head` and `embed_tokens` = `+320 MiB`). Keep `sdh=0` on `long` (`160K`) and `256k` non-spec (`040`). |
| Active DDR5 layer / drafter offload for dense 27B | Both | `< 52 tok/s` ceiling (`52.1 GB/s` PCIe5 vs `754.7 GB/s` GDDR7) | Dense 27B decode is bandwidth-bound; use DDR5 only for `token_embd.weight=CPU` and lazy `--cache-ram 12288` / `sysmem_kv_cache` prompt caching. |
