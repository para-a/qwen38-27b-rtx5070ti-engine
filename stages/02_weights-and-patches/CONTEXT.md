# 02_weights-and-patches - prepare weights, patches, and tests

One job: acquire or quantize model weights, apply custom Blackwell `sm_120` engine patches, seed `SparseHead`, and pass kernel unit tests.

## Inputs
- Working (this run): `../01_environment/output/env-report.md`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../patches/llama.cpp/UPSTREAM_BASE.txt`
- Reference (every run): `../../patches/exllamav3/UPSTREAM_BASE.txt`
- Reference (every run): `../../patches/tabbyAPI/UPSTREAM_BASE.txt`
- Reference (every run): `../../colab/quantize_exl3.py`

Do NOT load: `configs/*.json`, `ledger.jsonl`, `logs/gate_*.json`, or `_archive/`.

## Process
1. Confirm `../01_environment/output/check.md` starts with `pass`; if not, stop.
2. Acquire GGUF twins (`bash scripts/download_mtp_longctx.sh`) and/or quantize EXL3 weights + graft native `mtp.*` via `colab/quantize_exl3.py` into Btrfs NOCOW `models/`.
3. Apply custom patches (`git am ../../patches/<engine>/*.patch`) onto upstream bases and build inside `qwen38-engine` using CUDA `13.0` (`bash scripts/build_engines.sh` / `bash scripts/rebuild_exl3_cuda130.sh`).
4. Pre-seed `SparseHead` multi-domain token stats: `distrobox enter qwen38-engine -- /home/para/llm-engine/box-home/venv/bin/python scripts/seed_sparse_head.py`.
5. Run kernel correctness tests (`test-backend-ops -o MUL_MAT`, `-o MUL_MAT_ID`, `-o FLASH_ATTN_EXT`, and greedy `temp=0` equivalence) and record commit SHAs + test counts in `output/patch-manifest.md`.

## Outputs
- `patch-manifest.md` -> `output/`
- `check.md` -> `output/`

## Check
All `test-backend-ops` suites pass with zero failures, `cuobjdump` confirms `0` register spills on custom `mmq-few` kernels, `git status` is clean across all 3 engine repos, and exported `patches/` match `HEAD`. Write `output/check.md` starting with `pass` or `fail: <why>`.
