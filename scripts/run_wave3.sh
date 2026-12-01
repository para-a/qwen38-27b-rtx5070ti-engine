#!/usr/bin/env bash
# Runs Track B Wave 3 (interleaved ctl-cand-ctl) with power guard & restores balanced profile cleanly.
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

echo "=== STEP 1: Rebuild ExLlamaV3 (CUDA 13.0) + quantize DFlash2 EXL3 4.0 bpw locally ==="
distrobox enter qwen38-engine -- bash "$ROOT/scripts/rebuild_exl3_cuda130.sh"

echo "=== STEP 2: Track B Wave 3 (ctl-cand-ctl) ==="
"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; "$ROOT/scripts/power_guard.sh" restore || true' EXIT

# Lever A: DFlash2 96K ubatch 256 -> 512 (ctl cand ctl)
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  005-llama-iq3xxs-dflash2-96k \
  008-llama-iq3xxs-dflash2-96k-ub512 \
  005-llama-iq3xxs-dflash2-96k

# Lever B: IQ3_S-mtp 96K draft-n-max 3 vs 4 (ctl cand ctl)
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  006-llama-iq3s-mtp3-96k \
  007-llama-iq3s-mtp4-96k \
  006-llama-iq3s-mtp3-96k

"$ROOT/scripts/stop_server.sh"
"$ROOT/scripts/power_guard.sh" restore
trap - EXIT

echo "=== FINAL LEDGER SUMMARY ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl"
