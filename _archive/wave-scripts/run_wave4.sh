#!/usr/bin/env bash
# Track B Wave 4: DFlash2 probabilistic / no-mmap / 128K + 64K Max-IQ IQ3_S-mtp (n-max 3 vs 4)
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; "$ROOT/scripts/power_guard.sh" restore || true' EXIT

# Lever 1: DFlash2 probabilistic rejection sampling vs greedy (ctl cand ctl)
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  005-llama-iq3xxs-dflash2-96k \
  009-llama-iq3xxs-dflash2-96k-prob \
  005-llama-iq3xxs-dflash2-96k

# Lever 2: --no-mmap vs mmap with CPU token_embd override + 128K DFlash2 check
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  005-llama-iq3xxs-dflash2-96k \
  010-llama-iq3xxs-dflash2-96k-nommap \
  005-llama-iq3xxs-dflash2-96k \
  011-llama-iq3xxs-dflash2-128k

# Lever 3: 64K Max-IQ IQ3_S-mtp (+0.95% PPL) n-max 3 vs 4 (ctl cand ctl)
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  012-llama-iq3s-mtp3-64k \
  013-llama-iq3s-mtp4-64k \
  012-llama-iq3s-mtp3-64k

"$ROOT/scripts/stop_server.sh"
"$ROOT/scripts/power_guard.sh" restore
trap - EXIT

echo "=== WAVE 4 LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl"
