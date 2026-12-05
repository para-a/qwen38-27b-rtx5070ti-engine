#!/usr/bin/env bash
# Quiet-machine final Phase 4 benchmark sweep across all 4 operating tiers:
#   - 018  (fast 96K, Thinking OFF, Phase 4 Levers 1+2+3) x2
#   - 018b (fast 96K, Thinking ON)
#   - 014  (long 160K, IQ3_XXS-mtp4)
#   - 015  (native 256K, IQ2_S-mtp4)
#   - 017  (max-iq 64K, IQ3_S-mtp4)
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  018-llama-iq3xxs-dflash2-96k-p4 \
  018-llama-iq3xxs-dflash2-96k-p4 \
  018b-llama-iq3xxs-dflash2-96k-p4-think \
  014-llama-iq3xxs-mtp4-160k \
  015-llama-iq2s-mtp4-256k \
  017-llama-iq3s-mtp4-64k-mmqfew

"$ROOT/scripts/stop_server.sh"
powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== FINAL BENCH LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl"
