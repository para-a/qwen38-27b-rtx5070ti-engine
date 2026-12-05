#!/usr/bin/env bash
# Quiet-machine benchmark of Phase 4 Lever 4 long-context breakthroughs:
#   - 019 (160K + MTP4, IQ3_XXS-mtp, FA_VEC=128)
#   - 020 (262,144 FULL NATIVE 256K, IQ2_S, FA_VEC=64)
#   - 018 (96K + DFlash2, clean 2nd 0-flag verification)
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

chmod +x "$ROOT/scripts/launch_llama.sh"
"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  019-llama-iq3xxs-mtp4-160k-favec \
  020-llama-iq2s-256k-favec \
  018-llama-iq3xxs-dflash2-96k-p4

"$ROOT/scripts/stop_server.sh"
powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== LONG-CTX + P4 LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 12
