#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  018d-llama-iq3xxs-dflash2-96k-favec8 \
  019-llama-iq3xxs-mtp4-160k-favec \
  020-llama-iq2s-256k-favec

"$ROOT/scripts/stop_server.sh"
powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== CLEAN 256K + 160K + FAVEC8 LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 8
