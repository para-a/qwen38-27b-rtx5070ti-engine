#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

for cfg in \
  033a-llama-iq3xxs-dflash2-96k-p5 \
  033b-llama-iq3xxs-dflash2-96k-p5-think \
  033c-llama-iq3xxs-dflash2-96k-p5-favec8 \
  034-llama-iq3xxs-mtp4-160k-p5 \
  035-llama-iq2s-256k-p5 \
  036-llama-iq3s-mtp4-64k-p5
do
  echo ">>> WAVE 6B (Track B Phase 5): $cfg"
  "$ROOT/scripts/stop_server.sh"
  sleep 2
  python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" run "$ROOT/configs/${cfg}.json" --skip-cN --reps 6 || true
  "$ROOT/scripts/stop_server.sh"
  sleep 2
done

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== WAVE 6B TRACK B LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 12
