#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

for cfg in \
  021b-exl3-300-dflash2-96k-think \
  023b-exl3-345-mtp-64k-nosdh \
  021c-exl3-300-dflash2-96k-43-cs1024
do
  echo ">>> STARTING CLEAN RUN: $cfg"
  "$ROOT/scripts/stop_server.sh"
  sleep 2
  python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" run "$ROOT/configs/${cfg}.json" --skip-cN --reps 6 || true
  "$ROOT/scripts/stop_server.sh"
  sleep 2
done

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== WAVE 5C LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 12
