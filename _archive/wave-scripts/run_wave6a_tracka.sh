#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

for cfg in \
  029h-exl3-300-dflash2-96k-p5-nosdh \
  029e-exl3-300-dflash2-96k-p5-sdh16k \
  029g-exl3-300-dflash2-96k-p5-hybrid16 \
  029f-exl3-300-dflash2-96k-p5-sdh16k-think \
  030c-exl3-345-dflash2-32k-p5-sdh16k \
  030a-exl3-345-dflash2-48k-p5 \
  031b-exl3-300-mtp-160k-p5-nosdh \
  031-exl3-300-mtp-160k-p5-sdh16k \
  032a-exl3-300-nonspec-256k-p5 \
  032b-exl3-300-mtp-256k-p5
do
  echo ">>> WAVE 6A (Track A Phase 5): $cfg"
  "$ROOT/scripts/stop_server.sh"
  sleep 2
  python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" run "$ROOT/configs/${cfg}.json" --skip-cN --reps 6 || true
  "$ROOT/scripts/stop_server.sh"
  sleep 2
done

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== WAVE 6A TRACK A LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 16
