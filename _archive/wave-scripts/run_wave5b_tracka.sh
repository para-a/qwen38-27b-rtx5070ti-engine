#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"
chmod +x "$ROOT/scripts/stop_server.sh"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

for cfg in \
  022c-exl3-300-dflash2-96k-43-sdh \
  022d-exl3-300-dflash2-96k-43-sdh-think \
  023-exl3-345-mtp-64k \
  025c-exl3-345-dflash2-32k \
  028-exl3-300-mtp-160k \
  027-exl3-300-nonspec-256k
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

echo "=== CLEAN WAVE 5B TRACK A LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 14
