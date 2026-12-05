#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

for cfg in \
  037a-exl3-300-dflash2-96k-p5-nosdh \
  037b-exl3-300-dflash2-96k-p5-sdh16k \
  037d-exl3-300-dflash2-96k-p5-hybrid16 \
  037c-exl3-300-dflash2-96k-p5-sdh16k-think \
  038a-exl3-345-dflash2-32k-p5-sdh16k \
  038b-exl3-345-dflash2-48k-p5 \
  039a-exl3-300-mtp-160k-p5-nosdh \
  039b-exl3-300-mtp-160k-p5-sdh16k \
  040-exl3-300-nonspec-256k-p5 \
  033d-llama-iq3xxs-dflash2-96k-p5-favec2 \
  035b-llama-iq2s-256k-p5-ub256
do
  echo ">>> WAVE 6C (Track A Phase 5): $cfg"
  "$ROOT/scripts/stop_server.sh"
  sleep 2
  python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" run "$ROOT/configs/${cfg}.json" --skip-cN --reps 6 || true
  "$ROOT/scripts/stop_server.sh"
  sleep 2
done

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== WAVE 6C TRACK A LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 14
