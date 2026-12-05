#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start
trap '"$ROOT/scripts/stop_server.sh" || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

# Wave 5A: Interleaved ctl/cand/ctl for sparse_draft_head on 3.00bpw+DFlash2 @ 96K,
# plus Thinking ON, plus 3.45bpw+MTP @ 64K, 3.00bpw+MTP @ 160K, 3.00bpw non-spec @ 256K!
BENCH_FLAGS="--skip-cN --reps 6" bash "$ROOT/skill/skills/inference-optimisation/scripts/queue.sh" \
  021-exl3-300-dflash2-96k \
  022-exl3-300-dflash2-96k-sdh \
  021-exl3-300-dflash2-96k \
  022b-exl3-300-dflash2-96k-sdh-think \
  023-exl3-345-mtp-64k \
  028-exl3-300-mtp-160k \
  027-exl3-300-nonspec-256k

"$ROOT/scripts/stop_server.sh"
powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT

echo "=== WAVE 5 TRACK A LEDGER ==="
python3 "$ROOT/skill/skills/inference-optimisation/scripts/bench.py" show "$ROOT/ledger.jsonl" | tail -n 16
