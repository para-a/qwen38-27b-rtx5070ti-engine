#!/usr/bin/env bash
set -u
ROOT="/home/para/llm-engine"
trap 'bash "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true' EXIT

for pair in \
  "025-exl3-345-dflash2-48k.yml|0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.45bpw" \
  "026-exl3-300-dflash2-128k.yml|0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" \
  "028-exl3-300-mtp-160k.yml|0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" \
  "027-exl3-300-nonspec-256k.yml|0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw"
do
  cfg="${pair%%|*}"
  mod="${pair##*|}"
  echo "================================================================"
  echo "TESTING: $cfg ($mod)"
  echo "================================================================"
  if bash "$ROOT/scripts/smoke_tabby.sh" "$ROOT/configs/tabby/$cfg" "$mod" | grep -E "HEALTHY|exited early|MiB|\[think=|tokens generated|RuntimeError|Insufficient"; then
    echo "RESULT: $cfg -> DONE"
  else
    echo "RESULT: $cfg -> FAILED"
  fi
  bash "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
done
