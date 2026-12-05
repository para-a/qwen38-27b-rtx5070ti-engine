#!/usr/bin/env bash
set -u
ROOT="/home/para/llm-engine"
cd "$ROOT"

"$ROOT/scripts/power_guard.sh" start >/dev/null
trap '"$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true; powerprofilesctl set balanced 2>/dev/null || true; rm -f "$ROOT/logs/.saved_power_profile"' EXIT

wait_healthy() {
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/v1/models | grep -q '"id"'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

summarize_gate() {
  local out="$1"
  python3 - "$out" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"  PARSE_ERR: {e}")
    sys.exit(0)
for k, v in d["gates"].items():
    if k == "needles":
        for nk, nv in v.items():
            tps = round(nv["prompt_tokens"] / nv["wall_s"], 1) if nv.get("wall_s") else 0
            print(f"  needle[{nk}]: ok={nv['ok']} found={nv['found']} tokens={nv['prompt_tokens']} wall={nv['wall_s']}s (~{tps} tok/s)")
    else:
        print(f"  {k}: ok={v.get('ok')}")
PY
}

run_tabby_gate() {
  local tag="$1" base_yml="$2" ctx="$3" model="$4"
  local run_yml="$ROOT/logs/gate_cfg_${tag}.yml"
  local out="$ROOT/logs/gate_${tag}.json"
  cp "$base_yml" "$run_yml"
  sed -i -E "s/^  max_seq_len:.*/  max_seq_len: ${ctx}/" "$run_yml"
  sed -i -E "s/^  cache_size:.*/  cache_size: ${ctx}/" "$run_yml"
  echo "================================================================"
  echo "GATE: $tag | ctx=$ctx | free_vram=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1) MiB"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
  EXL3_AUTOSPLIT_MARGIN_MB=96 bash "$ROOT/scripts/launch_tabby.sh" "$run_yml"
  if wait_healthy; then
    python3 "$ROOT/scripts/quality_gate.py" --base-url http://127.0.0.1:8000 --model "$model" --needle-tokens "$ctx" > "$out"
    local rc=$?
    echo "EXIT=$rc | saved -> $out"
    summarize_gate "$out"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    rm -f "$run_yml"
    return $rc
  else
    echo "FAIL: $tag did not become healthy!"
    tail -n 15 "$ROOT/logs/tabby-server.log"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    rm -f "$run_yml"
    return 1
  fi
}

# 1. Verify Phase 5 ExLlamaV3 DFlash2 + pre-seeded SparseHead (sdh=16384) + a1b04b6 + 1620876 (64K desktop-safe)
run_tabby_gate "037_exl3_dflash2_sdh16k_64k_p5" \
  "$ROOT/configs/tabby/037b-exl3-300-dflash2-96k-p5-sdh16k.yml" \
  65536 "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw"

# 2. Verify Phase 5 ExLlamaV3 MTP + per-R<=2 INT8 GEMV bypass + 384 MiB qkvz_carrier fix (96K desktop-safe)
run_tabby_gate "039c_exl3_mtp_96k_p5" \
  "$ROOT/configs/tabby/039a-exl3-300-mtp-160k-p5-nosdh.yml" \
  98304 "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw"

# 3. Verify Phase 5 ExLlamaV3 non-spec (R=1 INT8 GEMV bypass + 384 MiB qkvz_carrier fix, 128K "3,2" KV desktop-safe)
run_tabby_gate "040_exl3_nonspec_128k_p5" \
  "$ROOT/configs/tabby/040-exl3-300-nonspec-256k-p5.yml" \
  131072 "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw"

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT
echo "=== TRACK A PHASE 5 QUALIFICATION GATES COMPLETE ==="
