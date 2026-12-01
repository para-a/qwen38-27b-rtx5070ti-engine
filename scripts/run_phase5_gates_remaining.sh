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
  local tag="$1" yml="$2" model="$3" needle_tok="$4" margin="${5:-96}"
  local out="$ROOT/logs/gate_${tag}.json"
  echo "================================================================"
  echo "GATE: $tag | needle_tokens=$needle_tok | margin=${margin}MB | free_vram=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1) MiB"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
  EXL3_AUTOSPLIT_MARGIN_MB="$margin" bash "$ROOT/scripts/launch_tabby.sh" "$yml"
  if wait_healthy; then
    python3 "$ROOT/scripts/quality_gate.py" --base-url http://127.0.0.1:8000 --model "$model" --needle-tokens "$needle_tok" > "$out"
    local rc=$?
    echo "EXIT=$rc | saved -> $out"
    summarize_gate "$out"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    return $rc
  else
    echo "FAIL: $tag did not become healthy!"
    tail -n 15 "$ROOT/logs/tabby-server.log"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    return 1
  fi
}

run_llama_gate() {
  local tag="$1" model="$2" needle_tok="$3"
  shift 3
  local out="$ROOT/logs/gate_${tag}.json"
  echo "================================================================"
  echo "GATE: $tag | needle_tokens=$needle_tok | free_vram=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1) MiB"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
  env GGML_CUDA_FA_VEC_QUANT_MAX_Q=2 bash "$ROOT/scripts/launch_llama.sh" "$@"
  if wait_healthy; then
    python3 "$ROOT/scripts/quality_gate.py" --base-url http://127.0.0.1:8000 --model "$model" --needle-tokens "$needle_tok" > "$out"
    local rc=$?
    echo "EXIT=$rc | saved -> $out"
    summarize_gate "$out"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    return $rc
  else
    echo "FAIL: $tag did not become healthy!"
    tail -n 15 "$ROOT/logs/llama-server.log"
    "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
    sleep 2
    return 1
  fi
}

# 1. Track B llama-256k (035b: IQ2_S, FA_VEC=2, try 262144 -ub 128, then -ub 64, then 229376 -ub 256)
if ! run_llama_gate "035b_llama_256k_p5" "RVN-GSQ-RCO-IQ2_S" 262144 \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" -a "RVN-GSQ-RCO-IQ2_S" \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 262144 -ub 128 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type none --reasoning-format deepseek; then
  echo ">>> Fallback 1: testing llama-256k full 262144 with -ub 64 (FA_VEC=2)"
  if ! run_llama_gate "035b_llama_256k_p5" "RVN-GSQ-RCO-IQ2_S" 262144 \
    -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" -a "RVN-GSQ-RCO-IQ2_S" \
    -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 262144 -ub 64 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
    --spec-type none --reasoning-format deepseek; then
    echo ">>> Fallback 2: testing llama-256k at Discord-safe 224K (-ub 256, FA_VEC=2)"
    run_llama_gate "035b_llama_224k_p5" "RVN-GSQ-RCO-IQ2_S" 229376 \
      -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" -a "RVN-GSQ-RCO-IQ2_S" \
      -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 229376 -ub 256 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
      --spec-type none --reasoning-format deepseek
  fi
fi

# 2. Track A exl3-fast (try 037e cs=1024 sdh=16k, fallback 037b cs=512 sdh=16k)
if ! run_tabby_gate "037e_exl3_fast_96k_p5" \
  "$ROOT/configs/tabby/037e-exl3-300-dflash2-96k-p5-cs1024-sdh16k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 98304 64; then
  echo ">>> Fallback: testing exl3-fast 037b (cs=512, sdh=16384)"
  run_tabby_gate "037b_exl3_fast_96k_p5" \
    "$ROOT/configs/tabby/037b-exl3-300-dflash2-96k-p5-sdh16k.yml" \
    "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 98304 48
fi

# 3. Track A exl3-maxiq (038a: 3.45 + DFlash2, 32K, sdh=16384)
run_tabby_gate "038a_exl3_maxiq_32k_p5" \
  "$ROOT/configs/tabby/038a-exl3-345-dflash2-32k-p5-sdh16k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.45bpw" 32768 32

# 4. Track A long (039c: 3.00 + MTP, 160K, sdh=0)
run_tabby_gate "039c_exl3_long_160k_p5" \
  "$ROOT/configs/tabby/039a-exl3-300-mtp-160k-p5-nosdh.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 163840 48

# 5. Track A 256k (040: 3.00 non-spec, 262,144)
run_tabby_gate "040_exl3_256k_p5" \
  "$ROOT/configs/tabby/040-exl3-300-nonspec-256k-p5.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 262144 48

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT
echo "=== REMAINING PHASE 5 QUALIFICATION GATES COMPLETE ==="
