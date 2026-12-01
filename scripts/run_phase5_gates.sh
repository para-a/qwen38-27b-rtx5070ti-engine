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
d = json.load(open(sys.argv[1]))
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
  local tag="$1" yml="$2" model="$3" needle_tok="$4"
  local out="$ROOT/logs/gate_${tag}.json"
  echo "================================================================"
  echo "GATE: $tag | needle_tokens=$needle_tok"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
  bash "$ROOT/scripts/launch_tabby.sh" "$yml"
  if wait_healthy; then
    python3 "$ROOT/scripts/quality_gate.py" --base-url http://127.0.0.1:8000 --model "$model" --needle-tokens "$needle_tok" > "$out"
    echo "EXIT=$? | saved -> $out"
    summarize_gate "$out"
  else
    echo "FAIL: $tag did not become healthy!"
    tail -n 20 "$ROOT/logs/tabby-server.log"
  fi
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
}

run_llama_gate() {
  local tag="$1" model="$2" needle_tok="$3"
  shift 3
  local out="$ROOT/logs/gate_${tag}.json"
  echo "================================================================"
  echo "GATE: $tag | needle_tokens=$needle_tok"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
  env GGML_CUDA_FA_VEC_QUANT_MAX_Q=2 bash "$ROOT/scripts/launch_llama.sh" "$@"
  if wait_healthy; then
    python3 "$ROOT/scripts/quality_gate.py" --base-url http://127.0.0.1:8000 --model "$model" --needle-tokens "$needle_tok" > "$out"
    echo "EXIT=$? | saved -> $out"
    summarize_gate "$out"
  else
    echo "FAIL: $tag did not become healthy!"
    tail -n 20 "$ROOT/logs/llama-server.log"
  fi
  "$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true
  sleep 2
}

# 1. Track B fast (033d: IQ3_XXS + DFlash2, 96K, FA_VEC=2, -ub 512)
run_llama_gate "033d_llama_fast_96k_p5" "RVN-GSQ-RCO-IQ3_XXS" 98304 \
  -m "$ROOT/models/gguf/RVN-GSQ-RCO-IQ3_XXS.gguf" -a "RVN-GSQ-RCO-IQ3_XXS" \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 98304 -ub 512 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  -md "$ROOT/models/gguf/Qwen3.8-27B-DFlash2-Q4_K_M.gguf" -ngld 99 \
  --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-n-ubatch 32 --reasoning-format deepseek

# 2. Track B llama-long (034: IQ3_XXS-mtp4, 160K, FA_VEC=2, -ub 512)
run_llama_gate "034_llama_long_160k_p5" "RVN-GSQ-RCO-IQ3_XXS-mtp" 163840 \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_XXS-mtp.gguf" -a "RVN-GSQ-RCO-IQ3_XXS-mtp" \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 163840 -ub 512 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 16 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-backend-sampling --reasoning-format deepseek

# 3. Track B llama-256k (035b: IQ2_S, 262,144, FA_VEC=2, -ub 256)
run_llama_gate "035b_llama_256k_p5" "RVN-GSQ-RCO-IQ2_S" 262144 \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" -a "RVN-GSQ-RCO-IQ2_S" \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 262144 -ub 256 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type none --reasoning-format deepseek

# 4. Track A exl3-fast (037e: 3.00 + DFlash2, 96K, cs=1024, sdh=16384)
run_tabby_gate "037e_exl3_fast_96k_p5" \
  "$ROOT/configs/tabby/037e-exl3-300-dflash2-96k-p5-cs1024-sdh16k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 98304

# 5. Track A exl3-maxiq (038a: 3.45 + DFlash2, 32K, sdh=16384)
run_tabby_gate "038a_exl3_maxiq_32k_p5" \
  "$ROOT/configs/tabby/038a-exl3-345-dflash2-32k-p5-sdh16k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.45bpw" 32768

# 6. Track A 256k (040: 3.00 non-spec, 262,144, per-R<=2 INT8 GEMV bypass)
run_tabby_gate "040_exl3_256k_p5" \
  "$ROOT/configs/tabby/040-exl3-300-nonspec-256k-p5.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" 262144

powerprofilesctl set balanced 2>/dev/null || true
rm -f "$ROOT/logs/.saved_power_profile"
trap - EXIT
echo "=== ALL 6 PHASE 5 QUALIFICATION GATES COMPLETE ==="
