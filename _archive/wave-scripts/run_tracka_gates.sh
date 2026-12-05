#!/usr/bin/env bash
set -u
ROOT="/home/para/llm-engine"
cd "$ROOT"

trap '"$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true; powerprofilesctl set balanced 2>/dev/null || true' EXIT

wait_healthy() {
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/v1/models | grep -q '"id"'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

run_tabby_gate() {
  local tag="$1"
  local yml="$2"
  local model="$3"
  local needle_tok="$4"
  local out="$ROOT/logs/gate_${tag}.json"
  echo "================================================================"
  echo "GATE: $tag | model=$model | needle_tokens=$needle_tok"
  echo "================================================================"
  "$ROOT/scripts/stop_server.sh"
  sleep 2
  bash "$ROOT/scripts/launch_tabby.sh" "$yml"
  if ! wait_healthy; then
    echo "FAIL: $tag did not become healthy!"
    tail -n 30 "$ROOT/logs/tabby-server.log"
    return 1
  fi
  python3 "$ROOT/scripts/quality_gate.py" \
    --base-url http://127.0.0.1:8000 \
    --model "$model" \
    --needle-tokens "$needle_tok" > "$out"
  local rc=$?
  echo "EXIT=$rc | saved -> $out"
  python3 - "$out" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d["gates"].items():
    if k == "needles":
        for nk, nv in v.items():
            print(f"  needle[{nk}]: ok={nv['ok']} found={nv['found']} tokens={nv['prompt_tokens']} wall={nv['wall_s']}s")
    else:
        print(f"  {k}: ok={v.get('ok')}")
PY
  "$ROOT/scripts/stop_server.sh"
  sleep 2
}

run_tabby_gate "021c_exl3_300_dflash2_96k" \
  "$ROOT/configs/tabby/021c-exl3-300-dflash2-96k-43-cs1024.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" \
  98304

run_tabby_gate "025c_exl3_345_dflash2_32k" \
  "$ROOT/configs/tabby/025c-exl3-345-dflash2-32k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.45bpw" \
  32768

run_tabby_gate "028_exl3_300_mtp_160k" \
  "$ROOT/configs/tabby/028-exl3-300-mtp-160k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" \
  163840

run_tabby_gate "027_exl3_300_nonspec_256k" \
  "$ROOT/configs/tabby/027-exl3-300-nonspec-256k.yml" \
  "0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw" \
  262144

# Also verify Track B full native 262,144 (020) needle gate!
echo "================================================================"
echo "GATE: 020_llama_iq2s_256k_full | needle_tokens=262144"
echo "================================================================"
"$ROOT/scripts/stop_server.sh"
sleep 2
env GGML_CUDA_FA_VEC_QUANT_MAX_Q=64 bash "$ROOT/scripts/launch_llama.sh" \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" \
  -a "RVN-GSQ-RCO-IQ2_S" \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' \
  -c 262144 -ub 64 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type none --reasoning-format deepseek
if wait_healthy; then
  out="$ROOT/logs/gate_020_llama_iq2s_256k_full.json"
  python3 "$ROOT/scripts/quality_gate.py" \
    --base-url http://127.0.0.1:8000 \
    --model "RVN-GSQ-RCO-IQ2_S" \
    --needle-tokens 262144 > "$out"
  rc=$?
  echo "EXIT=$rc | saved -> $out"
  python3 - "$out" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d["gates"].items():
    if k == "needles":
        for nk, nv in v.items():
            print(f"  needle[{nk}]: ok={nv['ok']} found={nv['found']} tokens={nv['prompt_tokens']} wall={nv['wall_s']}s")
    else:
        print(f"  {k}: ok={v.get('ok')}")
PY
else
  echo "FAIL: 020 did not become healthy!"
fi
"$ROOT/scripts/stop_server.sh"
echo "=== ALL STEP 4 GATES COMPLETE ==="
