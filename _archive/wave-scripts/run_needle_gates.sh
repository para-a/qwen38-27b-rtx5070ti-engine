#!/usr/bin/env bash
# Runs calibrated quality_gate.py (load, chat, reasoning, tools, abliteration 4/4,
# AND 50% + ~94% real-token Needle-in-a-Haystack retrieval) across all 4 Track B modes.
set -euo pipefail
ROOT="/home/para/llm-engine"
cd "$ROOT"

wait_health() {
  for i in $(seq 1 120); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: server failed health check" >&2
  return 1
}

trap '"$ROOT/scripts/stop_server.sh" || true' EXIT

echo "=== GATE 1: fast (018c, 96K + DFlash2, needle=98304) ==="
GGML_CUDA_FA_VEC_QUANT_MAX_Q=128 bash "$ROOT/scripts/launch_llama.sh" \
  -m "$ROOT/models/gguf/RVN-GSQ-RCO-IQ3_XXS.gguf" -a RVN-GSQ-RCO-IQ3_XXS \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 98304 -ub 128 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  -md "$ROOT/models/gguf/Qwen3.8-27B-DFlash2-Q4_K_M.gguf" -ngld 99 \
  --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-n-ubatch 32 --reasoning-format deepseek
wait_health
python3 "$ROOT/scripts/quality_gate.py" --model RVN-GSQ-RCO-IQ3_XXS --needle-tokens 98304 > "$ROOT/logs/gate_018c_fast_96k.json" && echo "GATE 1 PASS" || echo "GATE 1 FAIL (rc=$?)"
"$ROOT/scripts/stop_server.sh"

echo "=== GATE 2: long (019b, 144K + MTP4, needle=147456) ==="
GGML_CUDA_FA_VEC_QUANT_MAX_Q=128 bash "$ROOT/scripts/launch_llama.sh" \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_XXS-mtp.gguf" -a RVN-GSQ-RCO-IQ3_XXS-mtp \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 147456 -ub 128 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 16 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-backend-sampling --reasoning-format deepseek
wait_health
python3 "$ROOT/scripts/quality_gate.py" --model RVN-GSQ-RCO-IQ3_XXS-mtp --needle-tokens 147456 > "$ROOT/logs/gate_019b_long_144k.json" && echo "GATE 2 PASS" || echo "GATE 2 FAIL (rc=$?)"
"$ROOT/scripts/stop_server.sh"

echo "=== GATE 3: ultra-long (020b, 224K, needle=229376) ==="
GGML_CUDA_FA_VEC_QUANT_MAX_Q=64 bash "$ROOT/scripts/launch_llama.sh" \
  -m "$ROOT/models/gguf/RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf" -a RVN-GSQ-RCO-IQ2_S \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 229376 -ub 64 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type none --reasoning-format deepseek
wait_health
python3 "$ROOT/scripts/quality_gate.py" --model RVN-GSQ-RCO-IQ2_S --needle-tokens 229376 > "$ROOT/logs/gate_020b_224k.json" && echo "GATE 3 PASS" || echo "GATE 3 FAIL (rc=$?)"
"$ROOT/scripts/stop_server.sh"

echo "=== GATE 4: max-iq (017, 64K + MTP4 +0.95% PPL, needle=65536) ==="
GGML_CUDA_FA_VEC_QUANT_MAX_Q=128 bash "$ROOT/scripts/launch_llama.sh" \
  -m "$ROOT/models/gguf/RVN-GSQ-RCO-IQ3_S-mtp.gguf" -a RVN-GSQ-RCO-IQ3_S-mtp \
  -ngl 99 -fit off -ot 'token_embd\.weight=CPU' -c 65536 -ub 128 -np 1 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 16 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-backend-sampling --reasoning-format deepseek
wait_health
python3 "$ROOT/scripts/quality_gate.py" --model RVN-GSQ-RCO-IQ3_S-mtp --needle-tokens 65536 > "$ROOT/logs/gate_017_maxiq_64k.json" && echo "GATE 4 PASS" || echo "GATE 4 FAIL (rc=$?)"
"$ROOT/scripts/stop_server.sh"
trap - EXIT

echo "=== ALL 4 NEEDLE GATE SUMMARIES ==="
python3 -c '
import glob, json
for p in sorted(glob.glob("/home/para/llm-engine/logs/gate_*.json")):
    d = json.load(open(p))
    g = d["gates"]
    summary = {k: (v["ok"] if "ok" in v else {nk: (nv["ok"], nv["found"], nv["prompt_tokens"], nv["wall_s"]) for nk, nv in v.items()}) for k, v in g.items()}
    print(p.split("/")[-1], "->", summary)
'
