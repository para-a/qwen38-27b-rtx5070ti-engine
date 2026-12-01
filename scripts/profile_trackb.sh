#!/usr/bin/env bash
# Hardware-personalized RTX 5070 Ti (sm_120) profiler for llama.cpp Track B
set -euo pipefail
ROOT="/home/para/llm-engine"
BIN="$ROOT/engines/llama.cpp/build/bin"

echo "=== 1. test-backend-ops perf: MUL_MAT across GSQ-RCO quant types ==="
distrobox enter qwen38-engine -- bash -c '
  export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
  for T in iq2_s iq3_xxs iq3_s iq2_xxs iq2_xs q2_K iq4_xs q4_K q6_K; do
    echo "--- TYPE: $T ---"
    /home/para/llm-engine/engines/llama.cpp/build/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "type_a=$T,type_b=f32,m=4096,n=([1-8]|16),k=14336" 2>&1 | grep -E "MUL_MAT" || \
    /home/para/llm-engine/engines/llama.cpp/build/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "type_a=$T,type_b=f32" 2>&1 | grep -E "MUL_MAT" | head -n 12 || true
  done
'

echo "=== 2. Check CUDA Graph hits/resets + draft/verify timings on 005 DFlash2 ==="
distrobox enter qwen38-engine -- bash -c '
  export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
  export GGML_CUDA_GRAPH_DEBUG=1
  /home/para/llm-engine/engines/llama.cpp/build/bin/llama-cli --single-turn --no-display-prompt \
    -m /home/para/llm-engine/models/gguf/RVN-GSQ-RCO-IQ3_XXS.gguf \
    -md /home/para/llm-engine/models/gguf/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
    -ngl 99 -ngld 99 -fit off -ot "token_embd\.weight=CPU" \
    -c 8192 -ub 256 -fa on -ctk q4_0 -ctv q4_0 \
    --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-n-ubatch 32 \
    -n 128 --temp 0 --reasoning-budget 0 \
    -p "Write a Python function to compute Fibonacci numbers iteratively with memoization." \
    2>&1 | tee /home/para/llm-engine/logs/profile_graph_debug.log | grep -iE "cuda graph|draft|accepted|eval time|tok/s|per token|graph" | tail -n 50
'

echo "=== 3. Check CUDA Graph counts summary ==="
grep -oE "CUDA [Gg]raph[^:]*" /home/para/llm-engine/logs/profile_graph_debug.log | sort | uniq -c | sort -rn | head -n 20 || true
