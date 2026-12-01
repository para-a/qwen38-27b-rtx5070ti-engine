#!/usr/bin/env bash
# Launches llama-server inside frozen `qwen38-engine` Distrobox on 127.0.0.1:8000.
# Writes exact container-side PID to inner.pid so stop_server.sh drains cleanly via SIGTERM.
# Optional env: GGML_CUDA_FA_VEC_QUANT_MAX_Q (forwarded into container when set).
set -euo pipefail

ROOT="/home/para/llm-engine"
LOG_FILE="$ROOT/logs/llama-server.log"

"$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true

fa_env=""
if [ -n "${GGML_CUDA_FA_VEC_QUANT_MAX_Q:-}" ]; then
  fa_env="export GGML_CUDA_FA_VEC_QUANT_MAX_Q=$(printf '%q' "$GGML_CUDA_FA_VEC_QUANT_MAX_Q");"
fi

args_quoted=$(printf '%q ' "$@")
setsid nohup distrobox enter qwen38-engine -- bash -c "
  export LD_LIBRARY_PATH=\"/usr/local/cuda-13.0/lib64:\${LD_LIBRARY_PATH:-}\"
  $fa_env
  echo \$\$ > '$ROOT/logs/inner.pid'
  exec '$ROOT/engines/llama.cpp/build/bin/llama-server' --host 127.0.0.1 --port 8000 $args_quoted
" > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$ROOT/logs/server.pid"
