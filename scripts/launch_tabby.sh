#!/usr/bin/env bash
# Launches TabbyAPI (ExLlamaV3) inside frozen `qwen38-engine` Distrobox on 127.0.0.1:8000.
set -euo pipefail

ROOT="/home/para/llm-engine"
CFG="${1:?tabby config yaml required}"
LOG_FILE="$ROOT/logs/tabby-server.log"

"$ROOT/scripts/stop_server.sh" >/dev/null 2>&1 || true

setsid nohup distrobox enter qwen38-engine -- bash -c "
  export CUDA_HOME=/usr/local/cuda-13.0
  export PATH=\"$ROOT/box-home/venv/bin:/usr/local/cuda-13.0/bin:\$PATH\"
  export LD_LIBRARY_PATH=\"/usr/local/cuda-13.0/lib64:\${LD_LIBRARY_PATH:-}\"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export EXL3_AUTOSPLIT_MARGIN_MB="${EXL3_AUTOSPLIT_MARGIN_MB:-96}"
  cd \"$ROOT/engines/tabbyAPI\"
  echo \$\$ > \"$ROOT/logs/inner.pid\"
  exec python main.py --config \"$CFG\"
" > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$ROOT/logs/server.pid"
