#!/usr/bin/env bash
# Memory watchdog probe for bench.py on CachyOS + rootless Podman + discrete NVIDIA GPU.
# Prints peak-checked memory in BYTES to stdout.
# Enforces TWO hard limits:
#   1) GPU VRAM used by model server (or total GPU VRAM minus desktop baseline) <= VRAM_CAP_GIB (default 14.0 GiB)
#   2) Container host RSS <= RAM_CAP_GIB (default 24.5 GiB)
# If EITHER cap is exceeded, prints a sentinel > bench.py cap_gib so the watchdog trips immediately.
set -euo pipefail

CONTAINER="${1:-qwen38-engine}"
VRAM_CAP_MIB="${VRAM_CAP_MIB:-14336}"   # 14.0 GiB
RAM_CAP_MIB="${RAM_CAP_MIB:-25088}"     # 24.5 GiB

# Query total GPU VRAM used across GPU 0 AND LLM server compute VRAM (excluding desktop Electron/Discord/hyprswitch)
gpu_total_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 0)
gpu_apps_mib=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F',' 'tolower($1) ~ /(llama-server|python|tabby|exllama)/ {gsub(/ /,"",$2); s+=$2} END{print s+0}')

# Query container host memory (RSS) via podman stats if container is running
host_rss_mib=0
if command -v podman >/dev/null 2>&1; then
  mem_str=$(podman stats --no-stream --format '{{.MemUsage}}' "$CONTAINER" 2>/dev/null | awk '{print $1}' || echo "")
  if [ -n "$mem_str" ]; then
    host_rss_mib=$(python3 -c "
import re, sys
s = sys.argv[1].strip()
m = re.match(r'^([0-9.]+)\s*([KMGTP]?i?B)$', s, re.I)
if not m:
    print(0); sys.exit(0)
val, unit = float(m.group(1)), m.group(2).lower()
mult = {'b': 1/1048576, 'kb': 1/1024, 'kib': 1/1024, 'mb': 1, 'mib': 1, 'gb': 1024, 'gib': 1024, 'tb': 1048576, 'tib': 1048576}.get(unit, 0)
print(int(val * mult))
" "$mem_str")
  fi
fi

# Primary reported metric for bench.py cap_gib (set cap_gib=14.0 in configs -> tracks compute-app VRAM,
# while tripping immediately if total GPU memory > 16050 MiB or host RSS > RAM_CAP_MIB)
if [ "${gpu_total_mib:-0}" -gt 16050 ] || [ "${host_rss_mib:-0}" -gt "$RAM_CAP_MIB" ]; then
  echo $((999 * 1073741824))
  exit 0
fi

echo $(( ${gpu_apps_mib:-0} * 1048576 ))
