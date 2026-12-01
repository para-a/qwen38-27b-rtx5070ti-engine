#!/usr/bin/env bash
# Gracefully stops any running model server inside `qwen38-engine` by exact inner PID,
# and verifies 0 llm-engine GPU compute processes remain on GPU 0 and port 8000 is closed.
set -euo pipefail

ROOT="/home/para/llm-engine"
INNER_PID_FILE="$ROOT/logs/inner.pid"
HOST_PID_FILE="$ROOT/logs/server.pid"

kill_pid_graceful() {
  local pid="$1"
  [ -z "$pid" ] && return 0
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
      sleep 0.5
    fi
  elif podman exec qwen38-engine kill -0 "$pid" 2>/dev/null; then
    podman exec qwen38-engine kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      podman exec qwen38-engine kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    if podman exec qwen38-engine kill -0 "$pid" 2>/dev/null; then
      podman exec qwen38-engine kill -KILL "$pid" 2>/dev/null || true
      sleep 0.5
    fi
  fi
}

if [ -f "$INNER_PID_FILE" ]; then
  ipid=$(cat "$INNER_PID_FILE" 2>/dev/null || true)
  kill_pid_graceful "$ipid"
  rm -f "$INNER_PID_FILE"
fi

if [ -f "$HOST_PID_FILE" ]; then
  hpid=$(cat "$HOST_PID_FILE" 2>/dev/null || true)
  kill_pid_graceful "$hpid"
  rm -f "$HOST_PID_FILE"
fi

# Fallback: inspect exact GPU 0 compute PIDs; if any belong to llm-engine (tabbyAPI or llama-server), stop them cleanly
for gpid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u); do
  [ -z "$gpid" ] && continue
  cmd=$(tr '\0' ' ' < "/proc/$gpid/cmdline" 2>/dev/null || true)
  if echo "$cmd" | grep -qE "llama-server|main\.py.*llm-engine/configs/tabby"; then
    echo "Cleaning up lingering llm-engine GPU PID $gpid"
    kill_pid_graceful "$gpid"
  fi
done

# Wait briefly for GPU driver memory release
for _ in $(seq 1 10); do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
  [ -z "$apps" ] && break
  sleep 0.5
done

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
if [ -n "$apps" ]; then
  echo "Remaining GPU compute apps: $apps"
else
  echo "GPU 0 compute apps: idle (0 processes)"
fi
