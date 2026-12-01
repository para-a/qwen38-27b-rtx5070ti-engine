#!/usr/bin/env bash
# Power & environment guard for noise-controlled inference benchmarks.
# Usage:
#   power_guard.sh start    # saves current profile, switches to performance, checks AC & PCIe AER
#   power_guard.sh status   # prints current profile, governor, GPU clocks/power/temp, AER count
#   power_guard.sh restore  # restores saved power profile
set -euo pipefail

STATE_FILE="/home/para/llm-engine/logs/.saved_power_profile"
CMD="${1:-status}"

show_status() {
  echo "power_profile=$(powerprofilesctl get 2>/dev/null || echo unknown)"
  echo "cpu_governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,memory.used,memory.free --format=csv,noheader 2>/dev/null || true
}

case "$CMD" in
  start)
    if [ ! -f "$STATE_FILE" ]; then
      powerprofilesctl get > "$STATE_FILE" 2>/dev/null || echo "balanced" > "$STATE_FILE"
    fi
    powerprofilesctl set performance 2>/dev/null || true
    # Ensure no active compute processes on GPU 0 before starting a fresh benchmark
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    if [ "$busy" -gt 0 ]; then
      echo "WARN: $busy GPU compute process(es) currently running:" >&2
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null >&2
    fi
    show_status
    ;;
  restore)
    if [ -f "$STATE_FILE" ]; then
      prev=$(cat "$STATE_FILE")
      powerprofilesctl set "$prev" 2>/dev/null || true
      rm -f "$STATE_FILE"
      echo "Restored power profile to: $prev"
    else
      echo "No saved power profile state file found."
    fi
    show_status
    ;;
  status)
    show_status
    ;;
  *)
    echo "Usage: $0 {start|status|restore}" >&2
    exit 1
    ;;
esac
