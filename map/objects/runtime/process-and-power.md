---
type: object
cluster: runtime
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 25b9181
entity: scripts/stop_server.sh
description: PID-file server teardown, LLM-isolated VRAM/RAM watchdog, and host power-profile guard
---

# process-and-power

Operational safety scripts (`scripts/stop_server.sh`, `bin/qwen-stop`, `scripts/mem_probe.sh`, `scripts/power_guard.sh`) controlling clean teardown, memory caps, and CPU/GPU power profiles.

## Why this shape

`pkill -f` can accidentally kill unrelated desktop or agent sessions; `stop_server.sh` drains via `logs/inner.pid` and `logs/server.pid` only. `mem_probe.sh` sums GPU VRAM strictly for LLM compute PIDs (`llama-server|python|tabby|exllama`) so Electron/Discord GPU spikes do not trigger false `14.0 GiB` aborts while keeping a hard `16,050 MiB` total GPU guard and `24.5 GiB` host RAM / `0` swap guard.

## Shape

- PID-file shutdown: `INNER_PID_FILE="$ROOT/logs/inner.pid"`, `HOST_PID_FILE="$ROOT/logs/server.pid"` (`scripts/stop_server.sh:7-8`)
- Host stop wrapper: `bin/qwen-stop` (symlinked at `~/.local/bin/qwen-stop`) calls `stop_server.sh` and forces `powerprofilesctl set balanced` (`bin/qwen-stop:6-8`)
- LLM-only VRAM probe: filters `nvidia-smi --query-compute-apps` on `llama-server|python|tabby|exllama` (`scripts/mem_probe.sh:16,43`)
- Power guard: saves/locks `performance` during benchmarks and restores `balanced` (`scripts/power_guard.sh`)

Citations: `scripts/stop_server.sh:7-8`, `scripts/mem_probe.sh:7,16,36,43`, `bin/qwen-stop:6-8`

## Connected to

- **owns:** `logs/inner.pid`, `logs/server.pid`, `logs/.saved_power_profile`
- **owned-by:** external host symlink `~/.local/bin/qwen-stop`
- **joins:** [qwen-serve](qwen-serve.md), [quality-gates](../configs/quality-gates.md)
- **looks-like-but-is-not:** `nvidia-smi` raw total GPU memory (which includes `2–3.5 GiB` of Hyprland/Quickshell/Discord/Firefox VRAM)

## If you change this

- **Hits:** 96 references to `scripts/stop_server.sh` (`bin/qwen-serve`, `bin/qwen-stop`, all `configs/*.json`), 74 references to `scripts/mem_probe.sh`, and host `balanced` power restoration.
- **Does not hit:** Model weights, kernel binaries, or TabbyAPI YAML schemas.

## Surfaces

| Surface | Role |
|---|---|
| `bin/qwen-serve` & `bin/qwen-stop` | Calls `stop_server.sh` on mode switch and shutdown |
| Benchmark configs (`configs/*.json`) | Polls `mem_probe.sh` every 2s against `cap_gib: 14.0` |

## See

- Source: [scripts/stop_server.sh](../../../scripts/stop_server.sh)
- Source: [scripts/mem_probe.sh](../../../scripts/mem_probe.sh)
- Source: [scripts/power_guard.sh](../../../scripts/power_guard.sh)
- Source: [bin/qwen-stop](../../../bin/qwen-stop)
