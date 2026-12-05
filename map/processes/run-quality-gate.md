---
type: process
status: verified
verified_date: 2026-12-05
consumes:
  - ../objects/configs/quality-gates.md
  - ../objects/runtime/process-and-power.md
produces:
  - ../objects/configs/quality-gates.md
  - ../objects/configs/champion-registry.md
description: Run 6/6 quality and 50%/100% needle qualification against a candidate server and restore balanced power
---

# run-quality-gate

Executes the 6-gate qualification suite against a candidate server configuration and persists structured proof JSON under `logs/gate_*.json`.

## Input → Movement → Output

Takes a candidate engine launch command, model alias, and target context size `CTX`. Locks power profile to `performance` (with `EXIT` trap restoring `balanced`), launches the server, runs `scripts/quality_gate.py` across chat/thinking/tools/abliteration/50%/100% needles, saves `logs/gate_<tag>.json`, and cleanly tears down the server. Outputs a machine-verifiable pass/fail artifact required before promoting any mode.

## Why this shape

An `EXIT` trap calling `scripts/stop_server.sh` and `powerprofilesctl set balanced` guarantees failed or interrupted long-context needle runs never strand the host in `performance` mode or leave orphaned GPU processes consuming VRAM.

## Steps

1. Lock power profile (`bash scripts/power_guard.sh start`) and register teardown trap (`scripts/stop_server.sh` + `powerprofilesctl set balanced`).
2. Launch candidate via `scripts/launch_llama.sh` or `scripts/launch_tabby.sh` and poll `http://127.0.0.1:8000/v1/models`.
3. Run `python3 scripts/quality_gate.py --base-url http://127.0.0.1:8000 --model <MODEL> --needle-tokens <CTX> > logs/gate_<tag>.json` (`scripts/quality_gate.py:198-228`).
4. Verify exit code `0` and `ok: true` across all 6 gates, update `stages/04_quality-gate/output/gate-summary.md` and `output/check.md`, and stop server.

## If you change this

- **Hits:** `logs/gate_*.json` format and `stages/04_quality-gate/output/check.md`.
- **Does not hit:** Runtime serving paths in `bin/qwen-serve`.

## Surfaces

| Surface | Role |
|---|---|
| Host Python (`python3`) | Runs `scripts/quality_gate.py` |
| `stages/04_quality-gate` | Consumes gate JSONs as stage check |

## See

- Objects: [quality-gates](../objects/configs/quality-gates.md), [process-and-power](../objects/runtime/process-and-power.md)
- Source: [scripts/quality_gate.py](../../scripts/quality_gate.py)
