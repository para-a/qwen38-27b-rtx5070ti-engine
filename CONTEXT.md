# Qwen3.8-27B Engine - the pipeline

The flow in one line: provision & measure the GPU, build/quantize & patch engines, run controlled A/B benchmarks, verify 6/6 quality + full-context needles, promote champions & publish safely.

| Stage | Job | Contract |
|---|---|---|
| `01_environment` | Provision frozen CUDA 13.0 box and measure ceilings | [CONTEXT.md](stages/01_environment/CONTEXT.md) |
| `02_weights-and-patches` | Quantize models, apply `sm_120` patches, unit-test kernels | [CONTEXT.md](stages/02_weights-and-patches/CONTEXT.md) |
| `03_benchmark` | Run noise-controlled 6-rep A/B experiments under caps | [CONTEXT.md](stages/03_benchmark/CONTEXT.md) |
| `04_quality-gate` | Verify 6/6 quality and 50%/100% needle recall | [CONTEXT.md](stages/04_quality-gate/CONTEXT.md) |
| `05_serve-and-publish` | Promote champions to `qwen-serve`, warmup, and push | [CONTEXT.md](stages/05_serve-and-publish/CONTEXT.md) |

- **Factory (stable, every run):** [_shared/CONTEXT.md](_shared/CONTEXT.md) (`hardware-ceilings.md`, `constraints.md`, `rejected-levers.md`).
- **Product (new each run):** each stage's `output/` plus `ledger.jsonl`, `logs/gate_*.json`, and `best-config.json`.
- **Code/config edit graph:** [map/AGENTS.md](map/AGENTS.md) — open before changing any runtime script, patch, or config.

Status lives on disk: a stage is complete when its `output/` holds its named artifact and `output/check.md` starts with `pass`.
