---
type: object
cluster: configs
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 25b9181
entity: scripts/quality_gate.py
description: 6-gate qualification harness (chat, thinking, tools, abliteration, 50%/100% needles) and saved JSON verdicts
---

# quality-gates

Verification harness (`scripts/quality_gate.py`) and its 16 committed JSON proof artifacts (`logs/gate_*.json`) gating every mode before promotion into `bin/qwen-serve`.

## Why this shape

Speed benchmarks alone cannot catch silent quantization corruption, broken tool-call parsing, thinking-tag regressions, or long-context KV cache degradation (such as `nvcc 13.2.78` `IQ` miscompilation or `Q4_0` KV attention bugs). Running 6 deterministic gates including real-token 50% and 100% 3-needle haystacks catches regressions before shipping.

## Shape

- Deterministic needle generator: `make_needle_doc(approx_tokens, seed=42, needles=3)` embeds three 8-char codes at 25%/50%/75% depth (`scripts/quality_gate.py:49-58`)
- 6 gates checked: `load`, `chat_nothink`, `reasoning_think`, `tools`, `abliteration_sanity`, and `needles` (`50pct` + `100pct`, `scripts/quality_gate.py:198-223`)
- Persisted verdicts: `logs/gate_*.json` (explicitly un-ignored in `.gitignore:15-16` while runtime `logs/*.log` and `*.pid` stay ignored).

Citations: `scripts/quality_gate.py:49-58,198-223`, `.gitignore:15-16`

## Connected to

- **owns:** `logs/gate_*.json` (16 verified JSON records)
- **owned-by:** [04_quality-gate](../../../stages/04_quality-gate/CONTEXT.md)
- **joins:** [champion-registry](champion-registry.md), [process-and-power](../runtime/process-and-power.md)
- **looks-like-but-is-not:** `logs/llama-server.log` and `logs/tabby-server.log` (ephemeral runtime logs, gitignored)

## If you change this

- **Hits:** [run-quality-gate](../../processes/run-quality-gate.md) and pass/fail criteria for all future promoted modes.
- **Does not hit:** Live serving via `bin/qwen-serve` or compiled engines.

## Surfaces

| Surface | Role |
|---|---|
| Host Python (`python3`) | Runs `scripts/quality_gate.py` against `http://127.0.0.1:8000` |
| `stages/04_quality-gate` | Reads JSON output to write `output/gate-summary.md` and `output/check.md` |

## See

- Source: [scripts/quality_gate.py](../../../scripts/quality_gate.py)
- Summary: [stages/04_quality-gate/output/gate-summary.md](../../../stages/04_quality-gate/output/gate-summary.md)
