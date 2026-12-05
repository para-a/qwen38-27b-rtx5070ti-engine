---
type: object
cluster: configs
universe: live
status: verified
verified_date: 2026-12-06
verified_ref: cf83ac0
entity: best-config.json
description: Champion telemetry registry, active Track A YAML templates (037–040), and raw benchmark ledger
---

# champion-registry

Machine-readable Phase 5 champion summary (`best-config.json`), the 5 live Track A YAML configs (`configs/tabby/037b`, `037e`, `038a`, `039a`, `040`) read by `bin/qwen-serve`, and the append-only 6-rep benchmark ledger (`ledger.jsonl`).

## Why this shape

Separates active serving presets (`configs/tabby/037*`–`040*` + `best-config.json`) from historical benchmark specs (`configs/000`–`040*.json`, `universe: leftover`) while keeping raw per-rep numbers in one immutable JSONL source of truth (`ledger.jsonl`).

## Shape

- Active Track A YAML inputs read by `bin/qwen-serve:191-235`:
  - `configs/tabby/037e-exl3-300-dflash2-96k-p5-cs1024-sdh16k.yml` (`exl3-fast` >=14 GiB)
  - `configs/tabby/037b-exl3-300-dflash2-96k-p5-sdh16k.yml` (`exl3-fast` step-down tiers)
  - `configs/tabby/038a-exl3-345-dflash2-32k-p5-sdh16k.yml` (`exl3-maxiq`)
  - `configs/tabby/039a-exl3-300-mtp-160k-p5-nosdh.yml` (`long`)
  - `configs/tabby/040-exl3-300-nonspec-256k-p5.yml` (`256k`)
- Champion record: `best-config.json` (default mode, commit SHAs across all 3 engines, verified metrics for all 8 modes).
- Raw telemetry: `ledger.jsonl` (110 JSON lines across Phases 0–6).

Citations: `best-config.json:1-177`, `bin/qwen-serve:191-235`, `ledger.jsonl:1-86`

## Connected to

- **owns:** `best-config.json`, `ledger.jsonl`, `configs/tabby/037*`–`040*`
- **owned-by:** [03_benchmark](../../../stages/03_benchmark/CONTEXT.md) and [05_serve-and-publish](../../../stages/05_serve-and-publish/CONTEXT.md)
- **joins:** [qwen-serve](../runtime/qwen-serve.md), [tabbyapi-webui](../engines/tabbyapi-webui.md), [quality-gates](quality-gates.md)
- **looks-like-but-is-not:** `configs/000`–`040*.json` and `configs/tabby/021`–`032*.yml` (historical `leftover` experiment specs kept for repro)

## If you change this

- **Hits:** Track A launch behavior (`bin/qwen-serve` uses `sed` to rewrite `host`, `port`, `web_ui`, `max_seq_len`, `cache_size`, `sysmem_*`, `chunk_size`, `sparse_draft_head` in `037*`–`040*` YAMLs).
- **Does not hit:** Track B `llama.cpp` modes (whose CLI flags live inline inside `bin/qwen-serve:88-186`).

## Surfaces

| Surface | Role |
|---|---|
| `bin/qwen-serve` | Copies and patches `configs/tabby/037*`–`040*` into `logs/active-tabby.yml` |
| `stages/03_benchmark` & `05_serve-and-publish` | Appends `ledger.jsonl` and promotes winners into `best-config.json` |

## See

- Source: [best-config.json](../../../best-config.json)
- Source: [ledger.jsonl](../../../ledger.jsonl)
- Source: [configs/tabby/037e-exl3-300-dflash2-96k-p5-cs1024-sdh16k.yml](../../../configs/tabby/037e-exl3-300-dflash2-96k-p5-cs1024-sdh16k.yml)
