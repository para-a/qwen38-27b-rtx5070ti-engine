# Qwen3.8-27B RTX 5070 Ti Inference Engine

Personalized Blackwell (`sm_120`, 16 GB) local LLM serving and kernel-optimization workspace for `0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored` (RVN) across `llama.cpp` (Track B) and `ExLlamaV3 + TabbyAPI` (Track A).

Recipe: **Pipeline + System Map** (5 gated stages in `stages/` + code/config edit graph in `map/`, over held runtime anchors).

## Where things live

| Folder | Role |
|---|---|
| `stages/` | 5-stage optimization & qualification pipeline (`01_`–`05_`) |
| `map/` | System map: live/leftover/ghost nouns, verbs, and change-impact index |
| `_shared/` | Factory: stable hardware ceilings, hard constraints, and rejected levers |
| `_templates/` | Blank starters for new stages, map cards, benchmark specs, and Tabby configs |
| `_tools/` | ICM verifiers (`links.py`, `index.py`, `viz.py`) |
| `_archive/` | Historical Wave 3–6 scripts and legacy docs (never live inputs) |
| `bin/`, `scripts/`, `configs/`, `patches/`, `container/`, `colab/`, `logs/` | Held runtime anchors (pointed to by `~/.local/bin/qwen-*`, Distrobox, and 111 configs) |

## Route by task

| If you are... | Open | Then stop at |
|---|---|---|
| Starting or continuing an optimization cycle | [CONTEXT.md](CONTEXT.md) | the current stage's `## Check` |
| Changing code, kernels, configs, or launchers | [map/AGENTS.md](map/AGENTS.md) | [map/effects/CONTEXT.md](map/effects/CONTEXT.md) |
| Checking what hardware or rules constrain a run | [_shared/CONTEXT.md](_shared/CONTEXT.md) | the specific rule file you need |
| Checking current workspace status | scan `stages/*/output/` and `stages/*/output/check.md` | report disk verdicts |
| Running or switching the live local server | [bin/qwen-serve](bin/qwen-serve) or [README.md](README.md) | `qwen-serve --status` |

## Deliberate invariant exception

Runtime folders (`bin/`, `scripts/`, `configs/`, `patches/`, `container/`, `colab/`, `logs/`, plus gitignored `box-home/`, `models/`, `engines/`) remain at repo root rather than inside `stages/` because external host symlinks (`~/.local/bin/qwen-serve`, `~/.local/bin/qwen-stop`), Podman Distrobox `--home` mounts, and 111 config/script paths hard-reference them. Stages and `map/` cite them in place.

## The one rule

Nothing advances past a stage until its `## Check` passes (and writes `pass` to `output/check.md`), and nothing edits a runtime file without checking [map/effects/CONTEXT.md](map/effects/CONTEXT.md) first.
