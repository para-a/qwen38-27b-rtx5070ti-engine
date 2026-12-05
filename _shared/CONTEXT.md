# _shared - factory constraints and reference

One job: hold stable hardware measurements, hard engineering constraints, and rejected levers shared by every pipeline run. Never store per-run artifacts here.

## Shelves

| File | Load when |
|---|---|
| [hardware-ceilings.md](hardware-ceilings.md) | Computing theoretical tok/s or prefill ceilings for a quant/mode |
| [constraints.md](constraints.md) | Checking hard VRAM/RAM caps, compiler pins, model geometry, or GitHub privacy rules |
| [rejected-levers.md](rejected-levers.md) | Planning a new experiment (prevent rerunning known dead ends) |

Do NOT slurp all of `_shared/` blindly: each stage's `CONTEXT.md` names the exact file(s) it needs under `## Inputs`.
