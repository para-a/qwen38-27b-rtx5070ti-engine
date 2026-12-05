# map - how to walk and maintain the edit graph

One job: let an editor answer "what owns X" and "what moves if I change X" in <= 2 hops (< 8,000 tokens), without loading the whole repo.

## Universes

| Universe | Meaning in this repo |
|---|---|
| `live` | Active production path (`bin/`, 12 scripts in `scripts/`, `patches/`, `container/`, `best-config.json`, `configs/tabby/037*`–`040*`, `logs/gate_*.json`) |
| `leftover` | Present for history/repro, not on the active serving path (`configs/000`–`040*.json`, `configs/tabby/021`–`032*.yml`, `_archive/wave-scripts/`, `_archive/PLAN-legacy.md`) |
| `ghost` | Not wired (none currently active; never implement against aspirational notes) |

## Walking protocol
1. Start at [AGENTS.md](AGENTS.md) for name collisions.
2. Jump to [effects/CONTEXT.md](effects/CONTEXT.md) before any edit; open only the cards it names.
3. Follow `See` links directly to source files; if a card disagrees with source code, source code wins — fix the card.
4. After adding or editing cards, regenerate indexes from workspace root:
   `python3 -I _tools/index.py map/objects/runtime map/objects/engines map/objects/configs map/processes`
   and verify links: `python3 -I _tools/links.py`.
