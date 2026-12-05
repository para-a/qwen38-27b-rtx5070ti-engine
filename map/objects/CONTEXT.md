# objects - noun clusters by editing concern

One job: route to the verified object card owning a runtime script, engine patch series, or config/verification artifact. Never slurp all clusters at once.

| Cluster | Generated Index | Owns |
|---|---|---|
| `runtime/` | [_index.md](runtime/_index.md) | `bin/qwen-serve`, `bin/qwen-stop`, `container/`, `scripts/stop_server.sh`, `power_guard.sh`, `mem_probe.sh` |
| `engines/` | [_index.md](engines/_index.md) | `patches/{llama.cpp,exllamav3,tabbyAPI}/`, `scripts/launch_llama.sh`, `launch_tabby.sh`, `seed_sparse_head.py` |
| `configs/` | [_index.md](configs/_index.md) | `best-config.json`, `configs/tabby/037*`–`040*`, `ledger.jsonl`, `scripts/quality_gate.py`, `colab/` |
