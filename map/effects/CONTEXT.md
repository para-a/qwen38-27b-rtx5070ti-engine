# effects - change-impact index

One job: name which cards to open *before* editing a file or subsystem. Does not copy waterfalls; if this index and a card disagree, fix the card.

## If you are changing... (open these cards first)

| Target you plan to edit | Open these object & process cards |
|---|---|
| `bin/qwen-serve` or mode VRAM thresholds / `--cache-ram` | [qwen-serve](../objects/runtime/qwen-serve.md), [process-and-power](../objects/runtime/process-and-power.md), [serve-mode](../processes/serve-mode.md) |
| `container/Containerfile`, `setup_box.sh`, or CUDA version | [container-box](../objects/runtime/container-box.md), [rebuild-engine](../processes/rebuild-engine.md) |
| `llama.cpp` CUDA kernels or `patches/llama.cpp/` | [llama-cpp-patches](../objects/engines/llama-cpp-patches.md), [qwen-serve](../objects/runtime/qwen-serve.md), [rebuild-engine](../processes/rebuild-engine.md) |
| `ExLlamaV3` kernels, `patches/exllamav3/`, or `seed_sparse_head.py` | [exllamav3-patches](../objects/engines/exllamav3-patches.md), [champion-registry](../objects/configs/champion-registry.md), [rebuild-engine](../processes/rebuild-engine.md) |
| `TabbyAPI` Web UI, `patches/tabbyAPI/`, or `configs/tabby/037*`–`040*` | [tabbyapi-webui](../objects/engines/tabbyapi-webui.md), [qwen-serve](../objects/runtime/qwen-serve.md), [champion-registry](../objects/configs/champion-registry.md) |
| `scripts/quality_gate.py` or `logs/gate_*.json` | [quality-gates](../objects/configs/quality-gates.md), [run-quality-gate](../processes/run-quality-gate.md) |
| `scripts/stop_server.sh`, `mem_probe.sh`, or `power_guard.sh` | [process-and-power](../objects/runtime/process-and-power.md), [serve-mode](../processes/serve-mode.md) |
| `colab/quantize_exl3.py` or EXL3 weight naming | [colab-quantizer](../objects/configs/colab-quantizer.md), [champion-registry](../objects/configs/champion-registry.md) |
| `.gitignore`, `README.md`, `patches/`, or pushing to GitHub | [publish-github](../processes/publish-github.md), [../../_shared/constraints.md](../../_shared/constraints.md) |

## External consumers pointing INTO `/home/para/llm-engine` (backwards walk)

Nothing inside the repo lists these automatically; breaking any path below fails silently outside the repo:

| External Consumer (Outside Repo) | Hardcoded Path Inside Repo | Owning Card |
|---|---|---|
| Host PATH symlink `~/.local/bin/qwen-serve` | `bin/qwen-serve` | [qwen-serve](../objects/runtime/qwen-serve.md) |
| Host PATH symlink `~/.local/bin/qwen-stop` | `bin/qwen-stop` | [process-and-power](../objects/runtime/process-and-power.md) |
| Podman Distrobox `qwen38-engine` (`--home`) | `box-home/` *(gitignored)* | [container-box](../objects/runtime/container-box.md) |
| Podman Distrobox `qwen38-engine` (`--volume`) | `/home/para/llm-engine` root | [container-box](../objects/runtime/container-box.md) |
| Btrfs NOCOW (`chattr +C`) mount/flag & local weights | `models/` *(gitignored)* | [container-box](../objects/runtime/container-box.md) |
| Editable venv install (`exllamav3` `.pth` pointer) | `engines/exllamav3/` *(gitignored)* | [exllamav3-patches](../objects/engines/exllamav3-patches.md) |
| Local clients & browser bookmarks | `http://127.0.0.1:8000/` (UI) & `/v1` (API) | [qwen-serve](../objects/runtime/qwen-serve.md) |
