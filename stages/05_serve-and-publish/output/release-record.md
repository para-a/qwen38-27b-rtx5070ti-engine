# Release Record - Phase 5 live deployment & GitHub publication

- **Champions promoted:** All 8 modes updated in [best-config.json](../../../best-config.json) and [bin/qwen-serve](../../../bin/qwen-serve) (with `~800 MiB` VMM/browser VRAM auto-fit cushion, `12,288 MiB` lazy DDR5 prompt cache, built-in Web UI at `http://127.0.0.1:8000/`, and eager 1-token CUDA warmup check).
- **Live verification:** `qwen-serve --mode fast` verified `READY` with `203.3 tok/s` live generation (`37/42` draft accepted) and `720 MiB` free GPU headroom remaining; host power profile restored to `balanced`.
- **GitHub repository:** `https://github.com/para-a/qwen38-27b-rtx5070ti-engine` (`main`), audited `0` secrets, `0` personal emails, `0` binary weights/caches committed, all 13 engine commits exported cleanly under `patches/`.
