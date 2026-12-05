---
type: object
cluster: engines
universe: live
status: verified
verified_date: 2026-12-05
verified_ref: 8996f50
entity: patches/tabbyAPI/UPSTREAM_BASE.txt
description: TabbyAPI OpenAI server wrapper, root / -> /ui/ Web UI redirect patch, and DDR5 sysmem tiering
---

# tabbyapi-webui

Track A HTTP/OpenAI server (`engines/tabbyAPI` branch `custom-rtx5070ti @ 8996f50`, exported in `patches/tabbyAPI/`) serving the `ExLlamaV3` backend, built-in browser Chat UI, and DDR5 KV/recurrent cache tiers.

## Why this shape

Upstream TabbyAPI mounts its static chat UI at `/ui/` and leaves `/` returning 404, while benchmark YAMLs kept `web_ui: false` and `sysmem_kv_cache: 0`. Adding a 3-line root `/` → `/ui/` redirect (`0001` patch) plus live YAML rewriting in `bin/qwen-serve` makes `http://127.0.0.1:8000/` open a browser chat client identically across all 8 Track A and Track B modes while enabling 12 GiB DDR5 prompt caching.

## Shape

- Upstream base: `theroyallab/tabbyAPI @ d5ed1fe` (`patches/tabbyAPI/UPSTREAM_BASE.txt:1-3`)
- Patch `0001`: `@app.get("/") -> RedirectResponse("/ui/")` in `endpoints/ui/router.py` (`patches/tabbyAPI/0001-web_ui-redirect-root-to-ui-so-http-127.0.0.1-8000-op.patch`)
- Runtime overrides injected by `qwen-serve` into `logs/active-tabby.yml`: `web_ui: true` (`bin/qwen-serve:291`), `sysmem_recurrent_cache: 4096` + `sysmem_kv_cache: 8192` (`bin/qwen-serve:294-302`).

Citations: `patches/tabbyAPI/UPSTREAM_BASE.txt:1-3`, `bin/qwen-serve:288-309`

## Connected to

- **owns:** `patches/tabbyAPI/0001-*.patch`, `http://127.0.0.1:8000/ui/` & `/ui/status` (Track A)
- **owned-by:** [container-box](../runtime/container-box.md)
- **joins:** [exllamav3-patches](exllamav3-patches.md), [qwen-serve](../runtime/qwen-serve.md), [champion-registry](../configs/champion-registry.md)
- **looks-like-but-is-not:** `llama-server` built-in Llama Chat UI (served natively at `/` on Track B modes)

## If you change this

- **Hits:** Track A browser UX (`/` and `/ui/`), `bin/qwen-serve` Track A `sed` rewrites (`bin/qwen-serve:288-308`), and `patches/tabbyAPI/`.
- **Does not hit:** Track B `llama.cpp` modes or `ExLlamaV3` CUDA kernels.

## Surfaces

| Surface | Role |
|---|---|
| `bin/qwen-serve` | Generates `logs/active-tabby.yml` and launches via `scripts/launch_tabby.sh` |
| Browser clients | Opens `http://127.0.0.1:8000/` (redirects to `/ui/`) |

## See

- Source: [patches/tabbyAPI/UPSTREAM_BASE.txt](../../../patches/tabbyAPI/UPSTREAM_BASE.txt)
- Source: [bin/qwen-serve](../../../bin/qwen-serve)
