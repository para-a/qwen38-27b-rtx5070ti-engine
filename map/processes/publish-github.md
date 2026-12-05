---
type: process
status: verified
verified_date: 2026-12-05
consumes:
  - ../objects/configs/champion-registry.md
  - ../objects/engines/llama-cpp-patches.md
  - ../objects/engines/exllamav3-patches.md
  - ../objects/engines/tabbyapi-webui.md
produces:
  - ../objects/configs/champion-registry.md
description: Audit privacy/links and push clean patches, configs, and ICM docs to GitHub
---

# publish-github

Verifies zero leaked secrets, checks all ICM relative links and indexes, and pushes `main` to `https://github.com/para-a/qwen38-27b-rtx5070ti-engine`.

## Input → Movement → Output

Takes local workspace edits (launchers, configs, ICM docs, and freshly exported `patches/`). Regenerates `_index.md` files via `_tools/index.py`, validates every link and contract input via `_tools/links.py`, scans all `git ls-files` for tokens/emails/IPs/binaries, commits with `para-a@users.noreply.github.com` (and `gemini-code-assist[bot]` co-author), and pushes `origin main`. Outputs a clean, privacy-audited public GitHub commit.

## Why this shape

`box-home/` contains Hugging Face tokens and shell history, and `models/` holds 65+ GB of weights. Running `.gitignore` enforcement + automated secret scanning + `_tools/links.py` before every push prevents both credential leaks and broken documentation graphs.

## Steps

1. Re-export any new commits from `engines/{llama.cpp,exllamav3,tabbyAPI}` into `patches/` (`git format-patch`).
2. Regenerate map indexes: `python3 -I _tools/index.py map/objects/runtime map/objects/engines map/objects/configs map/processes`.
3. Validate ICM link/input graph: `python3 -I _tools/links.py`.
4. Audit all tracked files (`git ls-files`) for secrets, personal emails, binary files, or disallowed paths (`box-home/`, `models/`, `engines/`, `skill/`, `*.log`).
5. Commit as `para-a <para-a@users.noreply.github.com>` and run `git push origin main`.

## If you change this

- **Hits:** Public GitHub repository `para-a/qwen38-27b-rtx5070ti-engine` and `.gitignore` rules.
- **Does not hit:** Local live inference server or container runtime.

## Surfaces

| Surface | Role |
|---|---|
| `gh` / `git` (`origin`) | Pushes `main` to `para-a/qwen38-27b-rtx5070ti-engine` |
| `_tools/links.py` & `_tools/index.py` | Enforces structural integrity pre-push |

## See

- Objects: [champion-registry](../objects/configs/champion-registry.md), [llama-cpp-patches](../objects/engines/llama-cpp-patches.md)
- Source: [.gitignore](../../.gitignore), [_shared/constraints.md](../../_shared/constraints.md)
