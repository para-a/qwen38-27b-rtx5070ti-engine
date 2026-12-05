# 05_serve-and-publish - promote champions, verify live, publish

One job: wire qualified champions into `bin/qwen-serve` and `best-config.json`, verify live warmup serving, audit privacy, and push cleanly to GitHub.

## Inputs
- Working (this run): `../04_quality-gate/output/gate-summary.md`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../map/effects/CONTEXT.md`
- Reference (every run): `../../bin/qwen-serve`
- Reference (every run): `../../best-config.json`

Do NOT load: `configs/*.json`, `ledger.jsonl`, or `_archive/`.

## Process
1. Confirm `../04_quality-gate/output/check.md` starts with `pass` and read `../../map/effects/CONTEXT.md` before editing `bin/qwen-serve` or configs.
2. Update `best-config.json`, `bin/qwen-serve` (preserving `~800 MiB` VMM/browser cushion and 1-token warmup), and `README.md`; re-export any new engine commits into `patches/`.
3. Launch the default champion (`bash bin/qwen-serve --mode fast`), confirm `READY`, verify `http://127.0.0.1:8000/` (Web UI) and a live `/v1/chat/completions` call, and verify `powerprofilesctl get` is `balanced`.
4. Run ICM link check (`python3 -I _tools/links.py`) and secret/privacy scan over `git ls-files` (zero tokens, zero personal emails, zero `box-home/`/`models/`/`engines/`), then record release SHA & status in `output/release-record.md`.

## Outputs
- `release-record.md` -> `output/`
- `check.md` -> `output/`
- Updated `../../best-config.json`, `../../bin/qwen-serve`, `../../patches/`

## Check
`python3 -I _tools/links.py` exits `0`, privacy scan reports `0` secret hits, live `qwen-serve --mode fast` passes 1-token warmup with `>= 500 MiB` free VRAM, and `powerprofilesctl get` reports `balanced`. Write `output/check.md` starting with `pass` or `fail: <why>`.
