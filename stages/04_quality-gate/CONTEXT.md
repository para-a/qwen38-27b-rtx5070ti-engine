# 04_quality-gate - verify quality and full-context needles

One job: qualify every benchmark winner through all 6 quality gates, including 50% and 100% real-token Needle-in-a-Haystack recall.

## Inputs
- Working (this run): `../03_benchmark/output/experiment-log.md`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../scripts/quality_gate.py`

Do NOT load: `_shared/hardware-ceilings.md`, `_shared/rejected-levers.md`, `patches/`, or `_archive/`.

## Process
1. Confirm `../03_benchmark/output/check.md` starts with `pass` and identify each candidate mode to qualify.
2. Launch the candidate server (`scripts/launch_llama.sh` or `scripts/launch_tabby.sh`) and wait for `http://127.0.0.1:8000/v1/models`.
3. Run `python3 scripts/quality_gate.py --base-url http://127.0.0.1:8000 --model <MODEL> --needle-tokens <CTX> > logs/gate_<tag>.json`.
4. Stop the server (`bash scripts/stop_server.sh`), restore `balanced` power profile, and summarize every gate JSON into `output/gate-summary.md`.

## Outputs
- `gate-summary.md` -> `output/`
- `check.md` -> `output/`
- Per-mode JSON records -> `../../logs/gate_*.json`

## Check
Every qualified mode exits `0` from `scripts/quality_gate.py` with `ok: true` across all 6 gates (`load`, `chat_nothink`, `reasoning_think`, `tools`, `abliteration_sanity`, and `3/3` needles at both 50% and 100% depth). Write `output/check.md` starting with `pass` or `fail: <why>`.
