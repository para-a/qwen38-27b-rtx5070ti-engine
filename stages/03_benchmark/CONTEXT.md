# 03_benchmark - run controlled A/B speed experiments

One job: benchmark single-lever candidates against interleaved controls across >= 6 diverse prompts inside the 14.0 GiB VRAM and 24.5 GiB RAM caps.

## Inputs
- Working (this run): `../02_weights-and-patches/output/patch-manifest.md`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../_shared/hardware-ceilings.md`
- Reference (every run): `../../_shared/rejected-levers.md`
- Reference (every run): `../../_templates/experiment-config.json`
- Reference (every run): `../../_templates/tabby-mode.yml`

Do NOT load: `_archive/`, `patches/`, `colab/`, or `logs/gate_*.json`.

## Process
1. Confirm `../02_weights-and-patches/output/check.md` starts with `pass`, and confirm the candidate lever is not already ruled out in `../../_shared/rejected-levers.md`.
2. Copy `_templates/experiment-config.json` to `configs/<NNN>-<slug>.json` (and `_templates/tabby-mode.yml` to `configs/tabby/` for Track A), changing exactly one lever per run.
3. Lock power profile (`bash scripts/power_guard.sh start`) with an `EXIT` trap restoring `balanced`, and run 6-rep benchmarks via `scripts/launch_llama.sh` / `scripts/launch_tabby.sh` + `scripts/mem_probe.sh`, appending results to `ledger.jsonl`. Report Thinking OFF and Thinking ON separately.
4. Update `output/experiment-log.md` with every run verdict (keep/reject); append confirmed dead ends to `_shared/rejected-levers.md`.
5. Restore host power profile (`bash scripts/power_guard.sh restore`) and stop servers (`bash scripts/stop_server.sh`).

## Outputs
- `experiment-log.md` -> `output/`
- `check.md` -> `output/`
- Appended telemetry -> `../../ledger.jsonl`

## Check
Every promoted candidate beats its control cleanly across >= 6 reps with `flags: []`, `mem_peak_gib <= 14.0`, `0` host swap spill, and `powerprofilesctl get` restored to `balanced`. Write `output/check.md` starting with `pass` or `fail: <why>`.
