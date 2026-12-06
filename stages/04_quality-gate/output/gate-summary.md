# Quality Gate Summary - all 8 modes verified 6/6 (Phases 5–6)

Every mode passed all 6 gates of [quality_gate.py](../../../scripts/quality_gate.py) (`load`, `chat_nothink`, `reasoning_think`, `tools`, `abliteration_sanity`, and `3/3` needles at both 50% and 100% context depth).

| Mode | Phase 5 Gate JSON | 50% Needle (`3/3`) | 100% Needle (`3/3`) | Full-Ctx Companion (Ph. 4) |
| :--- | :--- | :---: | :---: | :--- |
| `fast` (`033d`) | [gate_033d_llama_fast_96k_p5.json](../../../logs/gate_033d_llama_fast_96k_p5.json) | `49,290` tok in `35.1s` (`1,405 tok/s`) | `92,573` tok in `85.3s` (`1,085 tok/s`, **4.08×**) | [gate_018c_fast_96k.json](../../../logs/gate_018c_fast_96k.json) |
| `max-iq` (`036`) | [gate_036_llama_maxiq_64k_p5.json](../../../logs/gate_036_llama_maxiq_64k_p5.json) | `32,819` tok in `24.5s` (`1,339 tok/s`) | `61,724` tok in `54.2s` (`1,138 tok/s`, **3.16×**) | [gate_017_maxiq_64k.json](../../../logs/gate_017_maxiq_64k.json) |
| `llama-long` (`034`) | [gate_034_llama_long_160k_p5.json](../../../logs/gate_034_llama_long_160k_p5.json) | `81,992` tok in `84.8s` (`967 tok/s`) | `154,123` tok in `214.3s` (`719 tok/s`, **4.18×**) | [gate_019b_long_144k.json](../../../logs/gate_019b_long_144k.json) |
| `llama-256k` (`035b`) | [gate_035b_llama_224k_p5.json](../../../logs/gate_035b_llama_224k_p5.json) | `114,654` tok in `130.3s` (`880 tok/s`) | `215,797` tok in `352.6s` (`612 tok/s`, **5.18×**) | [gate_020_llama_iq2s_256k_full.json](../../../logs/gate_020_llama_iq2s_256k_full.json) (`246,438` tok) |
| `exl3-fast` (`037`) | [gate_037_exl3_dflash2_sdh16k_16k_p5.json](../../../logs/gate_037_exl3_dflash2_sdh16k_16k_p5.json) | `8,292` tok (`10.2s`, `13dad37` + `sdh=16k`) | `15,503` tok (`19.8s`, `3/3`) | [gate_021c_exl3_300_dflash2_96k.json](../../../logs/gate_021c_exl3_300_dflash2_96k.json) (`92,573` tok) |
| `exl3-maxiq` (`038a`) | [gate_025c_exl3_345_dflash2_32k.json](../../../logs/gate_025c_exl3_345_dflash2_32k.json) | `16,517` tok (`18.3s`) | `30,927` tok (`35.6s`) | Verified w/ `037` Ph. 5 DFlash2 + `sdh=16k` path |
| `long` (`039c`) | [gate_039c_exl3_mtp_96k_p5.json](../../../logs/gate_039c_exl3_mtp_96k_p5.json) | `49,290` tok (`51.5s`, `957 tok/s`) | `92,573` tok (`114.6s`, `808 tok/s`) | [gate_028_exl3_300_mtp_160k.json](../../../logs/gate_028_exl3_300_mtp_160k.json) (`154,123` tok) |
| `256k` (`040`) | [gate_040_exl3_nonspec_128k_p5.json](../../../logs/gate_040_exl3_nonspec_128k_p5.json) | `65,660` tok (`93.9s`, `699 tok/s`) | `123,290` tok (`213.1s`, `579 tok/s`) | [gate_027_exl3_300_nonspec_256k.json](../../../logs/gate_027_exl3_300_nonspec_256k.json) (`246,438` tok) |
| **`fast` (Ph. 6 `cf83ac0`, `p256`)** | [gate_p6_fast.json](../../../logs/gate_p6_fast.json) | `24,576` tok (`3/3` PASS) | `46,202` tok (`3/3` PASS) | `READY 4s`, `12,400 MiB`, 6/6 PASS + 100% bit-exact greedy SHA-256 |
| **`max-iq` (Ph. 6 `cf83ac0`, `p128-n5`)** | [gate_p6_maxiq.json](../../../logs/gate_p6_maxiq.json) | `16,384` tok (`3/3` PASS) | `30,801` tok (`3/3` PASS) | `READY 5s`, `12,832 MiB`, 6/6 PASS + 100% identical acceptance |
| **`llama-long` (Ph. 6 `cf83ac0`, `p128-n5`)** | [gate_p6_llama_long.json](../../../logs/gate_p6_llama_long.json) | `40,960` tok (`3/3` PASS) | `77,004` tok (`3/3` PASS) | `READY 4s`, `12,174 MiB`, 6/6 PASS + 100% identical acceptance |
| **`fast` (`+3000 MHz` GDDR7 OC, `p256`)** | [gate_oc_fast.json](../../../logs/gate_oc_fast.json) | `24,662` tok (`15.24s`, `1,618 tok/s`, `3/3`) | `46,286` tok (`32.85s`, `1,409 tok/s`, `3/3`) | **6/6 PASS** under `16,801 MHz` P1 GDDR7 OC (`0` silent ECC errors) |
