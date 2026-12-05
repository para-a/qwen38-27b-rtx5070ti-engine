# System Map - Qwen3.8-27B RTX 5070 Ti Engine

Edit graph for agents modifying launchers, CUDA kernel patches, container tooling, or serving configs. Cite source files directly; this map never replaces source code.

## Where things live

| Folder | Role |
|---|---|
| `objects/` | Noun cards (`runtime/`, `engines/`, `configs/`), each with a generated `_index.md` |
| `processes/` | Verb cards for real movements (`serve-mode`, `rebuild-engine`, `run-quality-gate`, `publish-github`) |
| `effects/` | Change-impact index: what to open before editing X, plus external consumers pointing in |
| `_meta/` | Closed node schema and verification rules |

## Route

| Question | Go to |
|---|---|
| What breaks if I change file or mode X? | [effects/CONTEXT.md](effects/CONTEXT.md) |
| How is a noun shaped and what owns it? | [objects/CONTEXT.md](objects/CONTEXT.md) |
| How does an operational movement run step by step? | [processes/CONTEXT.md](processes/CONTEXT.md) |
| How do I walk or update this map? | [CONTEXT.md](CONTEXT.md) and [_meta/schema.md](_meta/schema.md) |
| Returning to the optimization pipeline | [../AGENTS.md](../AGENTS.md) |

## Name collisions (read before opening any card)

| Product / CLI Name | Actual Engine & Quant | Look-alike (Different Engine!) |
|---|---|---|
| `Track B` | `llama.cpp` (`custom-rtx5070ti @ 7157581`, GGUF) | `Track A` = `ExLlamaV3 @ 13dad37` + `TabbyAPI @ 8996f50` (EXL3) |
| `--mode fast` *(default)* | Track B `IQ3_XXS + DFlash2` (`96K`) | `--mode exl3-fast` = Track A `EXL3 3.00 + DFlash2` (`96K`) |
| `--mode max-iq` | Track B `IQ3_S-mtp4` (`64K`) | `--mode exl3-maxiq` = Track A `EXL3 3.45 + DFlash2` (`32K`) |
| `--mode long` | Track A `EXL3 3.00 + MTP` (`160K`) | `--mode llama-long` = Track B `IQ3_XXS-mtp4` (`160K`) |
| `--mode 256k` | Track A `EXL3 3.00` non-spec (`262K`) | `--mode llama-256k` = Track B `IQ2_S` non-spec (`262K`) |
| `qwen-serve` (shell cmd) | `~/.local/bin/qwen-serve` symlink | Points to repo `bin/qwen-serve` (same file) |
| `Web UI` vs `OpenAI API` | `http://127.0.0.1:8000/` (HTML chat UI) | `http://127.0.0.1:8000/v1` (API prefix only; 404 in browser) |
