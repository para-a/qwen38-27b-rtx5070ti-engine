#!/usr/bin/env python3
"""Colab GPU quantization pipeline (compute-unit frugal!) for 0bserverx RVN Qwen3.8-27B.

What this script does on a Google AI Pro Colab A100 / H100 runtime:
1. Checks Drive free space & local disk free space before spending compute units.
2. Downloads 0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored (FP16 text-only, 13 shards)
   plus ONLY the single 3.39 GB shard `model-00018-of-00018.safetensors` from Qwen/Qwen3.8-27B
   containing all 15 native `mtp.*` tensors.
3. Grafts the 15 `mtp.*` tensors onto 0bserverx RVN FP16 (safe: RVN KL vs base is ~0.0085),
   updates `model.safetensors.index.json` and `config.json` (`mtp_num_hidden_layers: 1`).
4. Installs ExLlamaV3 from pinned commit and applies the 1-line `Qwen3_5Config` MTP registration
   fix so `Qwen3_5ForCausalLM` converts and preserves `mtp.*` cleanly.
5. Quantizes:
   - `incoai/Qwen3.8-27B-DFlash2` -> EXL3 4.0 bpw (~0.95 GB, takes ~2 min)
   - `0bserverx RVN (+MTP)` -> EXL3 3.00 bpw (~9.5 GB, targets full 262K native context on 14 GiB cap)
   - `0bserverx RVN (+MTP)` -> EXL3 3.45 bpw (~10.9 GB, targets 128K-192K max-IQ on 14 GiB cap)
   Using `-eb 8` on the 248K vocab embedding table (saves ~1.27 GB VRAM with near-zero PPL cost)
   and `-hb 6 -mb 4` for LM head and MTP head.
6. Copies each completed quant cleanly into Google Drive under `/content/drive/MyDrive/qwen38-27b-engine/`
   immediately after finishing so work is never lost if Colab disconnects.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


DRIVE_ROOT = Path("/content/drive/MyDrive/qwen38-27b-engine")
WORK_ROOT = Path("/content/qwen38_work")
EXL3_COMMIT = "8c593e4e5c88"


def run(cmd, cwd=None):
    print(f"\n>>> RUN: {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def check_space():
    for label, p in [("Local /content", Path("/content")), ("Google Drive", DRIVE_ROOT.parent)]:
        if p.exists():
            usage = shutil.disk_usage(p)
            print(f"[SPACE] {label}: {usage.free / 1e9:.1f} GB free / {usage.total / 1e9:.1f} GB total", flush=True)


def patch_exllamav3_qwen35_mtp(exl3_dir: Path):
    """Enable Qwen3_5MTPModel and auto-detect model.* vs model.language_model.* prefix for Qwen3_5ForCausalLM."""
    p = exl3_dir / "exllamav3" / "architecture" / "qwen3_5.py"
    txt = p.read_text()

    target_cfg = """class Qwen3_5Config(Qwen3_5VLBaseConfig):
    arch_string = "Qwen3_5ForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            None,
            Qwen3_5Model,
            None,
            **kwargs
        )"""
    replacement_cfg = """class Qwen3_5Config(Qwen3_5VLBaseConfig):
    arch_string = "Qwen3_5ForCausalLM"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            None,
            Qwen3_5Model,
            None,
            Qwen3_5MTPModel,
            **kwargs
        )"""
    if replacement_cfg not in txt:
        assert target_cfg in txt, "Could not locate Qwen3_5Config block in qwen3_5.py — check upstream diff!"
        txt = txt.replace(target_cfg, replacement_cfg, 1)
        print("[PATCH] Enabled Qwen3_5MTPModel for Qwen3_5ForCausalLM in exllamav3.", flush=True)
    else:
        print("[PATCH] Qwen3_5Config MTP already patched.", flush=True)

    target_model = """class Qwen3_5Model(Qwen3_5BaseModel):
    config_class = Qwen3_5Config

    def __init__(
        self,
        config: Qwen3_5Config,
        **kwargs
    ):
        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = False,
            **kwargs,
        )"""
    replacement_model = """class Qwen3_5Model(Qwen3_5BaseModel):
    config_class = Qwen3_5Config

    def __init__(
        self,
        config: Qwen3_5Config,
        **kwargs
    ):
        key_prefix = (
            "model.language_model"
            if config.stc.has_tensor("model.language_model.layers.0.input_layernorm.weight")
            else "model"
        )
        super().__init__(
            config = config,
            key_prefix = key_prefix,
            use_moe = False,
            **kwargs,
        )"""
    if replacement_model not in txt:
        assert target_model in txt, "Could not locate Qwen3_5Model block in qwen3_5.py — check upstream diff!"
        txt = txt.replace(target_model, replacement_model, 1)
        print("[PATCH] Enabled model.* vs model.language_model.* auto-prefix in Qwen3_5Model.", flush=True)
    else:
        print("[PATCH] Qwen3_5Model prefix already patched.", flush=True)

    p.write_text(txt)


def graft_mtp(rvn_dir: Path, mtp_shard_path: Path):
    """Extract the 15 mtp.* tensors from Qwen/Qwen3.8-27B shard 18 into rvn_dir and update index + config."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    mtp_out_name = "model-mtp-grafted.safetensors"
    mtp_out_path = rvn_dir / mtp_out_name
    idx_path = rvn_dir / "model.safetensors.index.json"
    cfg_path = rvn_dir / "config.json"

    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]

    if any(k.startswith("mtp.") for k in wm) and mtp_out_path.exists():
        print("[MTP] Already grafted into RVN checkpoint.", flush=True)
        return

    mtp_tensors = {}
    with safe_open(str(mtp_shard_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("mtp."):
                # Match 0bserverx float16/float32 convention (keep norms fp32, linears fp16)
                t = f.get_tensor(k)
                if "norm" in k:
                    t = t.float()
                else:
                    t = t.half()
                mtp_tensors[k] = t

    assert len(mtp_tensors) == 15, f"Expected 15 mtp.* tensors, found {len(mtp_tensors)}: {list(mtp_tensors.keys())}"
    save_file(mtp_tensors, str(mtp_out_path))
    for k in mtp_tensors:
        wm[k] = mtp_out_name
    idx["metadata"]["total_size"] = idx.get("metadata", {}).get("total_size", 0) + sum(
        t.numel() * t.element_size() for t in mtp_tensors.values()
    )
    idx_path.write_text(json.dumps(idx, indent=2))

    cfg = json.loads(cfg_path.read_text())
    cfg["mtp_num_hidden_layers"] = 1
    cfg["mtp_use_dedicated_embeddings"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"[MTP] Grafted {len(mtp_tensors)} tensors into {mtp_out_path.name} and enabled mtp_num_hidden_layers=1.", flush=True)


def quantize_one(exl3_dir: Path, in_dir: Path, work_dir: Path, out_dir: Path, drive_dest: Path, bits: float, extra_flags: str):
    if (drive_dest / "exl3_config.json").exists() or (drive_dest / "quantization_config.json").exists() or (drive_dest / "DONE.marker").exists():
        print(f"[SKIP] Already completed on Drive: {drive_dest}", flush=True)
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    resume_flag = "-r" if (work_dir / "ckpt" / "job.json").exists() else ""
    if resume_flag:
        cmd = f"python {exl3_dir}/convert.py -w {work_dir} -r"
    else:
        cmd = f"python {exl3_dir}/convert.py -i {in_dir} -w {work_dir} -o {out_dir} -b {bits} {extra_flags}"
    run(cmd)
    elapsed_min = (time.monotonic() - t0) / 60.0
    print(f"[DONE] Quantized {out_dir.name} in {elapsed_min:.1f} min. Copying to Google Drive...", flush=True)
    drive_dest.mkdir(parents=True, exist_ok=True)
    run(f"rsync -ah --info=progress2 {out_dir}/ {drive_dest}/")
    (drive_dest / "DONE.marker").write_text(f"completed_min={elapsed_min:.1f}\nbits={bits}\n")
    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    print(f"[SAVED] Safely stored on Drive: {drive_dest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitrates", type=str, default="3.00,3.45", help="Comma-separated EXL3 target bitrates for 0bserverx RVN")
    ap.add_argument("--embed-bits", type=int, default=8, help="Bitrate for 248K token embedding table (-eb)")
    ap.add_argument("--head-bits", type=float, default=6.0, help="Bitrate for LM head (-hb)")
    ap.add_argument("--mtp-bits", type=float, default=4.0, help="Bitrate for grafted MTP layer (-mb)")
    ap.add_argument("--skip-dflash2", action="store_true")
    args = ap.parse_args()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    check_space()

    # 1. Install pinned ExLlamaV3 (single-arch compile to save Colab compute units!)
    import torch
    major, minor = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["MAX_JOBS"] = str(min(12, os.cpu_count() or 8))
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    print(f"[ENV] GPU arch={major}.{minor}, MAX_JOBS={os.environ['MAX_JOBS']}", flush=True)

    exl3_dir = WORK_ROOT / "exllamav3"
    if not exl3_dir.exists():
        run(f"git clone https://github.com/turboderp-org/exllamav3 {exl3_dir}")
        run(f"git checkout {EXL3_COMMIT}", cwd=exl3_dir)
    patch_exllamav3_qwen35_mtp(exl3_dir)
    run("pip install -q huggingface_hub hf_transfer safetensors ninja pyyaml rich pydantic marisa_trie llguidance")
    run(f"pip install -q --no-build-isolation --no-deps -e {exl3_dir}")

    from huggingface_hub import hf_hub_download, snapshot_download

    # 2. Fast Job A: Quantize incoai/Qwen3.8-27B-DFlash2 to EXL3 4.0 bpw (~0.95 GB, ~2 min)
    if not args.skip_dflash2:
        dflash_in = WORK_ROOT / "dflash2_fp16"
        dflash_drive = DRIVE_ROOT / "Qwen3.8-27B-DFlash2-EXL3-4.0bpw"
        if not (dflash_drive / "DONE.marker").exists():
            snapshot_download(
                repo_id="incoai/Qwen3.8-27B-DFlash2",
                local_dir=str(dflash_in),
                ignore_patterns=["assets/*", "*.png"],
            )
            quantize_one(
                exl3_dir,
                dflash_in,
                WORK_ROOT / "work_dflash2",
                WORK_ROOT / "out_dflash2",
                dflash_drive,
                bits=4.0,
                extra_flags="-hb 6",
            )
            shutil.rmtree(dflash_in, ignore_errors=True)

    # 3. Download 0bserverx RVN FP16 (root text shards only — skip GSQ-3bit/!) + Qwen/Qwen3.8-27B shard 18 only
    rvn_in = WORK_ROOT / "rvn_fp16"
    print("\n>>> Downloading 0bserverx RVN FP16 text shards (excluding GSQ-3bit/ and evidence/)...", flush=True)
    snapshot_download(
        repo_id="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored",
        local_dir=str(rvn_in),
        ignore_patterns=["GSQ-3bit/*", "evidence/*", "reproduce/*"],
    )
    mtp_shard = Path(
        hf_hub_download(
            repo_id="Qwen/Qwen3.8-27B",
            filename="model-00018-of-00018.safetensors",
            local_dir=str(WORK_ROOT / "base_mtp_only"),
        )
    )
    graft_mtp(rvn_in, mtp_shard)
    shutil.rmtree(WORK_ROOT / "base_mtp_only", ignore_errors=True)
    shutil.rmtree(rvn_in / ".cache", ignore_errors=True)
    check_space()

    # 4. Quantize requested EXL3 bitrates
    extra = f"-hb {args.head_bits} -mb {args.mtp_bits} -eb {args.embed_bits}"
    for b_str in [x.strip() for x in args.bitrates.split(",") if x.strip()]:
        b = float(b_str)
        tag = f"0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-{b:.2f}bpw"
        quantize_one(
            exl3_dir,
            rvn_in,
            WORK_ROOT / f"work_{b:.2f}",
            WORK_ROOT / f"out_{b:.2f}",
            DRIVE_ROOT / tag,
            bits=b,
            extra_flags=extra,
        )

    print("\n=== ALL COLAB EXL3 QUANTIZATIONS COMPLETE & SAVED TO GOOGLE DRIVE ===", flush=True)


if __name__ == "__main__":
    main()
