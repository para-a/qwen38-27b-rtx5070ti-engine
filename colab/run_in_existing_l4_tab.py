# Paste this entire cell into your ALREADY-OPEN Colab L4 tab and click Run.
# - Mounts Google Drive -> saves finished EXL3 model(s) to MyDrive/qwen38-27b-engine/
# - Uses L4 (sm_89) single-arch compile, skips DFlash2 (already quantized locally)
# - Streams live progress AND saves log to Drive, then auto-unassigns GPU when done!

BITRATES = "3.00"          # Change to "3.00,3.45" to quantize both while FP16 shards are cached
AUTO_UNASSIGN_ON_DONE = True  # Frees L4 automatically 60s after completion to protect Compute Units

import json, os, shutil, subprocess, sys, time
from pathlib import Path
from google.colab import drive, runtime

drive.mount("/content/drive")

DRIVE_ROOT = Path("/content/drive/MyDrive/qwen38-27b-engine")
WORK_ROOT = Path("/content/qwen38_work")
EXL3_COMMIT = "8c593e4e5c88"
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)
LOG_FILE = DRIVE_ROOT / "quant_l4.log"

def log(msg):
    print(msg, flush=True)
    with open(LOG_FILE, "a") as lf:
        lf.write(msg + "\n")

def run_live(cmd, cwd=None):
    log(f"\n>>> RUN: {cmd}")
    proc = subprocess.Popen(
        cmd, shell=True, cwd=cwd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    with open(LOG_FILE, "a") as lf:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {cmd}")

def check_space():
    for label, p in [("Local /content", Path("/content")), ("Google Drive", DRIVE_ROOT.parent)]:
        if p.exists():
            u = shutil.disk_usage(p)
            log(f"[SPACE] {label}: {u.free / 1e9:.1f} GB free / {u.total / 1e9:.1f} GB total")

def patch_exllamav3(exl3_dir: Path):
    p = exl3_dir / "exllamav3" / "architecture" / "qwen3_5.py"
    txt = p.read_text()

    t1 = """class Qwen3_5Config(Qwen3_5VLBaseConfig):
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
    r1 = """class Qwen3_5Config(Qwen3_5VLBaseConfig):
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
    if r1 not in txt:
        assert t1 in txt, "Could not locate Qwen3_5Config block in qwen3_5.py"
        txt = txt.replace(t1, r1, 1)
        log("[PATCH] Enabled Qwen3_5MTPModel for Qwen3_5ForCausalLM.")

    t2 = """class Qwen3_5Model(Qwen3_5BaseModel):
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
    r2 = """class Qwen3_5Model(Qwen3_5BaseModel):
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
    if r2 not in txt:
        assert t2 in txt, "Could not locate Qwen3_5Model block in qwen3_5.py"
        txt = txt.replace(t2, r2, 1)
        log("[PATCH] Enabled model.* vs model.language_model.* auto-prefix.")
    p.write_text(txt)

def graft_mtp(rvn_dir: Path, mtp_shard: Path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    mtp_out_name = "model-mtp-grafted.safetensors"
    mtp_out_path = rvn_dir / mtp_out_name
    idx_path = rvn_dir / "model.safetensors.index.json"
    cfg_path = rvn_dir / "config.json"

    idx = json.loads(idx_path.read_text())
    wm = idx["weight_map"]
    if any(k.startswith("mtp.") for k in wm) and mtp_out_path.exists():
        log("[MTP] Already grafted into RVN checkpoint.")
        return

    mtp_tensors = {}
    with safe_open(str(mtp_shard), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("mtp."):
                t = f.get_tensor(k)
                mtp_tensors[k] = t.float() if "norm" in k else t.half()
    assert len(mtp_tensors) == 15, f"Expected 15 mtp.* tensors, found {len(mtp_tensors)}"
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
    log(f"[MTP] Grafted 15 mtp.* tensors into {mtp_out_name} and enabled mtp_num_hidden_layers=1.")

ok = False
try:
    import torch
    assert torch.cuda.is_available(), "No GPU attached!"
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    log(f"[GPU] {gpu_name} (sm_{major}{minor}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")
    check_space()

    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ["MAX_JOBS"] = str(min(12, os.cpu_count() or 8))
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    exl3_dir = WORK_ROOT / "exllamav3"
    if not exl3_dir.exists():
        run_live(f"git clone https://github.com/turboderp-org/exllamav3 {exl3_dir}")
        run_live(f"git checkout {EXL3_COMMIT}", cwd=exl3_dir)
    patch_exllamav3(exl3_dir)
    run_live("pip install -q huggingface_hub hf_transfer safetensors ninja pyyaml rich pydantic marisa_trie llguidance")
    run_live(f"pip install -q --no-build-isolation --no-deps -e {exl3_dir}")

    from huggingface_hub import hf_hub_download, snapshot_download

    rvn_in = WORK_ROOT / "rvn_fp16"
    log("\n>>> Downloading 0bserverx RVN FP16 text shards (skipping GSQ-3bit/ and evidence/)...")
    snapshot_download(
        repo_id="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored",
        local_dir=str(rvn_in),
        ignore_patterns=["GSQ-3bit/*", "evidence/*", "reproduce/*"],
    )
    mtp_shard = Path(hf_hub_download(
        repo_id="Qwen/Qwen3.8-27B",
        filename="model-00018-of-00018.safetensors",
        local_dir=str(WORK_ROOT / "base_mtp_only"),
    ))
    graft_mtp(rvn_in, mtp_shard)
    shutil.rmtree(WORK_ROOT / "base_mtp_only", ignore_errors=True)
    shutil.rmtree(rvn_in / ".cache", ignore_errors=True)
    check_space()

    for b_str in [x.strip() for x in BITRATES.split(",") if x.strip()]:
        b = float(b_str)
        tag = f"0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-{b:.2f}bpw"
        drive_dest = DRIVE_ROOT / tag
        if (drive_dest / "DONE.marker").exists():
            log(f"[SKIP] Already completed on Drive: {drive_dest}")
            continue
        work_dir = WORK_ROOT / f"work_{b:.2f}"
        out_dir = WORK_ROOT / f"out_{b:.2f}"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        if (work_dir / "ckpt" / "job.json").exists():
            cmd = f"python3 {exl3_dir}/convert.py -w {work_dir} -r"
        else:
            cmd = f"python3 {exl3_dir}/convert.py -i {rvn_in} -w {work_dir} -o {out_dir} -b {b} -hb 6 -mb 4 -eb 8"
        run_live(cmd)
        elapsed_min = (time.monotonic() - t0) / 60.0
        log(f"[DONE] Quantized {tag} in {elapsed_min:.1f} min. Copying to Google Drive...")
        drive_dest.mkdir(parents=True, exist_ok=True)
        run_live(f"rsync -ah --info=progress2 {out_dir}/ {drive_dest}/")
        (drive_dest / "DONE.marker").write_text(f"completed_min={elapsed_min:.1f}\nbits={b}\ngpu={gpu_name}\n")
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        log(f"[SAVED] Safely stored on Google Drive: {drive_dest}")

    ok = True
    log("\n=== ALL EXL3 QUANTIZATIONS COMPLETE & SAVED TO GOOGLE DRIVE ===")
finally:
    if AUTO_UNASSIGN_ON_DONE:
        log(f"\n[WATCHDOG] ok={ok}. Auto-unassigning L4 runtime in 60s to protect Compute Units...")
        time.sleep(60)
        runtime.unassign()
