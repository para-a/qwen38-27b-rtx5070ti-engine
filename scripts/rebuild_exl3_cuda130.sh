#!/usr/bin/env bash
# Rebuilds ExLlamaV3 C++/CUDA extension cleanly against CUDA 13.0 inside qwen38-engine
# (avoiding nvcc 13.2.78 sm_120 miscompilation), verifies extension kernels, and
# locally quantizes incoai/Qwen3.8-27B-DFlash2 (uncalibrated, 5 layers) to EXL3 4.0 bpw
# so zero Colab compute units are spent on the draft model.
set -euo pipefail

ROOT="/home/para/llm-engine"
VENV="$ROOT/box-home/venv"
EXL3="$ROOT/engines/exllamav3"
OUT_DFLASH="$ROOT/models/exl3/Qwen3.8-27B-DFlash2-EXL3-4.0bpw"

export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$VENV/bin:/usr/local/cuda-13.0/bin:$ROOT/box-home/.local/bin:$HOME/.local/bin:/usr/local/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=12

echo "=== 1. Rebuild ExLlamaV3 native extension with CUDA 13.0 ==="
nvcc --version
rm -rf "$EXL3/build" "$EXL3"/*.egg-info "$EXL3"/exllamav3_ext*.so
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV/bin/python" --no-cache --no-build-isolation --reinstall-package exllamav3 -e "$EXL3"
else
  "$VENV/bin/python" -m pip install --no-cache-dir --no-build-isolation --no-deps --force-reinstall -e "$EXL3"
fi

echo "=== 2. Verify ExLlamaV3 CUDA extension & Qwen3_5 / DFlash2 imports ==="
python -c "
import torch, exllamav3
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.architecture.qwen3_5 import Qwen3_5Config, Qwen3_5Model
from exllamav3.architecture.dflash2 import DFlash2Config, DFlash2Model
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'device:', torch.cuda.get_device_name(0))
print('HAS_DFLASH2:', getattr(ext, 'HAS_DFLASH2', False))
print('ExLlamaV3 + Qwen3_5 + DFlash2 OK!')
"

echo "=== 3. Quantize incoai/Qwen3.8-27B-DFlash2 -> EXL3 4.0 bpw locally ==="
mkdir -p "$ROOT/models/exl3"
if [ ! -f "$OUT_DFLASH/DONE.marker" ]; then
  TMP_IN="$ROOT/models/exl3/_tmp_dflash2_fp16"
  TMP_WORK="$ROOT/models/exl3/_tmp_dflash2_work"
  rm -rf "$TMP_WORK" "$OUT_DFLASH"
  python -c "
import os
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
from huggingface_hub import snapshot_download
snapshot_download('incoai/Qwen3.8-27B-DFlash2', local_dir='$TMP_IN', ignore_patterns=['assets/*', '*.png'])
"
  python "$EXL3/convert.py" -i "$TMP_IN" -w "$TMP_WORK" -o "$OUT_DFLASH" -b 4.0
  date -Iseconds > "$OUT_DFLASH/DONE.marker"
  rm -rf "$TMP_IN" "$TMP_WORK"
  ls -lh "$OUT_DFLASH"
else
  echo "Already quantized: $OUT_DFLASH"
fi
