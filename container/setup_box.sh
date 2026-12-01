#!/usr/bin/env bash
# Creates and provisions the frozen, paru-Syu-immune `qwen38-engine` Distrobox container
# backed by rootless Podman + NVIDIA CDI, with isolated home at /home/para/llm-engine/box-home.
set -euo pipefail

ROOT="/home/para/llm-engine"
BOX_NAME="qwen38-engine"
IMAGE="localhost/qwen38-cuda132-ubuntu2404:pinned"

echo "=== [1/4] Verifying host Podman, Distrobox, and NVIDIA CDI ==="
command -v podman >/dev/null || { echo "ERROR: podman not installed"; exit 1; }
command -v distrobox >/dev/null || { echo "ERROR: distrobox not installed"; exit 1; }
command -v nvidia-ctk >/dev/null || { echo "ERROR: nvidia-container-toolkit not installed"; exit 1; }
nvidia-ctk cdi list | grep -q "nvidia.com/gpu=all" || {
  echo "ERROR: nvidia.com/gpu=all not found in CDI. Run: sudo systemctl enable --now nvidia-cdi-refresh.path"
  exit 1
}

echo "=== [2/4] Building pinned Ubuntu 24.04 + CUDA 13.2 base image ==="
podman build -t "$IMAGE" -f "$ROOT/container/Containerfile" "$ROOT/container"

echo "=== [3/4] Creating isolated Distrobox container ($BOX_NAME) ==="
if ! podman container exists "$BOX_NAME" 2>/dev/null; then
  distrobox create \
    --name "$BOX_NAME" \
    --image "$IMAGE" \
    --home "$ROOT/box-home" \
    --yes \
    --additional-flags "--device nvidia.com/gpu=all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --volume $ROOT:$ROOT:rw"
fi

echo "=== [4/4] Provisioning frozen uv Python 3.12 + PyTorch cu132 (sm_120) inside $BOX_NAME ==="
distrobox enter "$BOX_NAME" -- bash -euo pipefail -c '
  export ROOT="/home/para/llm-engine"
  export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  uv python install 3.12
  if [ ! -d "$ROOT/box-home/venv" ]; then
    uv venv --python 3.12 "$ROOT/box-home/venv"
  fi
  source "$ROOT/box-home/venv/bin/activate"
  uv pip install --upgrade pip wheel setuptools ninja packaging
  uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu132
  uv pip install huggingface_hub hf_transfer safetensors transformers tokenizers pyyaml rich pydantic marisa_trie pillow llguidance gdown
  python -c "import torch; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), \"PyTorch:\", torch.__version__, \"CUDA:\", torch.version.cuda)"
'
echo "=== DONE: Frozen container $BOX_NAME ready! ==="
