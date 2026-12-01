#!/usr/bin/env bash
# Compiles Track A (ExLlamaV3 custom-rtx5070ti + TabbyAPI + flash-linear-attention)
# and Track B (llama.cpp custom-rtx5070ti with Blackwell sm_120 + Zen 5 native flags)
# strictly inside the frozen `qwen38-engine` Distrobox container.
set -euo pipefail

ROOT="/home/para/llm-engine"
BOX_NAME="qwen38-engine"

distrobox enter "$BOX_NAME" -- bash -euo pipefail -c '
  export ROOT="/home/para/llm-engine"
  export CUDA_HOME="/usr/local/cuda-13.0"
  export PATH="$HOME/.local/bin:/usr/local/cuda-13.0/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
  export TORCH_CUDA_ARCH_LIST="12.0"
  export MAX_JOBS=12
  source "$ROOT/box-home/venv/bin/activate"

  echo "=== [1/3] Installing TabbyAPI + flash-linear-attention + Triton deps ==="
  uv pip install "fastapi-slim>=0.115" "pydantic>=2.11,<3" ruamel.yaml rich "uvicorn>=0.28.1" \
    "jinja2>=3.1.0" loguru "sse-starlette>=2.2.0" packaging "tokenizers>=0.21.0" numpy \
    aiofiles aiohttp async_lru huggingface_hub psutil "httptools>=0.5.0" pillow requests \
    uvloop triton "flash-linear-attention>=0.5.0"

  echo "=== [2/3] Building ExLlamaV3 (custom-rtx5070ti, sm_120) from source ==="
  cd "$ROOT/engines/exllamav3"
  uv pip install --no-build-isolation --no-deps -e .
  python -c "import exllamav3, fla; print(\"ExLlamaV3:\", exllamav3.__file__, \"FLA:\", fla.__version__)"

  echo "=== [3/3] Building llama.cpp (custom-rtx5070ti, CUDA sm_120 + Zen 5) ==="
  cd "$ROOT/engines/llama.cpp"
  cmake -B build -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="120" \
    -DGGML_CUDA_FA_ALL_QUANTS=ON \
    -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target llama-server llama-cli llama-bench llama-perplexity -j 12
  ./build/bin/llama-server --version
  echo "=== ALL_ENGINES_BUILT_OK ==="
'
