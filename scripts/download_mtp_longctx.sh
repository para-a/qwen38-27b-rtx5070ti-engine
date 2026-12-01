#!/usr/bin/env bash
# Downloads 0bserverx GSQ-RCO -mtp twins sized for 160K-256K context inside RTX 5070 Ti 14.0 GiB cap
# into Btrfs NOCOW /home/para/llm-engine/models/gguf/ (zero Colab needed!).
set -euo pipefail
DEST="/home/para/llm-engine/models/gguf"
BASE="https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-GSQ-RCO-GGUF/resolve/main"
mkdir -p "$DEST"

for f in \
  "RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ3_XXS-mtp.gguf" \
  "RVN-Qwen3.8-27B-Heretic-GSQ-RCO-IQ2_S-mtp.gguf"; do
  out="$DEST/$f"
  echo ">>> Downloading $f -> $out"
  curl --http1.1 -L -C - --retry 5 --retry-delay 5 -o "$out" "$BASE/$f"
  ls -lh "$out"
done
