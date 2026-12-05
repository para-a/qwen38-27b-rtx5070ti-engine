#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/para/llm-engine"
CFG="${1:?tabby yaml config required}"
MODEL="${2:-0bserverx-Qwen3.8-27B-RVN-MTP-EXL3-3.00bpw}"

echo "=== Launching TabbyAPI: $CFG ==="
t0=$(date +%s)
bash "$ROOT/scripts/launch_tabby.sh" "$CFG"

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models | grep -q '"id"'; then
    t1=$(date +%s)
    echo "HEALTHY after $((t1 - t0))s!"
    break
  fi
  if [ "$i" -gt 8 ] && [ -f "$ROOT/logs/inner.pid" ]; then
    ipid=$(cat "$ROOT/logs/inner.pid" || true)
    if [ -n "$ipid" ] && ! podman exec qwen38-engine kill -0 "$ipid" 2>/dev/null; then
      echo "TabbyAPI exited early after ${i}s! Log tail:"
      tail -n 45 "$ROOT/logs/tabby-server.log"
      exit 1
    fi
  fi
  if [ "$i" -eq 120 ]; then
    echo "TIMEOUT waiting for TabbyAPI! Log tail:"
    tail -n 60 "$ROOT/logs/tabby-server.log"
    exit 1
  fi
  sleep 1
done

echo "=== /v1/models ==="
curl -sf http://127.0.0.1:8000/v1/models
echo ""
echo "=== GPU & MEM ==="
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo "=== SMOKE REQUESTS (OFF + ON + PYTHON SPEED) ==="
python3 - "$MODEL" <<'PY'
import json, sys, time, urllib.request
model = sys.argv[1]
def call(prompt, think, max_tokens=256):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    dt = time.monotonic() - t0
    u = data.get("usage", {})
    toks = u.get("completion_tokens", 0)
    msg = data["choices"][0]["message"]
    print(f"[think={think}] {toks} tok in {dt:.2f}s ({toks/dt:.1f} tok/s) | content={repr((msg.get('content') or '')[:100])} | reasoning_len={len(msg.get('reasoning_content') or '')}")

call("Reply with the exact word: PONG", False, 32)
call("What is 17 * 23? Answer with the number.", True, 512)
call("Write a clean Python function to compute the longest increasing subsequence in O(n log n) time, including a short docstring and example usage.", False, 256)
PY
echo "=== GPU AFTER SMOKE ==="
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,power.draw --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo "=== TABBY LOG TAIL ==="
tail -n 40 "$ROOT/logs/tabby-server.log"
