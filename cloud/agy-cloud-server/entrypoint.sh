#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data/models /data/kv_cache
PORT="${PORT:-8767}"
CTX_SIZE="${CTX_SIZE:-4096}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 8)}"

if [ -n "${MODEL_PATH:-}" ] && [ -f "$MODEL_PATH" ]; then
  FINAL_MODEL="$MODEL_PATH"
else
  MODEL_NAME="$(basename "${MODEL_URL%%\?*}")"
  FINAL_MODEL="/data/models/$MODEL_NAME"
  if [ ! -f "$FINAL_MODEL" ]; then
    echo "[agy-cloud] Downloading $MODEL_NAME..."
    curl -L --fail --progress-bar -o "${FINAL_MODEL}.part" "$MODEL_URL"
    mv "${FINAL_MODEL}.part" "$FINAL_MODEL"
  fi
fi

if [ -z "${AGY_API_KEY:-}" ]; then
  AGY_API_KEY="$(openssl rand -hex 20)"
fi

HOST="0.0.0.0"
if [ "${CLOUDFLARE_TUNNEL:-1}" = "1" ] && [ -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]; then
  HOST="127.0.0.1"
fi

/usr/local/bin/agy-engine \
  --model "$FINAL_MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --ctx-size "$CTX_SIZE" \
  --threads "$THREADS" \
  --kv-dir /data/kv_cache \
  --api-key "$AGY_API_KEY" &
ENGINE_PID=$!

for i in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "================================================================"
echo "  agy-engine ready on port $PORT (threads=$THREADS, ctx=$CTX_SIZE)"
echo "  AGY_API_KEY=$AGY_API_KEY"
echo "================================================================"

if [ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]; then
  exec cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN"
elif [ "${CLOUDFLARE_TUNNEL:-1}" = "1" ]; then
  exec cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT"
else
  wait "$ENGINE_PID"
fi
