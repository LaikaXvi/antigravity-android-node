#!/usr/bin/env bash
set -euo pipefail

# One-command setup for running agy-engine at full cloud speed with a secure
# Bearer token and an instant HTTPS Cloudflare Tunnel for Android Node debugging.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/LaikaXvi/antigravity-android-node/main/cloud/agy-cloud-server/setup-cloud-engine.sh | bash
#
# Optional environment variables:
#   MODEL_URL   Direct GGUF download URL (default: Gemma 3 4B IT Q4_K_M)
#   MODEL_PATH  Path to an existing .gguf file on disk
#   CTX_SIZE    Context window size (default: 4096)
#   THREADS     CPU worker threads (default: nproc)
#   PORT        Local bind port (default: 8767)
#   AGY_API_KEY Bearer token (default: random 32-hex token)
#   NO_TUNNEL   Set to 1 to skip cloudflared and bind 0.0.0.0:$PORT directly

REPO_URL="${REPO_URL:-https://github.com/LaikaXvi/antigravity-android-node.git}"
WORK_DIR="${WORK_DIR:-$HOME/agy-cloud}"
PORT="${PORT:-8767}"
CTX_SIZE="${CTX_SIZE:-4096}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 8)}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf}"
NO_TUNNEL="${NO_TUNNEL:-0}"

echo "=== Antigravity Cloud Engine Setup ==="
echo "Work dir : $WORK_DIR"
echo "Threads  : $THREADS | Context: $CTX_SIZE | Port: $PORT"

if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  echo "[1/5] Installing build dependencies..."
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq build-essential cmake git curl ca-certificates openssl
fi

mkdir -p "$WORK_DIR/models" "$WORK_DIR/kv_cache" "$WORK_DIR/logs"

# Locate or clone repo
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/../../native/agy-engine/CMakeLists.txt" ]; then
  ENGINE_SRC="$(cd "$SCRIPT_DIR/../../native/agy-engine" && pwd)"
else
  if [ -d "$WORK_DIR/repo/.git" ]; then
    git -C "$WORK_DIR/repo" pull --ff-only || true
  else
    git clone --depth 1 "$REPO_URL" "$WORK_DIR/repo"
  fi
  ENGINE_SRC="$WORK_DIR/repo/native/agy-engine"
fi

echo "[2/5] Building agy-engine (-O3 -march=native)..."
cmake -S "$ENGINE_SRC" -B "$WORK_DIR/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$WORK_DIR/build" -j "$THREADS"
ENGINE_BIN="$WORK_DIR/build/agy-engine"

# Download or resolve GGUF model
if [ -n "${MODEL_PATH:-}" ] && [ -f "$MODEL_PATH" ]; then
  FINAL_MODEL="$MODEL_PATH"
else
  MODEL_NAME="$(basename "${MODEL_URL%%\?*}")"
  FINAL_MODEL="$WORK_DIR/models/$MODEL_NAME"
  if [ ! -f "$FINAL_MODEL" ]; then
    echo "[3/5] Downloading model ($MODEL_NAME)..."
    curl -L --fail --progress-bar -o "${FINAL_MODEL}.part" "$MODEL_URL"
    mv "${FINAL_MODEL}.part" "$FINAL_MODEL"
  else
    echo "[3/5] Using cached model: $FINAL_MODEL"
  fi
fi

# Generate or use Bearer token
if [ -z "${AGY_API_KEY:-}" ]; then
  AGY_API_KEY="$(openssl rand -hex 20 2>/dev/null || cat /proc/sys/kernel/random/uuid | tr -d '-')"
fi

BIND_HOST="127.0.0.1"
if [ "$NO_TUNNEL" = "1" ]; then
  BIND_HOST="0.0.0.0"
fi

# Stop any prior instance
pkill -f "$ENGINE_BIN" >/dev/null 2>&1 || true
pkill -f "cloudflared tunnel --url http://127.0.0.1:$PORT" >/dev/null 2>&1 || true

echo "[4/5] Starting agy-engine..."
nohup "$ENGINE_BIN" \
  --model "$FINAL_MODEL" \
  --host "$BIND_HOST" \
  --port "$PORT" \
  --ctx-size "$CTX_SIZE" \
  --threads "$THREADS" \
  --kv-dir "$WORK_DIR/kv_cache" \
  --api-key "$AGY_API_KEY" \
  >"$WORK_DIR/logs/agy-engine.log" 2>&1 &
ENGINE_PID=$!

# Wait for /health
for i in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$ENGINE_PID" >/dev/null 2>&1; then
    echo "ERROR: agy-engine exited early. Log:"
    tail -n 40 "$WORK_DIR/logs/agy-engine.log" || true
    exit 1
  fi
  sleep 1
done

PUBLIC_URL="http://$(hostname -I | awk '{print $1}'):$PORT"
if [ "$NO_TUNNEL" != "1" ]; then
  echo "[5/5] Starting Cloudflare HTTPS Tunnel..."
  if ! command -v cloudflared >/dev/null 2>&1; then
    ARCH="$(uname -m)"
    case "$ARCH" in
      x86_64|amd64) CF_ARCH="amd64" ;;
      aarch64|arm64) CF_ARCH="arm64" ;;
      *) CF_ARCH="amd64" ;;
    esac
    CF_BIN="$WORK_DIR/cloudflared"
    curl -fsSL -o "$CF_BIN" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$CF_ARCH"
    chmod +x "$CF_BIN"
  else
    CF_BIN="$(command -v cloudflared)"
  fi

  rm -f "$WORK_DIR/logs/cloudflared.log"
  nohup "$CF_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" \
    >"$WORK_DIR/logs/cloudflared.log" 2>&1 &

  for i in $(seq 1 30); do
    TUNNEL_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$WORK_DIR/logs/cloudflared.log" 2>/dev/null | head -n 1 || true)"
    if [ -n "$TUNNEL_URL" ]; then
      PUBLIC_URL="$TUNNEL_URL"
      break
    fi
    sleep 1
  done
fi

echo ""
echo "================================================================"
echo "  Antigravity Cloud agy-engine is RUNNING!"
echo "================================================================"
echo "  Remote Engine URL : $PUBLIC_URL"
echo "  API Key / Token   : $AGY_API_KEY"
echo "  Model             : $(basename "$FINAL_MODEL")"
echo "  Engine Log        : $WORK_DIR/logs/agy-engine.log"
echo "================================================================"
echo "  Paste the URL and Token into Android Node -> Settings ->"
echo "  Local GGUF Models -> Cloud Inference Server (Debug Mode)."
echo "================================================================"
