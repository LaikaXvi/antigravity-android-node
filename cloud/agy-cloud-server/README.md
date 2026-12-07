# Antigravity Cloud Inference Server (`agy-engine`)

Run `agy-engine` at full speed on any Linux / Cloud VM while keeping all harness logic (`ConversationalHarness`, tool execution, `agy_mode`, `assistant_prefill`, KV rollback, and `agy_status` telemetry) running live on your Android Node.

## Option 1 — 1-Command Setup on Any Linux / Cloud VM

SSH into any Ubuntu/Debian VM (GCE, Hetzner, AWS, Lambda, RunPod, etc.) and run:

```bash
curl -fsSL https://raw.githubusercontent.com/LaikaXvi/antigravity-android-node/main/cloud/agy-cloud-server/setup-cloud-engine.sh | bash
```

It automatically:
1. Builds `agy-engine` natively (`-O3 -march=native`) across all vCPUs (`$(nproc)`).
2. Downloads Gemma 3 4B IT Q4_K_M (or your custom `MODEL_URL` / `MODEL_PATH`).
3. Generates a secure `AGY_API_KEY` Bearer token.
4. Starts `agy-engine` + an HTTPS Cloudflare Tunnel (`https://*.trycloudflare.com`) and prints the URL and Token to paste into Android Node.

## Option 2 — Docker Container

From the repository root:

```bash
docker build -f cloud/agy-cloud-server/Dockerfile -t agy-cloud-engine .
docker run --rm -p 8767:8767 -v agy_models:/data/models agy-cloud-engine
```

Environment variables:
- `MODEL_URL`: Custom `.gguf` download URL
- `MODEL_PATH`: Existing `.gguf` inside `/data/models`
- `CTX_SIZE`: Context window (default `4096`)
- `THREADS`: Worker threads (default `$(nproc)`)
- `AGY_API_KEY`: Fixed Bearer token (auto-generated if omitted)
- `CLOUDFLARE_TUNNEL`: `1` (default) for instant HTTPS quick tunnel, `0` to expose port `8767` directly

## Connect Android Node

1. Open the Android Node web/app UI -> **Settings** -> **Local GGUF Models**.
2. Expand **Cloud Inference Server (Debug Mode)**.
3. Paste the **Remote Engine URL** (`https://...trycloudflare.com`) and **API Key / Token**, then tap **Connect Cloud Engine**.
4. Select `Cloud Engine · ...` from the model picker (or any `gguf:` model) and chat normally — your phone's harness and tools execute on-device while token generation runs on the cloud server.
