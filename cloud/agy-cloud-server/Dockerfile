FROM ubuntu:24.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY native/agy-engine /src/native/agy-engine

RUN cmake -S /src/native/agy-engine -B /build -DCMAKE_BUILD_TYPE=Release -DAGY_PORTABLE=ON \
    && cmake --build /build -j "$(nproc)"

FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl openssl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

ARG TARGETARCH
RUN CF_ARCH="${TARGETARCH:-amd64}" && \
    curl -fsSL -o /usr/local/bin/cloudflared \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}" && \
    chmod +x /usr/local/bin/cloudflared

COPY --from=builder /build/agy-engine /usr/local/bin/agy-engine
COPY cloud/agy-cloud-server/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENV PORT=8767 \
    CTX_SIZE=4096 \
    MODEL_URL="https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf" \
    CLOUDFLARE_TUNNEL=1

VOLUME ["/data/models", "/data/kv_cache"]
EXPOSE 8767

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
