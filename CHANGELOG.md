# Changelog

All notable changes to **Antigravity Android Node** and the custom **`agy-engine`** runtime are documented here.

---

## [v2.0.0-agy-engine.1] — `agy-engine` Phase 1 (Custom Mobile Inference Engine)

### Added
- **Custom C++20 Inference Engine (`native/agy-engine` → `libagy_engine.so`)** built from scratch specifically for Snapdragon Android nodes:
  - **Zero-Copy `mmap` GGUF v2/v3 Reader (`src/gguf.cpp`):** Maps `Q4_0`, `Q8_0`, `Q6_K`, `Q4_K`, `F16`, `BF16`, and `F32` tensors directly from UFS flash with **zero anonymous heap repacking** to prevent Android `lmkd` OOM kills on 6–8 GB devices.
  - **ARMv8.2-A NEON `sdot` + `fp16` GEMV Kernels (`src/kernels.cpp`):** Hand-written `vdotq_s32` dot-product kernels with persistent multi-threaded dispatch and pure FP32 accumulators.
  - **Unified Qwen3 / Llama-3 & Gemma-3 Transformer Core (`src/model.cpp`):**
    - Full **Gemma-3** efficiency & accuracy preserved: `sqrt(d_model)` embedding scaling, pre+post attention/FFN RMSNorms, per-head Q/K RMSNorm, dual RoPE (`theta_local` 10k / `theta_global` 1M every 6th layer), sliding-window attention, GeGLU, and FP32 accumulation (zero FP16 overflow / gibberish).
    - Full **Qwen3 / Qwen2 / Llama-3** support: GQA, per-head Q/K RMSNorm, RoPE, SwiGLU.
    - **Quantized Q8_0 KV Cache** (FP32 scales, 4x smaller than FP32) with automatic **prefix KV-cache reuse** across turns.
  - **Native GGUF BPE + SentencePiece Tokenizer (`src/tokenizer.cpp`):** Zero-Jinja native ChatML (`<|im_start|>`) and Gemma (`<start_of_turn>`) prompt formatting.
  - **Lean POSIX HTTP/SSE Server (`src/main.cpp`):** Direct `/health` (with live `tok_per_sec`) and streaming `/v1/chat/completions`, plus `--cpu-mask` performance-core affinity pinning.
- **Inference Engine Selector in Settings:** Toggle between **`agy-engine (Custom)`** (default) and **`llama.cpp`** in **Settings → Host This Node → Local GGUF Engine** with automatic fallback.
- **Versioned Release Pipeline:** Independent `2.0.0-agy-engine.1+<build>` versioning (`versionCode = 20000 + run`) and dedicated versioned GitHub Releases alongside rolling `latest`.

### Planned Roadmap
- **Phase 2 (`v2.0.0-agy-engine.2` — Target: 20 tok/s):**
  - Hybrid **Adreno OpenCL GPU + ARMv8.2 NEON** zero-copy layer offloading (`cl_qcom_ext_host_ptr`) inside `agy-engine`.
  - Logit-level **Tool-Calling Finite State Machine (FSM)** guaranteeing valid `<tool_call>` JSON without prose hallucinations.
- **Phase 3 (`v2.0.0-agy-engine.3`):**
  - Zero-transfer 2-phone local-shard layer streaming over raw TCP (both phones keep weights on UFS flash, exchanging only ~8 KB hidden-state tensors per token).

---

## [v1.x] — Baseline Android Node & `llama.cpp` Integration
- Native ARM64 Android Node hosting Google's official `agy` CLI + Cloudflare Tunnel + Firebase Auth/Firestore sync + Group Chat + `llama.cpp` Adreno OpenCL / KleidiAI / RPC cluster support.
