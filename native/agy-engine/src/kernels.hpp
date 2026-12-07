#pragma once

#include "gguf.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace agy {

struct BlockQ8_0_F32 {
    float d;
    int8_t qs[32];
};

struct BlockQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

// Lock-free spin-then-park work-stealing thread pool with 1:1 per-core affinity pinning
class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();

    int size() const { return n_threads_; }
    const std::vector<int>& pinned_cores() const { return pinned_cores_; }

    template <typename Fn>
    void parallel_for(int n_items, const Fn& fn) {
        if (n_items <= 0) return;
        if (n_threads_ <= 1 || n_items < 4) {
            fn(0, n_items);
            return;
        }
        run_parallel(n_items, &fn, [](const void* ctx, int a, int b) {
            (*static_cast<const Fn*>(ctx))(a, b);
        });
    }

private:
    using TaskFn = void (*)(const void*, int, int);
    void run_parallel(int n_items, const void* ctx, TaskFn fn);

    int n_threads_ = 1;
    std::vector<int> pinned_cores_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> active_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> main_waiting_{false};
    std::atomic<bool> stop_{false};
    TaskFn cur_fn_ = nullptr;
    const void* cur_ctx_ = nullptr;
    int cur_items_ = 0;
    int tile_size_ = 16;
    std::atomic<int> next_idx_{0};
};

inline float fp16_to_fp32(uint16_t h) {
#if defined(AGY_ARM64_NEON) || defined(__aarch64__)
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(fh));
    return static_cast<float>(fh);
#else
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

float bf16_to_fp32(uint16_t b);

void quantize_row_q8_0(const float* x, BlockQ8_0_F32* y, int k);
void quantize_row_q8_k(const float* x, BlockQ8_K* y, int k);
void dequantize_row(const TensorView& tv, int row, float* dst, int cols);

// Single-token zero-copy GEMV: y[0..rows) = W[rows, cols] * x[0..cols)
void matvec(ThreadPool& pool,
            const TensorView& W,
            const float* x,
            const BlockQ8_0_F32* x_q8,
            const BlockQ8_K* x_q8k,
            float* y,
            int rows,
            int cols);

// Fused Gate+Up dual GEMV: single work-stealing barrier sharing quantized input
void matvec_dual(ThreadPool& pool,
                 const TensorView& W1,
                 const TensorView& W2,
                 const float* x,
                 const BlockQ8_0_F32* x_q8,
                 const BlockQ8_K* x_q8k,
                 float* y1,
                 float* y2,
                 int rows1,
                 int rows2,
                 int cols);

// Fused Q+K+V triple GEMV: single work-stealing barrier sharing quantized input
void matvec_qkv(ThreadPool& pool,
                const TensorView& Wq,
                const TensorView& Wk,
                const TensorView& Wv,
                const float* x,
                const BlockQ8_0_F32* x_q8,
                const BlockQ8_K* x_q8k,
                float* yq,
                int rows_q,
                float* yk,
                float* yv,
                int rows_kv,
                int cols);

// Batched GEMM for fast prompt prefill / speculative verification: reads W ONCE for all B tokens!
// X_f32: [B, cols], X_q8: [B, cols/32], X_q8k: [B, cols/256], Y: [B, rows]
void matmul_batch(ThreadPool& pool,
                  const TensorView& W,
                  const float* X_f32,
                  const BlockQ8_0_F32* X_q8,
                  const BlockQ8_K* X_q8k,
                  float* Y,
                  int B,
                  int rows,
                  int cols);

void add_inplace(float* dst, const float* src, int n);
void scale_inplace(float* dst, float scale, int n);

void rms_norm(float* out, const float* x, const float* w, int n, float eps, bool add_one = false);
void apply_rope_neox(float* vec, int head_dim, float pos, float freq_base);
void compute_rope_cs(float* cos_out, float* sin_out, const float* inv_freq, int half_dim, float pos);
void apply_rope_neox_cs(float* vec, const float* cos_v, const float* sin_v, int head_dim);
void silu_mul(float* gate, const float* up, int n);
void geglu_mul(float* gate, const float* up, int n);
void ffn_act_quant_q8_k(ThreadPool& pool, float* gate, const float* up, BlockQ8_K* out_q8k, int n, bool use_geglu);
void softmax_inplace(float* x, int n);

// Fast NEON FP32 / Q8_0 <-> Q8_0 KV-cache attention helpers (n_blocks * 32 elements)
float dot_f32_q8_0_blocks(const float* q, const BlockQ8_0_F32* k, int n_blocks);
float dot_q8_0_q8_0_blocks(const BlockQ8_0_F32* q, const BlockQ8_0_F32* k, int n_blocks);
void mad_f32_q8_0_blocks(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks);

} // namespace agy
