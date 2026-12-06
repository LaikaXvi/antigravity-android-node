#pragma once

#include "gguf.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace agy {

struct BlockQ8_0_F32 {
    float d;
    int8_t qs[32];
};

// Atomic work-stealing mutex+condvar thread pool: 0% idle CPU, handles big.LITTLE speeds cleanly
class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
    ~ThreadPool();

    int size() const { return n_threads_; }
    void parallel_for(int n_items, const std::function<void(int, int)>& fn);

private:
    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool stop_ = false;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_items_ = 0;
    int tile_size_ = 16;
    std::atomic<int> next_idx_{0};
};

float fp16_to_fp32(uint16_t h);
float bf16_to_fp32(uint16_t b);

void quantize_row_q8_0(const float* x, BlockQ8_0_F32* y, int k);
void dequantize_row(const TensorView& tv, int row, float* dst, int cols);

// Single-token zero-copy GEMV: y[0..rows) = W[rows, cols] * x[0..cols)
void matvec(ThreadPool& pool,
            const TensorView& W,
            const float* x,
            const BlockQ8_0_F32* x_q8,
            float* y,
            int rows,
            int cols);

// Batched GEMM for fast prompt prefill: reads W ONCE for all B tokens!
// X_f32: [B, cols], X_q8: [B, cols/32], Y: [B, rows]
void matmul_batch(ThreadPool& pool,
                  const TensorView& W,
                  const float* X_f32,
                  const BlockQ8_0_F32* X_q8,
                  float* Y,
                  int B,
                  int rows,
                  int cols);

void rms_norm(float* out, const float* x, const float* w, int n, float eps, bool add_one = false);
void apply_rope_neox(float* vec, int head_dim, float pos, float freq_base);
void compute_rope_cs(float* cos_out, float* sin_out, const float* inv_freq, int half_dim, float pos);
void apply_rope_neox_cs(float* vec, const float* cos_v, const float* sin_v, int head_dim);
void silu_mul(float* gate, const float* up, int n);
void geglu_mul(float* gate, const float* up, int n);
void softmax_inplace(float* x, int n);

// Fast NEON FP32 <-> Q8_0 KV-cache attention helpers (n_blocks * 32 elements)
float dot_f32_q8_0_blocks(const float* q, const BlockQ8_0_F32* k, int n_blocks);
void mad_f32_q8_0_blocks(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks);

} // namespace agy
