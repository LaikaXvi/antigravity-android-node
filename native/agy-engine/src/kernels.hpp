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

// Persistent thread pool to avoid pthread creation overhead per matvec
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
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_items_ = 0;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool stop_ = false;
};

// Scalar FP16 / BF16 conversions
float fp16_to_fp32(uint16_t h);
float bf16_to_fp32(uint16_t b);

// Quantize FP32 activation vector into Q8_0 blocks (for fast sdot GEMV)
void quantize_row_q8_0(const float* x, BlockQ8_0_F32* y, int k);

// Dequantize a single row of any supported GGUF tensor into FP32 (for embeddings / norms)
void dequantize_row(const TensorView& tv, int row, float* dst, int cols);

// Multi-threaded zero-copy GEMV: y[0..rows) = W[rows, cols] * x[0..cols)
void matvec(ThreadPool& pool,
            const TensorView& W,
            const float* x,
            const BlockQ8_0_F32* x_q8,
            float* y,
            int rows,
            int cols);

// Elementwise / transformer ops (pure FP32 accumulation for Gemma-3 stability)
void rms_norm(float* out, const float* x, const float* w, int n, float eps, bool add_one = false);
void apply_rope_neox(float* vec, int head_dim, int pos, float freq_base);
void silu_mul(float* gate, const float* up, int n);
void geglu_mul(float* gate, const float* up, int n);
void softmax_inplace(float* x, int n);

} // namespace agy
