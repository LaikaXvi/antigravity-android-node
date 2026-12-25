#pragma once

#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace agy {

class OpenClBackend {
public:
    OpenClBackend() = default;
    ~OpenClBackend();

    OpenClBackend(const OpenClBackend&) = delete;
    OpenClBackend& operator=(const OpenClBackend&) = delete;

    bool init(std::string& info_out);
    void shutdown();

    bool is_ready() const { return ready_; }
    const std::string& device_name() const { return device_name_; }

    // Upload a GGUF weight tensor (Q4_0 or Q8_0) to Adreno GPU memory
    bool upload_tensor(const TensorView* tv);
    bool has_tensor(const TensorView* tv) const;
    size_t uploaded_bytes() const { return uploaded_bytes_; }

    // GPU GEMV: y[0..rows) = W[rows, cols] * x[0..cols) (FP32 accumulation for Gemma-3 safety)
    bool matvec(const TensorView* tv, const float* x, float* y, int rows, int cols);

    // Fused non-blocking multi-projection GEMV dispatches (single x upload + single queue sync)
    bool matvec_dual(const TensorView* w1, const TensorView* w2,
                     const float* x, float* y1, float* y2, int rows, int cols);
    bool matvec_qkv(const TensorView* wq, const TensorView* wk, const TensorView* wv,
                    const float* x, float* q, int q_rows, float* k, float* v, int kv_rows, int cols);

    // Batched GPU GEMM for fast prompt prefill: Y[B, rows] = X[B, cols] * W^T
    bool matmul_batch(const TensorView* tv, const float* X, float* Y, int B, int rows, int cols);

    // Non-blocking async GPU dispatch for concurrent GPU + CPU co-execution
    bool start_matvec_async(const TensorView* tv, const float* x, int rows, int cols);
    bool finish_matvec_async(float* y, int rows);

private:
    void* lib_ = nullptr;
    void* ctx_ = nullptr;
    void* queue_ = nullptr;
    void* program_ = nullptr;
    void* k_q4_0_ = nullptr;
    void* k_q8_0_ = nullptr;
    void* k_q4_k_ = nullptr;
    void* k_q6_k_ = nullptr;
    void* k_q4_0_gemm_ = nullptr;
    void* k_q8_0_gemm_ = nullptr;
    void* k_q4_k_gemm_ = nullptr;
    void* k_q6_k_gemm_ = nullptr;
    void* k_tq2_0_ = nullptr;
    void* k_tq2_0_gemm_ = nullptr;
    void* x_buf_ = nullptr;
    void* y_buf_ = nullptr;
    void* y2_buf_ = nullptr;
    void* y3_buf_ = nullptr;
    size_t x_buf_bytes_ = 0;
    size_t y_buf_bytes_ = 0;
    size_t y2_buf_bytes_ = 0;
    size_t y3_buf_bytes_ = 0;

    bool ready_ = false;
    std::string device_name_;
    size_t uploaded_bytes_ = 0;
    std::unordered_map<const TensorView*, void*> buffers_;

    bool ensure_io_buffers(size_t x_bytes, size_t y_bytes);
    bool ensure_extra_y_buffers(size_t y2_bytes, size_t y3_bytes);
    void* select_gemv_kernel(GgmlType type, int cols, int& nb) const;
    bool enqueue_gemv(const TensorView* tv, void* y_mem, int rows, int cols);
};

} // namespace agy
