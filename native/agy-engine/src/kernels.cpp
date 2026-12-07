#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(AGY_ARM64_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AGY_USE_NEON 1
#endif

namespace agy {

namespace {

inline void cpu_relax() {
#if defined(AGY_USE_NEON)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

} // namespace

ThreadPool::ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    if (n_threads_ <= 1) return;
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int tid = 1; tid < n_threads_; ++tid) {
        workers_.emplace_back([this]() {
            constexpr int kSpinIters = 16000;
            uint64_t my_gen = 0;
            for (;;) {
                if (stop_.load(std::memory_order_relaxed)) return;
                uint64_t g = gen_.load(std::memory_order_acquire);
                if (g == my_gen) {
                    for (int spin = 0; spin < kSpinIters; ++spin) {
                        cpu_relax();
                        g = gen_.load(std::memory_order_acquire);
                        if (g != my_gen || stop_.load(std::memory_order_relaxed)) break;
                    }
                    if (stop_.load(std::memory_order_relaxed)) return;
                    if (g == my_gen) {
                        std::unique_lock<std::mutex> lk(mu_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cv_start_.wait(lk, [&]() {
                            return stop_.load(std::memory_order_relaxed) ||
                                   gen_.load(std::memory_order_seq_cst) != my_gen;
                        });
                        sleeping_.fetch_sub(1, std::memory_order_relaxed);
                        if (stop_.load(std::memory_order_relaxed)) return;
                        g = gen_.load(std::memory_order_acquire);
                    }
                }
                if (stop_.load(std::memory_order_relaxed)) return;
                my_gen = g;
                const TaskFn fn = cur_fn_;
                const void* ctx = cur_ctx_;
                const int items = cur_items_;
                const int tile = tile_size_;

                while (true) {
                    const int start = next_idx_.fetch_add(tile, std::memory_order_relaxed);
                    if (start >= items) break;
                    const int end = std::min(items, start + tile);
                    if (fn) fn(ctx, start, end);
                }

                if (active_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                    if (main_waiting_.load(std::memory_order_seq_cst)) {
                        std::lock_guard<std::mutex> lk(mu_);
                        cv_done_.notify_one();
                    }
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_start_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::run_parallel(int n_items, const void* ctx, TaskFn fn) {
    int tile = 4;
    if (n_items < 64) {
        tile = std::max(1, n_items / (n_threads_ * 2));
    } else {
        const int raw_tile = std::max(64, n_items / (n_threads_ * 4));
        tile = (raw_tile + 3) & ~3;
    }

    cur_fn_ = fn;
    cur_ctx_ = ctx;
    cur_items_ = n_items;
    tile_size_ = tile;
    next_idx_.store(0, std::memory_order_relaxed);
    active_.store(n_threads_ - 1, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_seq_cst);

    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_start_.notify_all();
    }

    while (true) {
        const int start = next_idx_.fetch_add(tile, std::memory_order_relaxed);
        if (start >= n_items) break;
        const int end = std::min(n_items, start + tile);
        fn(ctx, start, end);
    }

    constexpr int kWaitSpin = 16000;
    for (int spin = 0; spin < kWaitSpin; ++spin) {
        if (active_.load(std::memory_order_acquire) == 0) return;
        cpu_relax();
    }
    if (active_.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(mu_);
        main_waiting_.store(true, std::memory_order_seq_cst);
        cv_done_.wait(lk, [&]() { return active_.load(std::memory_order_seq_cst) == 0; });
        main_waiting_.store(false, std::memory_order_relaxed);
    }
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void quantize_row_q8_0(const float* x, BlockQ8_0_F32* y, int k) {
    const int nb = k / 32;
#if defined(AGY_USE_NEON)
    const float32x4_t vmin = vdupq_n_f32(-127.0f);
    const float32x4_t vmax_val = vdupq_n_f32(127.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 32;
        float32x4_t vmaxv = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 8) {
            const float32x4_t a0 = vabsq_f32(vld1q_f32(src + j));
            const float32x4_t a1 = vabsq_f32(vld1q_f32(src + j + 4));
            vmaxv = vmaxq_f32(vmaxv, vmaxq_f32(a0, a1));
        }
        const float amax = vmaxvq_f32(vmaxv);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = d;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 32; j += 16) {
            const int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 0), vid))));
            const int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 4), vid))));
            const int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 8), vid))));
            const int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 12), vid))));
            const int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            const int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(y[i].qs + j, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
        }
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = d;
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrintf(src[j] * id));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = static_cast<int8_t>(v);
        }
    }
#endif
}

namespace {

inline float dot_q4_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b  = vdupq_n_s8(8);
    float32x4_t vfsum = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8_t* b0 = w_row + i * 18;
        __builtin_prefetch(b0 + 36, 0, 0);
        const uint8_t* b1 = b0 + 18;
        uint16_t dh0, dh1;
        std::memcpy(&dh0, b0, 2);
        std::memcpy(&dh1, b1, 2);

        const uint8x16_t r0 = vld1q_u8(b0 + 2);
        const uint8x16_t r1 = vld1q_u8(b1 + 2);

        const int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, m4b)), s8b);
        const int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), s8b);
        const int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, m4b)), s8b);
        const int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), s8b);

        int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(x_q8[i].qs));
        a0 = vdotq_s32(a0, w0_hi, vld1q_s8(x_q8[i].qs + 16));

        int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(x_q8[i + 1].qs));
        a1 = vdotq_s32(a1, w1_hi, vld1q_s8(x_q8[i + 1].qs + 16));

        vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a0), fp16_to_fp32(dh0) * x_q8[i].d);
        vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a1), fp16_to_fp32(dh1) * x_q8[i + 1].d);
    }
    for (; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const uint8x16_t raw = vld1q_u8(blk + 2);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4b)), s8b);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), s8b);
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x_q8[i].qs));
        acc = vdotq_s32(acc, w_hi, vld1q_s8(x_q8[i].qs + 16));
        vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * x_q8[i].d);
    }
    sumf = vaddvq_f32(vfsum);
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float dw = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        int32_t sumi = 0;
        for (int j = 0; j < 16; ++j) {
            int v0 = (qs[j] & 0x0F) - 8;
            int v1 = (qs[j] >> 4) - 8;
            sumi += v0 * x_q8[i].qs[j] + v1 * x_q8[i].qs[j + 16];
        }
        sumf += static_cast<float>(sumi) * dw * x_q8[i].d;
    }
#endif
    return sumf;
}

inline float dot_q8_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    float32x4_t vfsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 34;
        __builtin_prefetch(blk + 68, 0, 0);
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x_q8[i].qs));
        acc = vdotq_s32(acc, w1, vld1q_s8(x_q8[i].qs + 16));
        vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * x_q8[i].d);
    }
    sumf = vaddvq_f32(vfsum);
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        int32_t sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += qs[j] * x_q8[i].qs[j];
        sumf += static_cast<float>(sumi) * fp16_to_fp32(dh) * x_q8[i].d;
    }
#endif
    return sumf;
}

// Fast NEON sdot Q6_K x Q8_0 kernel (zero inner-loop horizontal stalls!)
inline float dot_q6_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t s32b = vdupq_n_s8(32);
    float32x4_t vfsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 210;
        __builtin_prefetch(blk + 420, 0, 0);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;

        for (int half = 0; half < 2; ++half) {
            const int b0 = half * 4;
            for (int l = 0; l < 32; l += 16) {
                const int is = l / 16;
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), s32b);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), s32b);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), s32b);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), s32b);

                const int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xb[b0 + 0].qs + l));
                const int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xb[b0 + 1].qs + l));
                const int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xb[b0 + 2].qs + l));
                const int32x4_t a4 = vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xb[b0 + 3].qs + l));

                vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a1), d * static_cast<float>(sc[is + 0]) * xb[b0 + 0].d);
                vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a2), d * static_cast<float>(sc[is + 2]) * xb[b0 + 1].d);
                vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a3), d * static_cast<float>(sc[is + 4]) * xb[b0 + 2].d);
                vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a4), d * static_cast<float>(sc[is + 6]) * xb[b0 + 3].d);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    sumf = vaddvq_f32(vfsum);
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        for (int half = 0; half < 2; ++half) {
            const int b0 = half * 4;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumf += d * (
                    static_cast<float>(q1 * sc[is + 0] * xb[b0 + 0].qs[l]) * xb[b0 + 0].d +
                    static_cast<float>(q2 * sc[is + 2] * xb[b0 + 1].qs[l]) * xb[b0 + 1].d +
                    static_cast<float>(q3 * sc[is + 4] * xb[b0 + 2].qs[l]) * xb[b0 + 2].d +
                    static_cast<float>(q4 * sc[is + 6] * xb[b0 + 3].qs[l]) * xb[b0 + 3].d
                );
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
#endif
    return sumf;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

// Fast ARMv8.2 NEON sdot Q4_K x Q8_0 kernel (zero inner-loop dot stalls!)
inline float dot_q4_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t vfsum = vdupq_n_f32(0.0f);
    float msum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 144;
        __builtin_prefetch(blk + 432, 0, 0);
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const BlockQ8_0_F32* xb = x_q8 + i * 8;

        int is = 0;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);

            const uint8x16_t q0 = vld1q_u8(q);
            const uint8x16_t q1 = vld1q_u8(q + 16);

            const int8x16_t w0_lo = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w1_lo = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w0_hi = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

            const int8x16_t x0a = vld1q_s8(xb[j].qs);
            const int8x16_t x0b = vld1q_s8(xb[j].qs + 16);
            const int8x16_t x1a = vld1q_s8(xb[j + 1].qs);
            const int8x16_t x1b = vld1q_s8(xb[j + 1].qs + 16);

            const int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0_lo, x0a), w1_lo, x0b);
            const int32_t sum1 = static_cast<int32_t>(vaddlvq_s8(x0a)) + static_cast<int32_t>(vaddlvq_s8(x0b));
            const int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0_hi, x1a), w1_hi, x1b);
            const int32_t sum2 = static_cast<int32_t>(vaddlvq_s8(x1a)) + static_cast<int32_t>(vaddlvq_s8(x1b));

            vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a1), d * static_cast<float>(sc1) * xb[j].d);
            vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(a2), d * static_cast<float>(sc2) * xb[j + 1].d);
            msum += dmin * (static_cast<float>(m1) * static_cast<float>(sum1) * xb[j].d +
                            static_cast<float>(m2) * static_cast<float>(sum2) * xb[j + 1].d);
            q += 32;
            is += 2;
        }
    }
    sumf = vaddvq_f32(vfsum) - msum;
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 144;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        int is = 0;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            int32_t dot1 = 0, sum1 = 0, dot2 = 0, sum2 = 0;
            for (int l = 0; l < 32; ++l) {
                dot1 += (q[l] & 0x0F) * xb[j].qs[l];
                sum1 += xb[j].qs[l];
                dot2 += (q[l] >> 4) * xb[j + 1].qs[l];
                sum2 += xb[j + 1].qs[l];
            }
            sumf += (d * sc1 * dot1 - dmin * m1 * sum1) * xb[j].d;
            sumf += (d * sc2 * dot2 - dmin * m2 * sum2) * xb[j + 1].d;
            q += 32;
            is += 2;
        }
    }
#endif
    return sumf;
}

inline float eval_row(GgmlType type, const uint8_t* row_ptr, const float* x, const BlockQ8_0_F32* x_q8, int cols, int nb) {
    switch (type) {
        case GgmlType::Q4_0: return dot_q4_0_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q8_0: return dot_q8_0_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q6_K: return dot_q6_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q4_K: return dot_q4_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::F16: {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) s += fp16_to_fp32(wp[c]) * x[c];
            return s;
        }
        case GgmlType::BF16: {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) s += bf16_to_fp32(wp[c]) * x[c];
            return s;
        }
        case GgmlType::F32: {
            const float* wp = reinterpret_cast<const float*>(row_ptr);
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) s += wp[c] * x[c];
            return s;
        }
        default: return 0.0f;
    }
}

inline void compute_q8_block_sums(const BlockQ8_0_F32* x_q8, float* xd_sums, int n_blocks) {
#if defined(AGY_USE_NEON)
    for (int b = 0; b < n_blocks; ++b) {
        const int32_t s = static_cast<int32_t>(vaddlvq_s8(vld1q_s8(x_q8[b].qs))) +
                          static_cast<int32_t>(vaddlvq_s8(vld1q_s8(x_q8[b].qs + 16)));
        xd_sums[b] = static_cast<float>(s) * x_q8[b].d;
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) s += x_q8[b].qs[j];
        xd_sums[b] = static_cast<float>(s) * x_q8[b].d;
    }
#endif
}

inline void dot4_q4_0_q8_0(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_0_F32* x_q8,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf0 = vdupq_n_f32(0.0f);
    float32x4_t vf1 = vdupq_n_f32(0.0f);
    float32x4_t vf2 = vdupq_n_f32(0.0f);
    float32x4_t vf3 = vdupq_n_f32(0.0f);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 18;
        __builtin_prefetch(w0 + off + 144, 0, 0);
        __builtin_prefetch(w1 + off + 144, 0, 0);
        __builtin_prefetch(w2 + off + 144, 0, 0);
        __builtin_prefetch(w3 + off + 144, 0, 0);

        const BlockQ8_0_F32& xb = x_q8[i];
        const int8x16_t xlo = vld1q_s8(xb.qs);
        const int8x16_t xhi = vld1q_s8(xb.qs + 16);
        const float xd = xb.d;

        auto proc = [&](const uint8_t* blk, float32x4_t& vf) {
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const uint8x16_t qb = vld1q_u8(blk + 2);
            const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, m0f)), v8);
            const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), v8);
            const int32x4_t acc = vdotq_s32(vdotq_s32(z, wlo, xlo), whi, xhi);
            vf = vfmaq_n_f32(vf, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * xd);
        };

        proc(w0 + off, vf0);
        proc(w1 + off, vf1);
        proc(w2 + off, vf2);
        proc(w3 + off, vf3);
    }
    o0 = vaddvq_f32(vf0);
    o1 = vaddvq_f32(vf1);
    o2 = vaddvq_f32(vf2);
    o3 = vaddvq_f32(vf3);
#else
    o0 = dot_q4_0_q8_0(w0, x_q8, nb);
    o1 = dot_q4_0_q8_0(w1, x_q8, nb);
    o2 = dot_q4_0_q8_0(w2, x_q8, nb);
    o3 = dot_q4_0_q8_0(w3, x_q8, nb);
#endif
}

inline void dot4_q4_k_q8_0(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_0_F32* x_q8,
                           const float* xd_sums,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf0 = vdupq_n_f32(0.0f);
    float32x4_t vf1 = vdupq_n_f32(0.0f);
    float32x4_t vf2 = vdupq_n_f32(0.0f);
    float32x4_t vf3 = vdupq_n_f32(0.0f);
    float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f, ms3 = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 144;
        const uint8_t* b0 = w0 + off;
        const uint8_t* b1 = w1 + off;
        const uint8_t* b2 = w2 + off;
        const uint8_t* b3 = w3 + off;
        __builtin_prefetch(b0 + 432, 0, 0);
        __builtin_prefetch(b1 + 432, 0, 0);
        __builtin_prefetch(b2 + 432, 0, 0);
        __builtin_prefetch(b3 + 432, 0, 0);

        auto load_hdr = [](const uint8_t* blk, float& d, float& dmin) {
            uint16_t dh = 0, dmh = 0;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dmh, blk + 2, 2);
            d = fp16_to_fp32(dh);
            dmin = fp16_to_fp32(dmh);
        };
        float d_0, dm_0, d_1, dm_1, d_2, dm_2, d_3, dm_3;
        load_hdr(b0, d_0, dm_0);
        load_hdr(b1, d_1, dm_1);
        load_hdr(b2, d_2, dm_2);
        load_hdr(b3, d_3, dm_3);

        const uint8_t* sc_0 = b0 + 4; const uint8_t* q_0 = b0 + 16;
        const uint8_t* sc_1 = b1 + 4; const uint8_t* q_1 = b1 + 16;
        const uint8_t* sc_2 = b2 + 4; const uint8_t* q_2 = b2 + 16;
        const uint8_t* sc_3 = b3 + 4; const uint8_t* q_3 = b3 + 16;
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        const float* xs = xd_sums + i * 8;

        int is = 0;
        for (int j = 0; j < 8; j += 2) {
            const int8x16_t x0a = vld1q_s8(xb[j].qs);
            const int8x16_t x0b = vld1q_s8(xb[j].qs + 16);
            const int8x16_t x1a = vld1q_s8(xb[j + 1].qs);
            const int8x16_t x1b = vld1q_s8(xb[j + 1].qs + 16);
            const float xd0 = xb[j].d;
            const float xd1 = xb[j + 1].d;
            const float xs0 = xs[j];
            const float xs1 = xs[j + 1];

            auto step_row = [&](const uint8_t* scales, const uint8_t* q, float d, float dmin,
                                float32x4_t& vf, float& ms) {
                uint8_t s1c, m1c, s2c, m2c;
                get_scale_min_k4(is + 0, scales, s1c, m1c);
                get_scale_min_k4(is + 1, scales, s2c, m2c);
                const uint8x16_t qa = vld1q_u8(q);
                const uint8x16_t qb = vld1q_u8(q + 16);
                const int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, m0f));
                const int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, m0f));
                const int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                const int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                const int32x4_t a1 = vdotq_s32(vdotq_s32(z, loa, x0a), lob, x0b);
                const int32x4_t a2 = vdotq_s32(vdotq_s32(z, hia, x1a), hib, x1b);
                vf = vfmaq_n_f32(vf, vcvtq_f32_s32(a1), d * static_cast<float>(s1c) * xd0);
                vf = vfmaq_n_f32(vf, vcvtq_f32_s32(a2), d * static_cast<float>(s2c) * xd1);
                ms += dmin * (static_cast<float>(m1c) * xs0 + static_cast<float>(m2c) * xs1);
            };

            step_row(sc_0, q_0, d_0, dm_0, vf0, ms0);
            step_row(sc_1, q_1, d_1, dm_1, vf1, ms1);
            step_row(sc_2, q_2, d_2, dm_2, vf2, ms2);
            step_row(sc_3, q_3, d_3, dm_3, vf3, ms3);

            q_0 += 32; q_1 += 32; q_2 += 32; q_3 += 32;
            is += 2;
        }
    }
    o0 = vaddvq_f32(vf0) - ms0;
    o1 = vaddvq_f32(vf1) - ms1;
    o2 = vaddvq_f32(vf2) - ms2;
    o3 = vaddvq_f32(vf3) - ms3;
#else
    (void)xd_sums;
    o0 = dot_q4_k_q8_0(w0, x_q8, nb);
    o1 = dot_q4_k_q8_0(w1, x_q8, nb);
    o2 = dot_q4_k_q8_0(w2, x_q8, nb);
    o3 = dot_q4_k_q8_0(w3, x_q8, nb);
#endif
}

inline void dot4_q6_k_q8_0(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_0_F32* x_q8,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 210;
        const uint8_t* b[4] = {w0 + off, w1 + off, w2 + off, w3 + off};
        __builtin_prefetch(b[0] + 420, 0, 0);
        __builtin_prefetch(b[1] + 420, 0, 0);
        __builtin_prefetch(b[2] + 420, 0, 0);
        __builtin_prefetch(b[3] + 420, 0, 0);

        float d[4];
        const uint8_t* ql[4];
        const uint8_t* qh[4];
        const int8_t* sc[4];
        for (int r = 0; r < 4; ++r) {
            uint16_t dh = 0;
            std::memcpy(&dh, b[r] + 208, 2);
            d[r] = fp16_to_fp32(dh);
            ql[r] = b[r];
            qh[r] = b[r] + 128;
            sc[r] = reinterpret_cast<const int8_t*>(b[r] + 192);
        }

        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; l += 16) {
                const int is = l >> 4;
                const int8x16_t x0 = vld1q_s8(xb[0].qs + l);
                const int8x16_t x1 = vld1q_s8(xb[1].qs + l);
                const int8x16_t x2 = vld1q_s8(xb[2].qs + l);
                const int8x16_t x3 = vld1q_s8(xb[3].qs + l);
                const float xd0 = xb[0].d, xd1 = xb[1].d, xd2 = xb[2].d, xd3 = xb[3].d;

                for (int r = 0; r < 4; ++r) {
                    const uint8x16_t ql0 = vld1q_u8(ql[r] + l);
                    const uint8x16_t ql1 = vld1q_u8(ql[r] + 32 + l);
                    const uint8x16_t qhv = vld1q_u8(qh[r] + l);

                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), c32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), c32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), c32);
                    const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), c32);

                    const int8_t* sr = sc[r];
                    const float dr = d[r];
                    float32x4_t vr = vf[r];
                    vr = vfmaq_n_f32(vr, vcvtq_f32_s32(vdotq_s32(z, q1, x0)), dr * static_cast<float>(sr[is + 0]) * xd0);
                    vr = vfmaq_n_f32(vr, vcvtq_f32_s32(vdotq_s32(z, q2, x1)), dr * static_cast<float>(sr[is + 2]) * xd1);
                    vr = vfmaq_n_f32(vr, vcvtq_f32_s32(vdotq_s32(z, q3, x2)), dr * static_cast<float>(sr[is + 4]) * xd2);
                    vr = vfmaq_n_f32(vr, vcvtq_f32_s32(vdotq_s32(z, q4, x3)), dr * static_cast<float>(sr[is + 6]) * xd3);
                    vf[r] = vr;
                }
            }
            for (int r = 0; r < 4; ++r) {
                ql[r] += 64;
                qh[r] += 32;
                sc[r] += 8;
            }
            xb += 4;
        }
    }
    o0 = vaddvq_f32(vf[0]);
    o1 = vaddvq_f32(vf[1]);
    o2 = vaddvq_f32(vf[2]);
    o3 = vaddvq_f32(vf[3]);
#else
    o0 = dot_q6_k_q8_0(w0, x_q8, nb);
    o1 = dot_q6_k_q8_0(w1, x_q8, nb);
    o2 = dot_q6_k_q8_0(w2, x_q8, nb);
    o3 = dot_q6_k_q8_0(w3, x_q8, nb);
#endif
}

inline void dot4_q8_0_q8_0(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_0_F32* x_q8,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf0 = vdupq_n_f32(0.0f);
    float32x4_t vf1 = vdupq_n_f32(0.0f);
    float32x4_t vf2 = vdupq_n_f32(0.0f);
    float32x4_t vf3 = vdupq_n_f32(0.0f);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 34;
        __builtin_prefetch(w0 + off + 204, 0, 0);
        __builtin_prefetch(w1 + off + 204, 0, 0);
        __builtin_prefetch(w2 + off + 204, 0, 0);
        __builtin_prefetch(w3 + off + 204, 0, 0);

        const int8x16_t xlo = vld1q_s8(x_q8[i].qs);
        const int8x16_t xhi = vld1q_s8(x_q8[i].qs + 16);
        const float xd = x_q8[i].d;

        auto proc = [&](const uint8_t* blk, float32x4_t& vf) {
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
            const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
            const int32x4_t acc = vdotq_s32(vdotq_s32(z, q0, xlo), q1, xhi);
            vf = vfmaq_n_f32(vf, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * xd);
        };

        proc(w0 + off, vf0);
        proc(w1 + off, vf1);
        proc(w2 + off, vf2);
        proc(w3 + off, vf3);
    }
    o0 = vaddvq_f32(vf0);
    o1 = vaddvq_f32(vf1);
    o2 = vaddvq_f32(vf2);
    o3 = vaddvq_f32(vf3);
#else
    o0 = dot_q8_0_q8_0(w0, x_q8, nb);
    o1 = dot_q8_0_q8_0(w1, x_q8, nb);
    o2 = dot_q8_0_q8_0(w2, x_q8, nb);
    o3 = dot_q8_0_q8_0(w3, x_q8, nb);
#endif
}

inline void dot_q4_0_q8_0_4tok(const uint8_t* w,
                               const BlockQ8_0_F32* x0,
                               const BlockQ8_0_F32* x1,
                               const BlockQ8_0_F32* x2,
                               const BlockQ8_0_F32* x3,
                               int nb,
                               float& o0,
                               float& o1,
                               float& o2,
                               float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf0 = vdupq_n_f32(0.0f);
    float32x4_t vf1 = vdupq_n_f32(0.0f);
    float32x4_t vf2 = vdupq_n_f32(0.0f);
    float32x4_t vf3 = vdupq_n_f32(0.0f);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w + static_cast<size_t>(i) * 18;
        __builtin_prefetch(blk + 144, 0, 0);
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8x16_t qb = vld1q_u8(blk + 2);
        const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, m0f)), v8);
        const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), v8);

        const int32x4_t a0 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x0[i].qs)), whi, vld1q_s8(x0[i].qs + 16));
        const int32x4_t a1 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x1[i].qs)), whi, vld1q_s8(x1[i].qs + 16));
        const int32x4_t a2 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x2[i].qs)), whi, vld1q_s8(x2[i].qs + 16));
        const int32x4_t a3 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x3[i].qs)), whi, vld1q_s8(x3[i].qs + 16));

        vf0 = vfmaq_n_f32(vf0, vcvtq_f32_s32(a0), d * x0[i].d);
        vf1 = vfmaq_n_f32(vf1, vcvtq_f32_s32(a1), d * x1[i].d);
        vf2 = vfmaq_n_f32(vf2, vcvtq_f32_s32(a2), d * x2[i].d);
        vf3 = vfmaq_n_f32(vf3, vcvtq_f32_s32(a3), d * x3[i].d);
    }
    o0 = vaddvq_f32(vf0);
    o1 = vaddvq_f32(vf1);
    o2 = vaddvq_f32(vf2);
    o3 = vaddvq_f32(vf3);
#else
    o0 = dot_q4_0_q8_0(w, x0, nb);
    o1 = dot_q4_0_q8_0(w, x1, nb);
    o2 = dot_q4_0_q8_0(w, x2, nb);
    o3 = dot_q4_0_q8_0(w, x3, nb);
#endif
}

inline void dot_q4_k_q8_0_4tok(const uint8_t* w,
                               const BlockQ8_0_F32* x0,
                               const BlockQ8_0_F32* x1,
                               const BlockQ8_0_F32* x2,
                               const BlockQ8_0_F32* x3,
                               const float* xs0,
                               const float* xs1,
                               const float* xs2,
                               const float* xs3,
                               int nb,
                               float& o0,
                               float& o1,
                               float& o2,
                               float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    float ms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w + static_cast<size_t>(i) * 144;
        __builtin_prefetch(blk + 432, 0, 0);
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;

        const BlockQ8_0_F32* xb[4] = {x0 + i * 8, x1 + i * 8, x2 + i * 8, x3 + i * 8};
        const float* xs[4] = {xs0 + i * 8, xs1 + i * 8, xs2 + i * 8, xs3 + i * 8};

        int is = 0;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const float d1 = d * static_cast<float>(sc1), dm1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2), dm2 = dmin * static_cast<float>(m2);

            const uint8x16_t qa = vld1q_u8(q);
            const uint8x16_t qb = vld1q_u8(q + 16);
            const int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, m0f));
            const int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, m0f));
            const int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
            const int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));

            for (int t = 0; t < 4; ++t) {
                const int8x16_t x0a = vld1q_s8(xb[t][j].qs);
                const int8x16_t x0b = vld1q_s8(xb[t][j].qs + 16);
                const int8x16_t x1a = vld1q_s8(xb[t][j + 1].qs);
                const int8x16_t x1b = vld1q_s8(xb[t][j + 1].qs + 16);
                const int32x4_t a1 = vdotq_s32(vdotq_s32(z, loa, x0a), lob, x0b);
                const int32x4_t a2 = vdotq_s32(vdotq_s32(z, hia, x1a), hib, x1b);
                vf[t] = vfmaq_n_f32(vf[t], vcvtq_f32_s32(a1), d1 * xb[t][j].d);
                vf[t] = vfmaq_n_f32(vf[t], vcvtq_f32_s32(a2), d2 * xb[t][j + 1].d);
                ms[t] += dm1 * xs[t][j] + dm2 * xs[t][j + 1];
            }
            q += 32;
            is += 2;
        }
    }
    o0 = vaddvq_f32(vf[0]) - ms[0];
    o1 = vaddvq_f32(vf[1]) - ms[1];
    o2 = vaddvq_f32(vf[2]) - ms[2];
    o3 = vaddvq_f32(vf[3]) - ms[3];
#else
    (void)xs0; (void)xs1; (void)xs2; (void)xs3;
    o0 = dot_q4_k_q8_0(w, x0, nb);
    o1 = dot_q4_k_q8_0(w, x1, nb);
    o2 = dot_q4_k_q8_0(w, x2, nb);
    o3 = dot_q4_k_q8_0(w, x3, nb);
#endif
}

inline void dot_q6_k_q8_0_4tok(const uint8_t* w,
                               const BlockQ8_0_F32* x0,
                               const BlockQ8_0_F32* x1,
                               const BlockQ8_0_F32* x2,
                               const BlockQ8_0_F32* x3,
                               int nb,
                               float& o0,
                               float& o1,
                               float& o2,
                               float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w + static_cast<size_t>(i) * 210;
        __builtin_prefetch(blk + 420, 0, 0);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);

        const BlockQ8_0_F32* xb[4] = {x0 + i * 8, x1 + i * 8, x2 + i * 8, x3 + i * 8};

        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; l += 16) {
                const int is = l >> 4;
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), c32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), c32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), c32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), c32);

                const float s0 = d * static_cast<float>(sc[is + 0]);
                const float s2 = d * static_cast<float>(sc[is + 2]);
                const float s4 = d * static_cast<float>(sc[is + 4]);
                const float s6 = d * static_cast<float>(sc[is + 6]);

                for (int t = 0; t < 4; ++t) {
                    const BlockQ8_0_F32* xt = xb[t];
                    float32x4_t vt = vf[t];
                    vt = vfmaq_n_f32(vt, vcvtq_f32_s32(vdotq_s32(z, q1, vld1q_s8(xt[0].qs + l))), s0 * xt[0].d);
                    vt = vfmaq_n_f32(vt, vcvtq_f32_s32(vdotq_s32(z, q2, vld1q_s8(xt[1].qs + l))), s2 * xt[1].d);
                    vt = vfmaq_n_f32(vt, vcvtq_f32_s32(vdotq_s32(z, q3, vld1q_s8(xt[2].qs + l))), s4 * xt[2].d);
                    vt = vfmaq_n_f32(vt, vcvtq_f32_s32(vdotq_s32(z, q4, vld1q_s8(xt[3].qs + l))), s6 * xt[3].d);
                    vf[t] = vt;
                }
            }
            ql += 64; qh += 32; sc += 8;
            for (int t = 0; t < 4; ++t) xb[t] += 4;
        }
    }
    o0 = vaddvq_f32(vf[0]);
    o1 = vaddvq_f32(vf[1]);
    o2 = vaddvq_f32(vf[2]);
    o3 = vaddvq_f32(vf[3]);
#else
    o0 = dot_q6_k_q8_0(w, x0, nb);
    o1 = dot_q6_k_q8_0(w, x1, nb);
    o2 = dot_q6_k_q8_0(w, x2, nb);
    o3 = dot_q6_k_q8_0(w, x3, nb);
#endif
}

inline void dot_q8_0_q8_0_4tok(const uint8_t* w,
                               const BlockQ8_0_F32* x0,
                               const BlockQ8_0_F32* x1,
                               const BlockQ8_0_F32* x2,
                               const BlockQ8_0_F32* x3,
                               int nb,
                               float& o0,
                               float& o1,
                               float& o2,
                               float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf0 = vdupq_n_f32(0.0f);
    float32x4_t vf1 = vdupq_n_f32(0.0f);
    float32x4_t vf2 = vdupq_n_f32(0.0f);
    float32x4_t vf3 = vdupq_n_f32(0.0f);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w + static_cast<size_t>(i) * 34;
        __builtin_prefetch(blk + 204, 0, 0);
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const int8x16_t wlo = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t whi = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));

        const int32x4_t a0 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x0[i].qs)), whi, vld1q_s8(x0[i].qs + 16));
        const int32x4_t a1 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x1[i].qs)), whi, vld1q_s8(x1[i].qs + 16));
        const int32x4_t a2 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x2[i].qs)), whi, vld1q_s8(x2[i].qs + 16));
        const int32x4_t a3 = vdotq_s32(vdotq_s32(z, wlo, vld1q_s8(x3[i].qs)), whi, vld1q_s8(x3[i].qs + 16));

        vf0 = vfmaq_n_f32(vf0, vcvtq_f32_s32(a0), d * x0[i].d);
        vf1 = vfmaq_n_f32(vf1, vcvtq_f32_s32(a1), d * x1[i].d);
        vf2 = vfmaq_n_f32(vf2, vcvtq_f32_s32(a2), d * x2[i].d);
        vf3 = vfmaq_n_f32(vf3, vcvtq_f32_s32(a3), d * x3[i].d);
    }
    o0 = vaddvq_f32(vf0);
    o1 = vaddvq_f32(vf1);
    o2 = vaddvq_f32(vf2);
    o3 = vaddvq_f32(vf3);
#else
    o0 = dot_q8_0_q8_0(w, x0, nb);
    o1 = dot_q8_0_q8_0(w, x1, nb);
    o2 = dot_q8_0_q8_0(w, x2, nb);
    o3 = dot_q8_0_q8_0(w, x3, nb);
#endif
}

} // namespace

void dequantize_row(const TensorView& tv, int row, float* dst, int cols) {
    const size_t bs = GgufFile::block_size(tv.type);
    const size_t ts = GgufFile::type_size(tv.type);
    const size_t row_bytes = (static_cast<size_t>(cols) / bs) * ts;
    const uint8_t* src = tv.data + static_cast<size_t>(row) * row_bytes;

    switch (tv.type) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            return;
        case GgmlType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = fp16_to_fp32(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) dst[i] = bf16_to_fp32(p[i]);
            return;
        }
        case GgmlType::Q4_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j]      = static_cast<float>((qs[j] & 0x0F) - 8) * d;
                    dst[i * 32 + j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 34;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = qs[j] * d;
            }
            return;
        }
        case GgmlType::Q6_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc  = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 208, 2);
                const float d = fp16_to_fp32(dh);
                float* out = dst + i * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[n + l +  0] = d * sc[is + 0] * q1;
                        out[n + l + 32] = d * sc[is + 2] * q2;
                        out[n + l + 64] = d * sc[is + 4] * q3;
                        out[n + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 144;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dmh);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                float* out = dst + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales, sc1, m1);
                    get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * sc1, min1 = dmin * m1;
                    const float d2 = d * sc2, min2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (q[l] & 0x0F) - min1;
                    for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (q[l] >> 4) - min2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        default:
            std::memset(dst, 0, static_cast<size_t>(cols) * sizeof(float));
            return;
    }
}

namespace {

void eval_matvec_range(const TensorView& W,
                       const float* x,
                       const BlockQ8_0_F32* x_q8,
                       const float* xd_sums,
                       float* y,
                       size_t row_bytes,
                       int nb,
                       int cols,
                       int r0,
                       int r1) {
    int r = r0;
    if (W.type == GgmlType::Q4_K) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q4_k_q8_0(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8, xd_sums, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    } else if (W.type == GgmlType::Q6_K) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q6_k_q8_0(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    } else if (W.type == GgmlType::Q4_0) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q4_0_q8_0(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    } else if (W.type == GgmlType::Q8_0) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q8_0_q8_0(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    }
    for (; r < r1; ++r) {
        y[r] = eval_row(W.type, W.data + static_cast<size_t>(r) * row_bytes, x, x_q8, cols, nb);
    }
}

} // namespace

void matvec(ThreadPool& pool,
            const TensorView& W,
            const float* x,
            const BlockQ8_0_F32* x_q8,
            float* y,
            int rows,
            int cols) {
    const size_t bs = GgufFile::block_size(W.type);
    const size_t ts = GgufFile::type_size(W.type);
    const size_t row_bytes = (static_cast<size_t>(cols) / bs) * ts;
    const int nb = static_cast<int>(static_cast<size_t>(cols) / bs);

    const int q8_blocks = cols / 32;
    float xd_sums_stk[512];
    std::vector<float> xd_sums_vec;
    const float* xd_sums = nullptr;
    if (W.type == GgmlType::Q4_K && x_q8) {
        float* dst = xd_sums_stk;
        if (q8_blocks > 512) {
            xd_sums_vec.resize(static_cast<size_t>(q8_blocks));
            dst = xd_sums_vec.data();
        }
        compute_q8_block_sums(x_q8, dst, q8_blocks);
        xd_sums = dst;
    }

    pool.parallel_for(rows, [&](int r0, int r1) {
        eval_matvec_range(W, x, x_q8, xd_sums, y, row_bytes, nb, cols, r0, r1);
    });
}

void matvec_dual(ThreadPool& pool,
                 const TensorView& W1,
                 const TensorView& W2,
                 const float* x,
                 const BlockQ8_0_F32* x_q8,
                 float* y1,
                 float* y2,
                 int rows1,
                 int rows2,
                 int cols) {
    const size_t rb1 = (static_cast<size_t>(cols) / GgufFile::block_size(W1.type)) * GgufFile::type_size(W1.type);
    const size_t rb2 = (static_cast<size_t>(cols) / GgufFile::block_size(W2.type)) * GgufFile::type_size(W2.type);
    const int nb1 = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(W1.type));
    const int nb2 = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(W2.type));

    const int q8_blocks = cols / 32;
    float xd_sums_stk[512];
    std::vector<float> xd_sums_vec;
    const float* xd_sums = nullptr;
    if ((W1.type == GgmlType::Q4_K || W2.type == GgmlType::Q4_K) && x_q8) {
        float* dst = xd_sums_stk;
        if (q8_blocks > 512) {
            xd_sums_vec.resize(static_cast<size_t>(q8_blocks));
            dst = xd_sums_vec.data();
        }
        compute_q8_block_sums(x_q8, dst, q8_blocks);
        xd_sums = dst;
    }

    const int total = rows1 + rows2;
    pool.parallel_for(total, [&](int s0, int s1) {
        if (s0 < rows1) {
            eval_matvec_range(W1, x, x_q8, xd_sums, y1, rb1, nb1, cols, s0, std::min(s1, rows1));
        }
        if (s1 > rows1) {
            eval_matvec_range(W2, x, x_q8, xd_sums, y2, rb2, nb2, cols, std::max(0, s0 - rows1), s1 - rows1);
        }
    });
}

void matvec_qkv(ThreadPool& pool,
                const TensorView& Wq,
                const TensorView& Wk,
                const TensorView& Wv,
                const float* x,
                const BlockQ8_0_F32* x_q8,
                float* yq,
                int rows_q,
                float* yk,
                float* yv,
                int rows_kv,
                int cols) {
    const size_t rbq = (static_cast<size_t>(cols) / GgufFile::block_size(Wq.type)) * GgufFile::type_size(Wq.type);
    const size_t rbk = (static_cast<size_t>(cols) / GgufFile::block_size(Wk.type)) * GgufFile::type_size(Wk.type);
    const size_t rbv = (static_cast<size_t>(cols) / GgufFile::block_size(Wv.type)) * GgufFile::type_size(Wv.type);
    const int nbq = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(Wq.type));
    const int nbk = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(Wk.type));
    const int nbv = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(Wv.type));

    const int q8_blocks = cols / 32;
    float xd_sums_stk[512];
    std::vector<float> xd_sums_vec;
    const float* xd_sums = nullptr;
    if ((Wq.type == GgmlType::Q4_K || Wk.type == GgmlType::Q4_K || Wv.type == GgmlType::Q4_K) && x_q8) {
        float* dst = xd_sums_stk;
        if (q8_blocks > 512) {
            xd_sums_vec.resize(static_cast<size_t>(q8_blocks));
            dst = xd_sums_vec.data();
        }
        compute_q8_block_sums(x_q8, dst, q8_blocks);
        xd_sums = dst;
    }

    const int off_k = rows_q;
    const int off_v = rows_q + rows_kv;
    const int total = off_v + rows_kv;
    pool.parallel_for(total, [&](int s0, int s1) {
        if (s0 < off_k) {
            eval_matvec_range(Wq, x, x_q8, xd_sums, yq, rbq, nbq, cols, s0, std::min(s1, off_k));
        }
        if (s1 > off_k && s0 < off_v) {
            eval_matvec_range(Wk, x, x_q8, xd_sums, yk, rbk, nbk, cols, std::max(0, s0 - off_k), std::min(s1, off_v) - off_k);
        }
        if (s1 > off_v) {
            eval_matvec_range(Wv, x, x_q8, xd_sums, yv, rbv, nbv, cols, std::max(0, s0 - off_v), s1 - off_v);
        }
    });
}

void matmul_batch(ThreadPool& pool,
                  const TensorView& W,
                  const float* X_f32,
                  const BlockQ8_0_F32* X_q8,
                  float* Y,
                  int B,
                  int rows,
                  int cols) {
    if (B == 1) {
        matvec(pool, W, X_f32, X_q8, Y, rows, cols);
        return;
    }
    const size_t bs = GgufFile::block_size(W.type);
    const size_t ts = GgufFile::type_size(W.type);
    const size_t row_bytes = (static_cast<size_t>(cols) / bs) * ts;
    const int nb = static_cast<int>(static_cast<size_t>(cols) / bs);
    const int q8_stride = cols / 32;

    std::vector<float> Xd_sums;
    if (X_q8 && B >= 4 && W.type == GgmlType::Q4_K) {
        Xd_sums.resize(static_cast<size_t>(B) * static_cast<size_t>(q8_stride));
        compute_q8_block_sums(X_q8, Xd_sums.data(), B * q8_stride);
    }

    // Crucial mobile prefill optimization: iterate rows in outer parallel loop so each weight row
    // is loaded from LPDDR5/UFS into L1 cache ONCE and reused across 4-token tiles!
    pool.parallel_for(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row_ptr = W.data + static_cast<size_t>(r) * row_bytes;
            int b = 0;
            if (X_q8 && B >= 4 &&
                (W.type == GgmlType::Q4_K || W.type == GgmlType::Q6_K || W.type == GgmlType::Q4_0 || W.type == GgmlType::Q8_0)) {
                for (; b + 4 <= B; b += 4) {
                    const BlockQ8_0_F32* xb0 = X_q8 + static_cast<size_t>(b + 0) * q8_stride;
                    const BlockQ8_0_F32* xb1 = X_q8 + static_cast<size_t>(b + 1) * q8_stride;
                    const BlockQ8_0_F32* xb2 = X_q8 + static_cast<size_t>(b + 2) * q8_stride;
                    const BlockQ8_0_F32* xb3 = X_q8 + static_cast<size_t>(b + 3) * q8_stride;
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    if (W.type == GgmlType::Q4_K) {
                        dot_q4_k_q8_0_4tok(
                            row_ptr, xb0, xb1, xb2, xb3,
                            Xd_sums.data() + static_cast<size_t>(b + 0) * q8_stride,
                            Xd_sums.data() + static_cast<size_t>(b + 1) * q8_stride,
                            Xd_sums.data() + static_cast<size_t>(b + 2) * q8_stride,
                            Xd_sums.data() + static_cast<size_t>(b + 3) * q8_stride,
                            nb, o0, o1, o2, o3);
                    } else if (W.type == GgmlType::Q6_K) {
                        dot_q6_k_q8_0_4tok(row_ptr, xb0, xb1, xb2, xb3, nb, o0, o1, o2, o3);
                    } else if (W.type == GgmlType::Q4_0) {
                        dot_q4_0_q8_0_4tok(row_ptr, xb0, xb1, xb2, xb3, nb, o0, o1, o2, o3);
                    } else {
                        dot_q8_0_q8_0_4tok(row_ptr, xb0, xb1, xb2, xb3, nb, o0, o1, o2, o3);
                    }
                    Y[static_cast<size_t>(b + 0) * rows + r] = o0;
                    Y[static_cast<size_t>(b + 1) * rows + r] = o1;
                    Y[static_cast<size_t>(b + 2) * rows + r] = o2;
                    Y[static_cast<size_t>(b + 3) * rows + r] = o3;
                }
            }
            for (; b < B; ++b) {
                Y[static_cast<size_t>(b) * rows + r] = eval_row(
                    W.type,
                    row_ptr,
                    X_f32 + static_cast<size_t>(b) * cols,
                    X_q8 ? (X_q8 + static_cast<size_t>(b) * q8_stride) : nullptr,
                    cols,
                    nb
                );
            }
        }
    });
}

void rms_norm(float* out, const float* x, const float* w, int n, float eps, bool add_one) {
    double ss = 0.0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, x0, x0);
        acc1 = vfmaq_f32(acc1, x1, x1);
    }
    ss = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
    for (; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
    const float32x4_t vinv = vdupq_n_f32(inv);
    int j = 0;
    if (add_one) {
        const float32x4_t vone = vdupq_n_f32(1.0f);
        for (; j + 4 <= n; j += 4) {
            const float32x4_t xv = vmulq_f32(vld1q_f32(x + j), vinv);
            const float32x4_t wv = vaddq_f32(vone, vld1q_f32(w + j));
            vst1q_f32(out + j, vmulq_f32(xv, wv));
        }
        for (; j < n; ++j) out[j] = x[j] * inv * (1.0f + w[j]);
    } else {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t xv = vmulq_f32(vld1q_f32(x + j), vinv);
            vst1q_f32(out + j, vmulq_f32(xv, vld1q_f32(w + j)));
        }
        for (; j < n; ++j) out[j] = x[j] * inv * w[j];
    }
#else
    for (int i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
    if (add_one) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }
#endif
}

void apply_rope_neox(float* vec, int head_dim, float pos, float freq_base) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float ang = pos * freq;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

void compute_rope_cs(float* cos_out, float* sin_out, const float* inv_freq, int half_dim, float pos) {
    for (int i = 0; i < half_dim; ++i) {
        const float ang = pos * inv_freq[i];
        cos_out[i] = std::cos(ang);
        sin_out[i] = std::sin(ang);
    }
}

void apply_rope_neox_cs(float* vec, const float* cos_v, const float* sin_v, int head_dim) {
    const int half = head_dim / 2;
    int i = 0;
#if defined(AGY_USE_NEON)
    for (; i + 4 <= half; i += 4) {
        const float32x4_t x0 = vld1q_f32(vec + i);
        const float32x4_t x1 = vld1q_f32(vec + i + half);
        const float32x4_t c  = vld1q_f32(cos_v + i);
        const float32x4_t s  = vld1q_f32(sin_v + i);
        vst1q_f32(vec + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(vec + i + half, vfmaq_f32(vmulq_f32(x0, s), x1, c));
    }
#endif
    for (; i < half; ++i) {
        const float c = cos_v[i];
        const float s = sin_v[i];
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

#if defined(AGY_USE_NEON)
inline float32x4_t fast_tanh_f32x4(float32x4_t x) {
    const float32x4_t z = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-4.97f)), vdupq_n_f32(4.97f));
    const float32x4_t z2 = vmulq_f32(z, z);
    const float32x4_t num = vmulq_f32(
        z,
        vfmaq_f32(vdupq_n_f32(135135.0f), z2,
                  vfmaq_f32(vdupq_n_f32(17325.0f), z2, vaddq_f32(vdupq_n_f32(378.0f), z2)))
    );
    const float32x4_t den = vfmaq_f32(
        vdupq_n_f32(135135.0f), z2,
        vfmaq_f32(vdupq_n_f32(62370.0f), z2,
                  vfmaq_f32(vdupq_n_f32(3150.0f), z2, vdupq_n_f32(28.0f)))
    );
    const float32x4_t pade = vminq_f32(vmaxq_f32(vdivq_f32(num, den), vdupq_n_f32(-1.0f)), vdupq_n_f32(1.0f));
    const uint32x4_t sat = vcgeq_f32(vabsq_f32(x), vdupq_n_f32(4.95f));
    const float32x4_t sign1 = vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)), vdupq_n_f32(-1.0f), vdupq_n_f32(1.0f));
    return vbslq_f32(sat, sign1, pade);
}
#endif

void silu_mul(float* gate, const float* up, int n) {
    int i = 0;
#if defined(AGY_USE_NEON)
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t g = vld1q_f32(gate + i);
        const float32x4_t u = vld1q_f32(up + i);
        const float32x4_t hg = vmulq_f32(g, half);
        const float32x4_t sig = vmulq_f32(half, vaddq_f32(one, fast_tanh_f32x4(hg)));
        vst1q_f32(gate + i, vmulq_f32(vmulq_f32(g, sig), u));
    }
#endif
    for (; i < n; ++i) {
        float g = gate[i];
        gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void geglu_mul(float* gate, const float* up, int n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    int i = 0;
#if defined(AGY_USE_NEON)
    const float32x4_t c_k = vdupq_n_f32(kSqrt2OverPi);
    const float32x4_t c_a = vdupq_n_f32(0.044715f);
    const float32x4_t c_half = vdupq_n_f32(0.5f);
    const float32x4_t c_one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(gate + i);
        const float32x4_t u = vld1q_f32(up + i);
        const float32x4_t x2 = vmulq_f32(x, x);
        const float32x4_t inner = vmulq_f32(c_k, vfmaq_f32(x, c_a, vmulq_f32(x2, x)));
        const float32x4_t gelu = vmulq_f32(vmulq_f32(c_half, x), vaddq_f32(c_one, fast_tanh_f32x4(inner)));
        vst1q_f32(gate + i, vmulq_f32(gelu, u));
    }
#endif
    for (; i < n; ++i) {
        float x = gate[i];
        float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        float gelu = 0.5f * x * (1.0f + std::tanh(inner));
        gate[i] = gelu * up[i];
    }
}

void softmax_inplace(float* x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > maxv) maxv = x[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(x[i] - maxv);
        x[i] = e;
        sum += e;
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

float dot_f32_q8_0_blocks(const float* q, const BlockQ8_0_F32* k, int n_blocks) {
    float total = 0.0f;
#if defined(__ARM_NEON)
    for (int b = 0; b < n_blocks; ++b) {
        const float* qb = q + b * 32;
        const int8x16_t k0 = vld1q_s8(k[b].qs);
        const int8x16_t k1 = vld1q_s8(k[b].qs + 16);
        const int16x8_t k0l = vmovl_s8(vget_low_s8(k0));
        const int16x8_t k0h = vmovl_s8(vget_high_s8(k0));
        const int16x8_t k1l = vmovl_s8(vget_low_s8(k1));
        const int16x8_t k1h = vmovl_s8(vget_high_s8(k1));

        float32x4_t s0 = vmulq_f32(vld1q_f32(qb + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0l))));
        float32x4_t s1 = vmulq_f32(vld1q_f32(qb + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0l))));
        float32x4_t s2 = vmulq_f32(vld1q_f32(qb + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(k0h))));
        float32x4_t s3 = vmulq_f32(vld1q_f32(qb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(k0h))));
        s0 = vfmaq_f32(s0, vld1q_f32(qb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1l))));
        s1 = vfmaq_f32(s1, vld1q_f32(qb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1l))));
        s2 = vfmaq_f32(s2, vld1q_f32(qb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(k1h))));
        s3 = vfmaq_f32(s3, vld1q_f32(qb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(k1h))));

        const float32x4_t sum4 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        total += k[b].d * vaddvq_f32(sum4);
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        const float* qb = q + b * 32;
        float bs = 0.0f;
        for (int j = 0; j < 32; ++j) bs += qb[j] * static_cast<float>(k[b].qs[j]);
        total += bs * k[b].d;
    }
#endif
    return total;
}

void mad_f32_q8_0_blocks(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks) {
#if defined(__ARM_NEON)
    for (int b = 0; b < n_blocks; ++b) {
        const float32x4_t sc = vdupq_n_f32(weight * v[b].d);
        float* ob = out + b * 32;
        const int8x16_t v0 = vld1q_s8(v[b].qs);
        const int8x16_t v1 = vld1q_s8(v[b].qs + 16);
        const int16x8_t v0l = vmovl_s8(vget_low_s8(v0));
        const int16x8_t v0h = vmovl_s8(vget_high_s8(v0));
        const int16x8_t v1l = vmovl_s8(vget_low_s8(v1));
        const int16x8_t v1h = vmovl_s8(vget_high_s8(v1));

        vst1q_f32(ob + 0,  vfmaq_f32(vld1q_f32(ob + 0),  sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0l)))));
        vst1q_f32(ob + 4,  vfmaq_f32(vld1q_f32(ob + 4),  sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0l)))));
        vst1q_f32(ob + 8,  vfmaq_f32(vld1q_f32(ob + 8),  sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0h)))));
        vst1q_f32(ob + 12, vfmaq_f32(vld1q_f32(ob + 12), sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0h)))));
        vst1q_f32(ob + 16, vfmaq_f32(vld1q_f32(ob + 16), sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1l)))));
        vst1q_f32(ob + 20, vfmaq_f32(vld1q_f32(ob + 20), sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1l)))));
        vst1q_f32(ob + 24, vfmaq_f32(vld1q_f32(ob + 24), sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1h)))));
        vst1q_f32(ob + 28, vfmaq_f32(vld1q_f32(ob + 28), sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1h)))));
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        const float ad = weight * v[b].d;
        float* ob = out + b * 32;
        for (int j = 0; j < 32; ++j) ob[j] += ad * static_cast<float>(v[b].qs[j]);
    }
#endif
}

} // namespace agy
