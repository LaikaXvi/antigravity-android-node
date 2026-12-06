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
#if defined(__aarch64__)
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
        workers_.emplace_back([this, tid]() {
            uint64_t my_gen = 0;
            for (;;) {
                const std::function<void(int, int)>* fn = nullptr;
                int items = 0;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_start_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                    if (stop_) return;
                    my_gen = gen_;
                    fn = cur_fn_;
                    items = cur_items_;
                }
                const int chunk = (items + n_threads_ - 1) / n_threads_;
                const int start = tid * chunk;
                const int end = std::min(items, start + chunk);
                if (start < end && fn) {
                    (*fn)(start, end);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (--active_ == 0) cv_done_.notify_one();
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++gen_;
    }
    cv_start_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::parallel_for(int n_items, const std::function<void(int, int)>& fn) {
    if (n_items <= 0) return;
    if (n_threads_ <= 1 || n_items < n_threads_ * 4) {
        fn(0, n_items);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur_fn_ = &fn;
        cur_items_ = n_items;
        active_ = n_threads_ - 1;
        ++gen_;
    }
    cv_start_.notify_all();

    const int chunk = (n_items + n_threads_ - 1) / n_threads_;
    const int end0 = std::min(n_items, chunk);
    if (end0 > 0) fn(0, end0);

    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return active_ == 0; });
}

float fp16_to_fp32(uint16_t h) {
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
}

float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void quantize_row_q8_0(const float* x, BlockQ8_0_F32* y, int k) {
    const int nb = k / 32;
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
}

namespace {

inline float dot_q4_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b  = vdupq_n_s8(8);
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const uint8_t* b0 = w_row + i * 18;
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

        sumf += static_cast<float>(vaddvq_s32(a0)) * fp16_to_fp32(dh0) * x_q8[i].d;
        sumf += static_cast<float>(vaddvq_s32(a1)) * fp16_to_fp32(dh1) * x_q8[i + 1].d;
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
        sumf += static_cast<float>(vaddvq_s32(acc)) * fp16_to_fp32(dh) * x_q8[i].d;
    }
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
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const int8x16_t w0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t w1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x_q8[i].qs));
        acc = vdotq_s32(acc, w1, vld1q_s8(x_q8[i].qs + 16));
        sumf += static_cast<float>(vaddvq_s32(acc)) * fp16_to_fp32(dh) * x_q8[i].d;
    }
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

// Fast NEON sdot Q6_K x Q8_0 kernel (10-15x faster lm_head on Bartowski Q4_0 GGUFs!)
inline float dot_q6_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t s32b = vdupq_n_s8(32);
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
            for (int l = 0; l < 32; l += 16) {
                const int is = l / 16;
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4b), vshlq_n_u8(vandq_u8(qhv, m2b), 4))), s32b);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4b), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m2b), 4))), s32b);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m2b), 4))), s32b);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4))), s32b);

                const int b0 = half * 4;
                int32_t s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xb[b0 + 0].qs + l)));
                int32_t s2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xb[b0 + 1].qs + l)));
                int32_t s3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xb[b0 + 2].qs + l)));
                int32_t s4 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xb[b0 + 3].qs + l)));

                sumf += d * (
                    static_cast<float>(s1 * sc[is + 0]) * xb[b0 + 0].d +
                    static_cast<float>(s2 * sc[is + 2]) * xb[b0 + 1].d +
                    static_cast<float>(s3 * sc[is + 4]) * xb[b0 + 2].d +
                    static_cast<float>(s4 * sc[is + 6]) * xb[b0 + 3].d
                );
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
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

// Full-FP32 Q6_K kernel (Gemma-3 outlier-safe when x_q8 == nullptr!)
inline float dot_q6_k_f32(const uint8_t* w_row, const float* x, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const float* xp = x + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumf += d * sc[is + 0] * q1 * xp[n + l +  0];
                sumf += d * sc[is + 2] * q2 * xp[n + l + 32];
                sumf += d * sc[is + 4] * q3 * xp[n + l + 64];
                sumf += d * sc[is + 6] * q4 * xp[n + l + 96];
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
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

// Full-FP32 NEON Q4_K kernel (preserves Gemma-3 BF16 outlier activations without Q8_0 clipping!)
inline float dot_q4_k_f32(const uint8_t* w_row, const float* x, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 144;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const float* xp = x + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const float32x4_t vd1 = vdupq_n_f32(d * sc1);
            const float32x4_t vm1 = vdupq_n_f32(dmin * m1);
            const float32x4_t vd2 = vdupq_n_f32(d * sc2);
            const float32x4_t vm2 = vdupq_n_f32(dmin * m2);
            for (int l = 0; l < 32; l += 4) {
                float w1[4] = {
                    static_cast<float>(q[l + 0] & 0x0F), static_cast<float>(q[l + 1] & 0x0F),
                    static_cast<float>(q[l + 2] & 0x0F), static_cast<float>(q[l + 3] & 0x0F)
                };
                float w2[4] = {
                    static_cast<float>(q[l + 0] >> 4), static_cast<float>(q[l + 1] >> 4),
                    static_cast<float>(q[l + 2] >> 4), static_cast<float>(q[l + 3] >> 4)
                };
                float32x4_t fw1 = vsubq_f32(vmulq_f32(vd1, vld1q_f32(w1)), vm1);
                float32x4_t fw2 = vsubq_f32(vmulq_f32(vd2, vld1q_f32(w2)), vm2);
                vsum = vfmaq_f32(vsum, fw1, vld1q_f32(xp + j + l));
                vsum = vfmaq_f32(vsum, fw2, vld1q_f32(xp + j + 32 + l));
            }
            q += 32;
            is += 2;
        }
    }
    sumf = vaddvq_f32(vsum);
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
        const float* xp = x + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const float d1 = d * sc1, min1 = dmin * m1;
            const float d2 = d * sc2, min2 = dmin * m2;
            for (int l = 0; l < 32; ++l) sumf += (d1 * (q[l] & 0x0F) - min1) * xp[j + l];
            for (int l = 0; l < 32; ++l) sumf += (d2 * (q[l] >> 4) - min2) * xp[j + 32 + l];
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
        case GgmlType::Q6_K: return x_q8 ? dot_q6_k_q8_0(row_ptr, x_q8, nb) : dot_q6_k_f32(row_ptr, x, nb);
        case GgmlType::Q4_K: return dot_q4_k_f32(row_ptr, x, nb);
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

    pool.parallel_for(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            y[r] = eval_row(W.type, W.data + static_cast<size_t>(r) * row_bytes, x, x_q8, cols, nb);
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

    // Crucial mobile prefill optimization: iterate rows in outer parallel loop so each weight row
    // is loaded from LPDDR5/UFS into L1 cache ONCE and reused across all B tokens!
    pool.parallel_for(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row_ptr = W.data + static_cast<size_t>(r) * row_bytes;
            for (int b = 0; b < B; ++b) {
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

void silu_mul(float* gate, const float* up, int n) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void geglu_mul(float* gate, const float* up, int n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (int i = 0; i < n; ++i) {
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

} // namespace agy
