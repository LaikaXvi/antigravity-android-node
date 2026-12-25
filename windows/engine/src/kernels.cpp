#include "kernels.hpp"
#include "simd_x86.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if defined(AGY_ARM64_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AGY_USE_NEON 1
#endif

namespace agy {

namespace {

inline void cpu_relax() {
#if defined(AGY_USE_NEON)
    asm volatile("yield" ::: "memory");
#elif defined(_WIN32)
    YieldProcessor();
#else
    std::this_thread::yield();
#endif
}

std::vector<int> detect_pinned_perf_cores(int want_threads) {
    std::vector<int> out;
#if defined(_WIN32)
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) return out;
    for (int i = 0; i < 64 && static_cast<int>(out.size()) < std::max(1, want_threads); ++i) {
        if (proc_mask & (DWORD_PTR(1) << i)) {
            out.push_back(i);
        }
    }
#elif defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return out;
    struct CoreInfo { int cpu; long max_khz; };
    std::vector<CoreInfo> infos;
    long sys_min_khz = std::numeric_limits<long>::max();
    long sys_max_khz = 0;
    for (int i = 0; i < CPU_SETSIZE && i < 64; ++i) {
        long khz = 0;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq");
        if (f.is_open()) f >> khz;
        if (khz > 0) {
            if (khz < sys_min_khz) sys_min_khz = khz;
            if (khz > sys_max_khz) sys_max_khz = khz;
        }
        if (CPU_ISSET(i, &allowed)) {
            infos.push_back({i, khz});
        }
    }
    if (infos.empty()) return out;
    // Turbo/all-core policy: pin to EVERY allowed core, fastest first.
    // The old policy silently dropped all LITTLE cores, which caps GEMV
    // (a pure memory-bandwidth workload) at big-core-only bandwidth even
    // when the caller asked for N = all cores. Little cores add 30-60%
    // more streaming bandwidth; callers that want big-only pass a smaller
    // thread count and get the fastest cores first via the sort below.
    std::vector<CoreInfo> filtered = infos;
    std::sort(filtered.begin(), filtered.end(), [](const CoreInfo& a, const CoreInfo& b) {
        if (a.max_khz != b.max_khz) return a.max_khz > b.max_khz;
        return a.cpu > b.cpu;
    });
    const int lim = std::min(std::max(1, want_threads), static_cast<int>(filtered.size()));
    for (int i = 0; i < lim; ++i) out.push_back(filtered[i].cpu);
#else
    (void)want_threads;
#endif
    return out;
}

void pin_current_thread_to_core(int core_id) {
#if defined(_WIN32)
    if (core_id < 0 || core_id >= 64) return;
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << core_id);
#elif defined(__linux__)
    if (core_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    ::sched_setaffinity(0, sizeof(set), &set);
#else
    (void)core_id;
#endif
}

} // namespace

ThreadPool::ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    pinned_cores_ = detect_pinned_perf_cores(n_threads_);
    if (!pinned_cores_.empty()) {
        n_threads_ = std::min(n_threads_, static_cast<int>(pinned_cores_.size()));
        pin_current_thread_to_core(pinned_cores_[0]);
    }
    if (n_threads_ <= 1) return;
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int tid = 1; tid < n_threads_; ++tid) {
        const int target_core = (static_cast<size_t>(tid) < pinned_cores_.size()) ? pinned_cores_[tid] : -1;
        workers_.emplace_back([this, target_core]() {
            if (target_core >= 0) pin_current_thread_to_core(target_core);
            // Long spin before parking: decode does ~200 barriers/token with
            // microsecond-scale gaps (quantize/norms between matvecs). Parking
            // on the condition variable at 2.5k spins made futex wake latency
            // a measurable fraction of every token; 30k yields (~sub-ms)
            // keeps workers hot through a token while still parking promptly
            // between turns.
            constexpr int kSpinIters = 30000;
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
        const int raw_tile = ((n_items / (n_threads_ * 8)) + 7) & ~7;
        tile = std::clamp(raw_tile, 16, 128);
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

    constexpr int kWaitSpin = 30000;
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

void quantize_row_q8_k(const float* x, BlockQ8_K* y, int k) {
    const int nb = k / 256;
#if defined(AGY_USE_NEON)
    const float32x4_t vmin = vdupq_n_f32(-127.0f);
    const float32x4_t vmax_val = vdupq_n_f32(127.0f);
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 256;
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 256; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + j + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        const float d = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        y[i].d = d;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int j = 0; j < 256; j += 16) {
            const int32x4_t q0 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 0), vid))));
            const int32x4_t q1 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 4), vid))));
            const int32x4_t q2 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 8), vid))));
            const int32x4_t q3 = vcvtnq_s32_f32(vmaxq_f32(vmin, vminq_f32(vmax_val, vmulq_f32(vld1q_f32(src + j + 12), vid))));
            const int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            const int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            const int8x16_t qv = vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23));
            vst1q_s8(y[i].qs + j, qv);
            y[i].bsums[j >> 4] = vaddlvq_s8(qv);
        }
    }
#else
    for (int i = 0; i < nb; ++i) {
        const float* src = x + i * 256;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float a = std::fabs(src[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        y[i].d = d;
        for (int j = 0; j < 16; ++j) {
            int16_t bsum = 0;
            for (int l = 0; l < 16; ++l) {
                int v = static_cast<int>(std::lrintf(src[j * 16 + l] * id));
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                y[i].qs[j * 16 + l] = static_cast<int8_t>(v);
                bsum += static_cast<int16_t>(v);
            }
            y[i].bsums[j] = bsum;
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

// ---- Ternary quantization (TQ1_0 / TQ2_0 / PTQ1_0) ----------------------
// Weight layouts follow ggml (block_tq1_0/tq2_0/ptq1_0): values in
// {-1,0,+1} scaled by a per-block fp16 scale. TQ1_0 packs 5 trits/byte
// (base-3) in staged planes; TQ2_0 packs 2 bits/element in lane planes;
// PTQ1_0 is TQ1_0 with 128-wide blocks. The loops below emit elements in
// exactly ggml's dequantize_row order, so dots match dequantized GEMV.
inline int tq_trit(uint8_t byte, int plane) {
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    const uint8_t q = static_cast<uint8_t>(byte * pow3[plane]);
    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
    return static_cast<int>(xi) - 1;
}

inline float tq_block_scale(const uint8_t* blk, int d_off) {
    uint16_t dh = 0;
    std::memcpy(&dh, blk + d_off, 2);
    return fp16_to_fp32(dh);
}

inline float dot_tq2_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    float32x4_t vf = vdupq_n_f32(0.0f);
    const uint8x16_t m2b = vdupq_n_u8(0x03);
    const int8x16_t vone = vdupq_n_s8(1);
    const int32x4_t z = vdupq_n_s32(0);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 66;
        const float d = tq_block_scale(blk, 64);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        for (int g = 0; g < 2; ++g) {
            for (int l = 0; l < 4; ++l) {
                const BlockQ8_0_F32* xqb = xb + g * 4 + l;
                const int8x16_t neg_shift = vdupq_n_s8(static_cast<int8_t>(-2 * l));
                for (int m0 = 0; m0 < 32; m0 += 16) {
                    const uint8x16_t bytes = vld1q_u8(blk + g * 32 + m0);
                    const int8x16_t w = vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes, neg_shift), m2b)), vone);
                    const int32x4_t acc = vdotq_s32(z, w, vld1q_s8(xqb->qs + m0));
                    vf = vfmaq_n_f32(vf, vcvtq_f32_s32(acc), d * xqb->d);
                }
            }
        }
    }
    sumf = vaddvq_f32(vf);
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 66;
        const float d = tq_block_scale(blk, 64);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        for (int g = 0; g < 2; ++g) {
            for (int l = 0; l < 4; ++l) {
                const BlockQ8_0_F32* xqb = xb + g * 4 + l;
                int32_t dot = 0;
                for (int m = 0; m < 32; ++m) {
                    const int q = static_cast<int>((blk[g * 32 + m] >> (l * 2)) & 3) - 1;
                    dot += q * xqb->qs[m];
                }
                sumf += d * xqb->d * static_cast<float>(dot);
            }
        }
    }
#endif
    return sumf;
}

inline float dot_tq1_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 54;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 48;
        const float d = tq_block_scale(blk, 52);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        auto seg = [&](const uint8_t* bytes, int count, int plane,
                       const BlockQ8_0_F32* xqb, int off) {
            int32_t dot = 0;
            for (int m = 0; m < count; ++m) dot += tq_trit(bytes[m], plane) * xqb->qs[off + m];
            return d * xqb->d * static_cast<float>(dot);
        };
        for (int n = 0; n < 5; ++n) sumf += seg(qs, 32, n, xb + n, 0);
        for (int n = 0; n < 5; ++n) sumf += seg(qs + 32, 16, n, xb + 5 + n / 2, (n % 2) * 16);
        for (int n = 0; n < 4; ++n) sumf += seg(qh, 4, n, xb + 7, 16 + n * 4);
    }
    return sumf;
}

inline float dot_ptq1_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + i * 28;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 24;
        const float d = tq_block_scale(blk, 26);
        const BlockQ8_0_F32* xb = x_q8 + i * 4;
        auto seg = [&](const uint8_t* bytes, int count, int plane,
                       const BlockQ8_0_F32* xqb, int off) {
            int32_t dot = 0;
            for (int m = 0; m < count; ++m) dot += tq_trit(bytes[m], plane) * xqb->qs[off + m];
            return d * xqb->d * static_cast<float>(dot);
        };
        for (int n = 0; n < 5; ++n) sumf += seg(qs, 16, n, xb + n / 2, (n % 2) * 16);
        for (int n = 0; n < 5; ++n) {
            if (n < 2) sumf += seg(qs + 16, 8, n, xb + 2, 16 + n * 8);
            else sumf += seg(qs + 16, 8, n, xb + 3, (n - 2) * 8);
        }
        for (int n = 0; n < 4; ++n) sumf += seg(qh, 2, n, xb + 3, 24 + n * 2);
    }
    return sumf;
}

// ===== Exact Ternii dense trit TQ*_128 (26 mixed-radix words per 128 weights + fp16 d) =====
// Block layout (matching Ternii ggml-common.h):
//   TQ9_128  (N=9,  W=16, 54B): fp16 d + uint16 lo[26]
//   TQ27_128 (N=27, W=24, 80B): fp16 d + uint16 lo[26] + uint8  hi[26]
//   TQ81_128 (N=81, W=32, 106B): fp16 d + uint16 lo[26] + uint16 hi[26]
// Weight j (0..127) lives in word w = j % 26, digit i = j / 26 (i in 0..4);
// slots 128,129 (i=4, w=24,25) are zero-padded (u = 0).
constexpr int kTqdNw = 26;

inline void tqd_dequantize_block(const uint8_t* blk, float* out, int N, int W) {
    uint16_t dh = 0;
    std::memcpy(&dh, blk, 2);
    const float d = fp16_to_fp32(dh);
    const int L = (N - 1) / 2;
    const uint8_t* lo_bytes = blk + 2;
    const uint8_t* hi_bytes = blk + 2 + 2 * kTqdNw;
    const uint64_t mask = (W >= 32) ? 0xFFFFFFFFull : ((1ull << W) - 1ull);
    for (int w = 0; w < kTqdNw; ++w) {
        uint16_t lo_w = 0;
        std::memcpy(&lo_w, lo_bytes + w * 2, 2);
        uint64_t t = lo_w;
        if (W == 24) {
            t |= static_cast<uint64_t>(hi_bytes[w]) << 16;
        } else if (W == 32) {
            uint16_t hi_w = 0;
            std::memcpy(&hi_w, hi_bytes + w * 2, 2);
            t |= static_cast<uint64_t>(hi_w) << 16;
        }
        for (int i = 0; i < 5; ++i) {
            t *= static_cast<uint64_t>(N);
            const int u = static_cast<int>(t >> W);
            t &= mask;
            const int j = i * kTqdNw + w;
            if (j < 128) out[j] = static_cast<float>(u - L) * d;
        }
    }
}

#ifdef AGY_USE_NEON
static const uint8_t kTqdIdxTq27[7][16] = {
    { 0, 1,16,255,  2, 3,17,255,  4, 5,18,255,  6, 7,19,255},
    { 8, 9,20,255, 10,11,21,255, 12,13,22,255, 14,15,23,255},
    { 0, 1,24,255,  2, 3,25,255,  4, 5,26,255,  6, 7,27,255},
    { 8, 9,28,255, 10,11,29,255, 12,13,30,255, 14,15,31,255},
    { 0, 1,22,255,  2, 3,23,255,  4, 5,24,255,  6, 7,25,255},
    { 8, 9,26,255, 10,11,27,255, 12,13,28,255, 14,15,29,255},
    {12,13,30,255, 14,15,31,255, 255,255,255,255, 255,255,255,255},
};
static const uint8_t kTqdIdxTq81[7][16] = {
    { 0, 1,16,17,  2, 3,18,19,  4, 5,20,21,  6, 7,22,23},
    { 8, 9,24,25, 10,11,26,27, 12,13,28,29, 14,15,30,31},
    { 0, 1,16,17,  2, 3,18,19,  4, 5,20,21,  6, 7,22,23},
    { 8, 9,24,25, 10,11,26,27, 12,13,28,29, 14,15,30,31},
    { 0, 1,16,17,  2, 3,18,19,  4, 5,20,21,  6, 7,22,23},
    { 8, 9,24,25, 10,11,26,27, 12,13,28,29, 14,15,30,31},
    {12,13,28,29, 14,15,30,31, 255,255,255,255, 255,255,255,255},
};
static const uint8_t kTqdIdxTq9[7][16] = {
    { 0, 1,255,255,  2, 3,255,255,  4, 5,255,255,  6, 7,255,255},
    { 8, 9,255,255, 10,11,255,255, 12,13,255,255, 14,15,255,255},
    { 0, 1,255,255,  2, 3,255,255,  4, 5,255,255,  6, 7,255,255},
    { 8, 9,255,255, 10,11,255,255, 12,13,255,255, 14,15,255,255},
    { 0, 1,255,255,  2, 3,255,255,  4, 5,255,255,  6, 7,255,255},
    { 8, 9,255,255, 10,11,255,255, 12,13,255,255, 14,15,255,255},
    {12,13,255,255, 14,15,255,255, 255,255,255,255, 255,255,255,255},
};

inline uint8x16_t tqd_tbl2(uint8x16_t a, uint8x16_t b, const uint8_t* idx) {
    uint8x16x2_t t = {{ a, b }};
    return vqtbl2q_u8(t, vld1q_u8(idx));
}

inline void tqd_words_neon(const uint8_t* b, uint32x4_t w[7], int W) {
    const uint8x16_t R0 = vld1q_u8(b + 2), R1 = vld1q_u8(b + 18), R2 = vld1q_u8(b + 34), R3 = vld1q_u8(b + 38);
    if (W == 24) {
        const uint8x16_t H0 = vld1q_u8(b + 54), H1 = vld1q_u8(b + 64);
        w[0] = vreinterpretq_u32_u8(tqd_tbl2(R0, H0, kTqdIdxTq27[0])); w[1] = vreinterpretq_u32_u8(tqd_tbl2(R0, H0, kTqdIdxTq27[1]));
        w[2] = vreinterpretq_u32_u8(tqd_tbl2(R1, H0, kTqdIdxTq27[2])); w[3] = vreinterpretq_u32_u8(tqd_tbl2(R1, H0, kTqdIdxTq27[3]));
        w[4] = vreinterpretq_u32_u8(tqd_tbl2(R2, H1, kTqdIdxTq27[4])); w[5] = vreinterpretq_u32_u8(tqd_tbl2(R2, H1, kTqdIdxTq27[5]));
        w[6] = vreinterpretq_u32_u8(tqd_tbl2(R3, H1, kTqdIdxTq27[6]));
    } else if (W == 32) {
        const uint8x16_t H0 = vld1q_u8(b + 54), H1 = vld1q_u8(b + 70), H2 = vld1q_u8(b + 86), H3 = vld1q_u8(b + 90);
        w[0] = vreinterpretq_u32_u8(tqd_tbl2(R0, H0, kTqdIdxTq81[0])); w[1] = vreinterpretq_u32_u8(tqd_tbl2(R0, H0, kTqdIdxTq81[1]));
        w[2] = vreinterpretq_u32_u8(tqd_tbl2(R1, H1, kTqdIdxTq81[2])); w[3] = vreinterpretq_u32_u8(tqd_tbl2(R1, H1, kTqdIdxTq81[3]));
        w[4] = vreinterpretq_u32_u8(tqd_tbl2(R2, H2, kTqdIdxTq81[4])); w[5] = vreinterpretq_u32_u8(tqd_tbl2(R2, H2, kTqdIdxTq81[5]));
        w[6] = vreinterpretq_u32_u8(tqd_tbl2(R3, H3, kTqdIdxTq81[6]));
    } else {
        w[0] = vreinterpretq_u32_u8(vqtbl1q_u8(R0, vld1q_u8(kTqdIdxTq9[0]))); w[1] = vreinterpretq_u32_u8(vqtbl1q_u8(R0, vld1q_u8(kTqdIdxTq9[1])));
        w[2] = vreinterpretq_u32_u8(vqtbl1q_u8(R1, vld1q_u8(kTqdIdxTq9[2]))); w[3] = vreinterpretq_u32_u8(vqtbl1q_u8(R1, vld1q_u8(kTqdIdxTq9[3])));
        w[4] = vreinterpretq_u32_u8(vqtbl1q_u8(R2, vld1q_u8(kTqdIdxTq9[4]))); w[5] = vreinterpretq_u32_u8(vqtbl1q_u8(R2, vld1q_u8(kTqdIdxTq9[5])));
        w[6] = vreinterpretq_u32_u8(vqtbl1q_u8(R3, vld1q_u8(kTqdIdxTq9[6])));
    }
}

inline int32_t tqd_block_dot_q8k(const uint8_t* b, const int8_t* yq, int N, int W) {
    uint32x4_t m[7];
    tqd_words_neon(b, m, W);
    const uint32x4_t z = vdupq_n_u32(0);
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    if (W < 32) {
        const uint8x16_t vN = vdupq_n_u8(static_cast<uint8_t>(N));
        uint8x16_t hp0 = vdupq_n_u8(0), hp1 = vdupq_n_u8(0);
        for (int i = 0; i < 5; ++i) {
            for (int k = 0; k < 7; ++k) m[k] = vmulq_n_u32(m[k], static_cast<uint32_t>(N));
            const uint16x8_t a0 = vuzp2q_u16(vreinterpretq_u16_u32(m[0]), vreinterpretq_u16_u32(m[1]));
            const uint16x8_t a1 = vuzp2q_u16(vreinterpretq_u16_u32(m[2]), vreinterpretq_u16_u32(m[3]));
            const uint16x8_t a2 = vuzp2q_u16(vreinterpretq_u16_u32(m[4]), vreinterpretq_u16_u32(m[5]));
            const uint16x8_t a3 = vuzp2q_u16(vreinterpretq_u16_u32(m[6]), vreinterpretq_u16_u32(z));
            const uint8x16_t h0 = (W == 24) ? vuzp2q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1))
                                            : vuzp1q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
            const uint8x16_t h1 = (W == 24) ? vuzp2q_u8(vreinterpretq_u8_u16(a2), vreinterpretq_u8_u16(a3))
                                            : vuzp1q_u8(vreinterpretq_u8_u16(a2), vreinterpretq_u8_u16(a3));
            const uint8x16_t u0 = vmlsq_u8(h0, hp0, vN);
            const uint8x16_t u1 = vmlsq_u8(h1, hp1, vN);
            hp0 = h0; hp1 = h1;
            acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(u0), vld1q_s8(yq + i * kTqdNw));
            acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(u1), vld1q_s8(yq + i * kTqdNw + 16));
        }
    } else {
        const uint32x2_t vN2 = vdup_n_u32(static_cast<uint32_t>(N));
        const uint32x4_t vN4 = vdupq_n_u32(static_cast<uint32_t>(N));
        for (int i = 0; i < 5; ++i) {
            uint32x4_t u[8];
            for (int k = 0; k < 7; ++k) {
                const uint32x4_t lo = vreinterpretq_u32_u64(vmull_u32(vget_low_u32(m[k]), vN2));
                const uint32x4_t hi = vreinterpretq_u32_u64(vmull_high_u32(m[k], vN4));
                m[k] = vuzp1q_u32(lo, hi);
                u[k] = vuzp2q_u32(lo, hi);
            }
            u[7] = z;
            const uint16x8_t a0 = vuzp1q_u16(vreinterpretq_u16_u32(u[0]), vreinterpretq_u16_u32(u[1]));
            const uint16x8_t a1 = vuzp1q_u16(vreinterpretq_u16_u32(u[2]), vreinterpretq_u16_u32(u[3]));
            const uint16x8_t a2 = vuzp1q_u16(vreinterpretq_u16_u32(u[4]), vreinterpretq_u16_u32(u[5]));
            const uint16x8_t a3 = vuzp1q_u16(vreinterpretq_u16_u32(u[6]), vreinterpretq_u16_u32(u[7]));
            const uint8x16_t u0 = vuzp1q_u8(vreinterpretq_u8_u16(a0), vreinterpretq_u8_u16(a1));
            const uint8x16_t u1 = vuzp1q_u8(vreinterpretq_u8_u16(a2), vreinterpretq_u8_u16(a3));
            acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(u0), vld1q_s8(yq + i * kTqdNw));
            acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(u1), vld1q_s8(yq + i * kTqdNw + 16));
        }
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#else
inline int32_t tqd_block_dot_q8k(const uint8_t* b, const int8_t* yq, int N, int W) {
    const uint8_t* lo_bytes = b + 2;
    const uint8_t* hi_bytes = b + 2 + 2 * kTqdNw;
    const uint64_t mask = (W >= 32) ? 0xFFFFFFFFull : ((1ull << W) - 1ull);
    int32_t s = 0;
    for (int w = 0; w < kTqdNw; ++w) {
        uint16_t lo_w = 0;
        std::memcpy(&lo_w, lo_bytes + w * 2, 2);
        uint64_t t = lo_w;
        if (W == 24) t |= static_cast<uint64_t>(hi_bytes[w]) << 16;
        else if (W == 32) {
            uint16_t hi_w = 0;
            std::memcpy(&hi_w, hi_bytes + w * 2, 2);
            t |= static_cast<uint64_t>(hi_w) << 16;
        }
        for (int i = 0; i < 5; ++i) {
            t *= static_cast<uint64_t>(N);
            const int u = static_cast<int>(t >> W);
            t &= mask;
            const int j = i * kTqdNw + w;
            if (j < 128) s += u * yq[j];
        }
    }
    return s;
}
#endif

inline float dot_tqd_q8_k(const uint8_t* w_row, const BlockQ8_K* x_q8k, int nb_256, int N, int W) {
    const size_t blk_bytes = 2u + static_cast<size_t>(kTqdNw) * static_cast<size_t>(W / 8);
    const int L = (N - 1) / 2;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb_256; ++ib) {
        float part = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk = w_row + static_cast<size_t>(2 * ib + h) * blk_bytes;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const int32_t isum = tqd_block_dot_q8k(blk, x_q8k[ib].qs + 128 * h, N, W);
            int32_t bsum = 0;
            for (int k = 0; k < 8; ++k) bsum += x_q8k[ib].bsums[8 * h + k];
            part += fp16_to_fp32(dh) * static_cast<float>(isum - L * bsum);
        }
        sumf += x_q8k[ib].d * part;
    }
    return sumf;
}

inline float dot_tqd_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb_128, int N, int W) {
    const size_t blk_bytes = 2u + static_cast<size_t>(kTqdNw) * static_cast<size_t>(W / 8);
    const int L = (N - 1) / 2;
    const uint64_t mask = (W >= 32) ? 0xFFFFFFFFull : ((1ull << W) - 1ull);
    float sumf = 0.0f;
    for (int i = 0; i < nb_128; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * blk_bytes;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t* lo_bytes = blk + 2;
        const uint8_t* hi_bytes = blk + 2 + 2 * kTqdNw;
        const BlockQ8_0_F32* xb = x_q8 + i * 4;
        int32_t dots[4] = {0, 0, 0, 0};
        for (int w = 0; w < kTqdNw; ++w) {
            uint16_t lo_w = 0;
            std::memcpy(&lo_w, lo_bytes + w * 2, 2);
            uint64_t t = lo_w;
            if (W == 24) t |= static_cast<uint64_t>(hi_bytes[w]) << 16;
            else if (W == 32) {
                uint16_t hi_w = 0;
                std::memcpy(&hi_w, hi_bytes + w * 2, 2);
                t |= static_cast<uint64_t>(hi_w) << 16;
            }
            for (int dig = 0; dig < 5; ++dig) {
                t *= static_cast<uint64_t>(N);
                const int u = static_cast<int>(t >> W);
                t &= mask;
                const int j = dig * kTqdNw + w;
                if (j < 128) dots[j >> 5] += (u - L) * xb[j >> 5].qs[j & 31];
            }
        }
        sumf += d * (xb[0].d * static_cast<float>(dots[0]) +
                     xb[1].d * static_cast<float>(dots[1]) +
                     xb[2].d * static_cast<float>(dots[2]) +
                     xb[3].d * static_cast<float>(dots[3]));
    }
    return sumf;
}

inline float dot_tq_f32(GgmlType type, const uint8_t* row_ptr, const float* x, int cols) {
    thread_local std::vector<float> buf;
    if (static_cast<int>(buf.size()) < cols) buf.resize(static_cast<size_t>(cols));
    TensorView tv{};
    tv.type = type;
    tv.data = row_ptr;
    dequantize_row(tv, 0, buf.data(), cols);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += buf[static_cast<size_t>(c)] * x[c];
    return s;
}

inline float dot_q2_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    // ggml Q2_K: scales[16] + qs[64] + fp16 d (80..81) + fp16 dmin (82..83) = 84 bytes / 256 elems
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 84;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk + 80, 2);
        std::memcpy(&dmh, blk + 82, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* q = qs + (n / 128) * 32;
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                const BlockQ8_0_F32& x0 = xb[(n + j * 32) / 32];
                const int sc0 = scales[is] & 0x0F;
                const int mn0 = scales[is] >> 4;
                ++is;
                int32_t dot0 = 0, sumx0 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = (q[l] >> shift) & 3;
                    dot0 += qv * x0.qs[l];
                    sumx0 += x0.qs[l];
                }
                const int sc1 = scales[is] & 0x0F;
                const int mn1 = scales[is] >> 4;
                ++is;
                int32_t dot1 = 0, sumx1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = (q[16 + l] >> shift) & 3;
                    dot1 += qv * x0.qs[16 + l];
                    sumx1 += x0.qs[16 + l];
                }
                sumf += x0.d * (d * static_cast<float>(sc0 * dot0 + sc1 * dot1)
                              - dmin * static_cast<float>(mn0 * sumx0 + mn1 * sumx1));
            }
        }
    }
    return sumf;
}

inline float dot_q3_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    // ggml Q3_K: hmask[32] + qs[64] + scales[12] + fp16 d (108..109) = 110 bytes / 256 elems
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 110;
        const uint8_t* hm = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* sc_raw = blk + 96;
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 108, 2);
        const float d = fp16_to_fp32(dh);

        int8_t scales[16];
        for (int j = 0; j < 4; ++j) {
            scales[j + 0]  = static_cast<int8_t>(((sc_raw[j + 0] & 0x0F) | ((sc_raw[j + 8] & 0x03) << 4)) - 32);
            scales[j + 4]  = static_cast<int8_t>(((sc_raw[j + 4] & 0x0F) | (((sc_raw[j + 8] >> 2) & 0x03) << 4)) - 32);
            scales[j + 8]  = static_cast<int8_t>(((sc_raw[j + 0] >> 4)   | (((sc_raw[j + 8] >> 4) & 0x03) << 4)) - 32);
            scales[j + 12] = static_cast<int8_t>(((sc_raw[j + 4] >> 4)   | (((sc_raw[j + 8] >> 6) & 0x03) << 4)) - 32);
        }

        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* q = qs + (n / 128) * 32;
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                const BlockQ8_0_F32& x0 = xb[(n + j * 32) / 32];
                int32_t dot0 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    dot0 += qv * x0.qs[l];
                }
                int32_t dot1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = ((q[16 + l] >> shift) & 3) - ((hm[16 + l] & m) ? 0 : 4);
                    dot1 += qv * x0.qs[16 + l];
                }
                sumf += d * x0.d * static_cast<float>(scales[is] * dot0 + scales[is + 1] * dot1);
                is += 2;
                m = static_cast<uint8_t>(m << 1);
            }
        }
    }
    return sumf;
}

inline float dot_iq4_xs_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    // ggml IQ4_XS: fp16 d (2B) + uint16 scales_h (2B) + scales_l[4] (4B) + qs[128] = 136 bytes / 256 elems
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 136;
        uint16_t dh = 0, scales_h = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&scales_h, blk + 2, 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float d = fp16_to_fp32(dh);
        const BlockQ8_0_F32* xb = x_q8 + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* q = qs + ib * 16;
            const int8_t* qx = xb[ib].qs;
            int32_t dot = 0;
            for (int l = 0; l < 16; ++l) {
                dot += kvalues_iq4nl[q[l] & 0x0F] * qx[l];
                dot += kvalues_iq4nl[q[l] >> 4]   * qx[l + 16];
            }
            sumf += dl * xb[ib].d * static_cast<float>(dot);
        }
    }
    return sumf;
}

inline float dot_q4_1_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 20;
        uint16_t dh = 0, mh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const uint8x16_t raw = vld1q_u8(blk + 4);
        const int8x16_t w_lo = vreinterpretq_s8_u8(vandq_u8(raw, m4b));
        const int8x16_t w_hi = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        const int8x16_t x_lo = vld1q_s8(x_q8[i].qs);
        const int8x16_t x_hi = vld1q_s8(x_q8[i].qs + 16);
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo);
        acc = vdotq_s32(acc, w_hi, x_hi);
        const int32_t sumi = vaddvq_s32(acc);
        const int32_t sumx = static_cast<int32_t>(vaddlvq_s8(x_lo)) + static_cast<int32_t>(vaddlvq_s8(x_hi));
        sumf += (static_cast<float>(sumi) * fp16_to_fp32(dh) + static_cast<float>(sumx) * fp16_to_fp32(mh)) * x_q8[i].d;
    }
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 20;
        uint16_t dh = 0, mh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        const float dw = fp16_to_fp32(dh);
        const float mw = fp16_to_fp32(mh);
        const uint8_t* qs = blk + 4;
        const int8_t* qx = x_q8[i].qs;
        int32_t sumi = 0;
        int32_t sumx = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = qs[j] & 0x0F;
            const int v1 = qs[j] >> 4;
            const int x0 = qx[j];
            const int x1 = qx[j + 16];
            sumi += v0 * x0 + v1 * x1;
            sumx += x0 + x1;
        }
        sumf += (static_cast<float>(sumi) * dw + static_cast<float>(sumx) * mw) * x_q8[i].d;
    }
#endif
    return sumf;
}

inline float dot_q5_0_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 22;
        uint16_t dh = 0;
        uint32_t qh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&qh, blk + 2, 4);
        const float dw = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 6;
        const int8_t* qx = x_q8[i].qs;
        int32_t sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            const int v0 = ((qs[j] & 0x0F) | xh0) - 16;
            const int v1 = ((qs[j] >> 4)   | xh1) - 16;
            sumi += v0 * qx[j] + v1 * qx[j + 16];
        }
        sumf += static_cast<float>(sumi) * dw * x_q8[i].d;
    }
    return sumf;
}

inline float dot_q5_1_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 24;
        uint16_t dh = 0, mh = 0;
        uint32_t qh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&mh, blk + 2, 2);
        std::memcpy(&qh, blk + 4, 4);
        const float dw = fp16_to_fp32(dh);
        const float mw = fp16_to_fp32(mh);
        const uint8_t* qs = blk + 8;
        const int8_t* qx = x_q8[i].qs;
        int32_t sumi = 0;
        int32_t sumx = 0;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
            const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
            const int v0 = (qs[j] & 0x0F) | xh0;
            const int v1 = (qs[j] >> 4)   | xh1;
            const int x0 = qx[j];
            const int x1 = qx[j + 16];
            sumi += v0 * x0 + v1 * x1;
            sumx += x0 + x1;
        }
        sumf += (static_cast<float>(sumi) * dw + static_cast<float>(sumx) * mw) * x_q8[i].d;
    }
    return sumf;
}

inline float dot_q5_k_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 176;
        uint16_t dh = 0, dminh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dminh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dminh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;

        int is = 0;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const float d1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float min2 = dmin * static_cast<float>(m2);
            const uint8_t* ql = qs + j * 32;
            const BlockQ8_0_F32& bx0 = x_q8[i * 8 + j * 2 + 0];
            const BlockQ8_0_F32& bx1 = x_q8[i * 8 + j * 2 + 1];
            int32_t dot0 = 0, sumx0 = 0;
            int32_t dot1 = 0, sumx1 = 0;
            for (int l = 0; l < 32; ++l) {
                const int w0 = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                const int w1 = (ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                const int x0 = bx0.qs[l];
                const int x1 = bx1.qs[l];
                dot0 += w0 * x0;
                sumx0 += x0;
                dot1 += w1 * x1;
                sumx1 += x1;
            }
            sumf += (d1 * static_cast<float>(dot0) - min1 * static_cast<float>(sumx0)) * bx0.d;
            sumf += (d2 * static_cast<float>(dot1) - min2 * static_cast<float>(sumx1)) * bx1.d;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return sumf;
}

inline float dot_iq4_nl_q8_0(const uint8_t* w_row, const BlockQ8_0_F32* x_q8, int nb) {
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    float sumf = 0.0f;
#if defined(AGY_USE_NEON)
    const int8x16_t lut = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t vfsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const uint8x16_t raw = vld1q_u8(blk + 2);
        const int8x16_t w_lo = vqtbl1q_s8(lut, vandq_u8(raw, m4b));
        const int8x16_t w_hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x_q8[i].qs));
        acc = vdotq_s32(acc, w_hi, vld1q_s8(x_q8[i].qs + 16));
        vfsum = vfmaq_n_f32(vfsum, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * x_q8[i].d);
    }
    sumf = vaddvq_f32(vfsum);
#else
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float dw = fp16_to_fp32(dh);
        const uint8_t* qs = blk + 2;
        const int8_t* qx = x_q8[i].qs;
        int32_t sumi = 0;
        for (int j = 0; j < 16; ++j) {
            sumi += kvalues_iq4nl[qs[j] & 0x0F] * qx[j];
            sumi += kvalues_iq4nl[qs[j] >> 4]   * qx[j + 16];
        }
        sumf += static_cast<float>(sumi) * dw * x_q8[i].d;
    }
#endif
    return sumf;
}

inline float eval_row(GgmlType type, const uint8_t* row_ptr, const float* x, const BlockQ8_0_F32* x_q8, int cols, int nb) {
    switch (type) {
        case GgmlType::Q4_0:   return dot_q4_0_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q4_1:   return dot_q4_1_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q5_0:   return dot_q5_0_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q5_1:   return dot_q5_1_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q8_0:   return dot_q8_0_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q2_K:   return dot_q2_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q3_K:   return dot_q3_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q4_K:   return dot_q4_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q5_K:   return dot_q5_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::Q6_K:   return dot_q6_k_q8_0(row_ptr, x_q8, nb);
        case GgmlType::IQ4_NL: return dot_iq4_nl_q8_0(row_ptr, x_q8, nb);
        case GgmlType::IQ4_XS: return dot_iq4_xs_q8_0(row_ptr, x_q8, nb);
        case GgmlType::TQ1_0:
            return x_q8 ? dot_tq1_0_q8_0(row_ptr, x_q8, nb) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::TQ2_0:
            return x_q8 ? dot_tq2_0_q8_0(row_ptr, x_q8, nb) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::TQ9_128:
            return x_q8 ? dot_tqd_q8_0(row_ptr, x_q8, nb, 9, 16) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::TQ27_128:
            return x_q8 ? dot_tqd_q8_0(row_ptr, x_q8, nb, 27, 24) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::TQ81_128:
            return x_q8 ? dot_tqd_q8_0(row_ptr, x_q8, nb, 81, 32) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::PTQ1_0:
            return x_q8 ? dot_ptq1_0_q8_0(row_ptr, x_q8, nb) : dot_tq_f32(type, row_ptr, x, cols);
        case GgmlType::F16: {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
            float s = 0.0f;
            for (int c = 0; c < cols; ++c) s += fp16_to_fp32(wp[c]) * x[c];
            return s;
        }
        case GgmlType::BF16: {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptr);
            int c = 0;
#ifdef AGY_USE_NEON
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (; c + 7 < cols; c += 8) {
                uint16x4_t b0 = vld1_u16(wp + c);
                uint16x4_t b1 = vld1_u16(wp + c + 4);
                float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(b0, 16));
                float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(b1, 16));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + c));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + c + 4));
            }
            float s = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
            float s = 0.0f;
#endif
            for (; c < cols; ++c) s += bf16_to_fp32(wp[c]) * x[c];
            return s;
        }
        case GgmlType::F32: {
            const float* wp = reinterpret_cast<const float*>(row_ptr);
            int c = 0;
#ifdef AGY_USE_NEON
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (; c + 7 < cols; c += 8) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(wp + c), vld1q_f32(x + c));
                acc1 = vfmaq_f32(acc1, vld1q_f32(wp + c + 4), vld1q_f32(x + c + 4));
            }
            float s = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
            float s = 0.0f;
#endif
            for (; c < cols; ++c) s += wp[c] * x[c];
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
    float32x4_t vg0 = vdupq_n_f32(0.0f);
    float32x4_t vg1 = vdupq_n_f32(0.0f);
    float32x4_t vg2 = vdupq_n_f32(0.0f);
    float32x4_t vg3 = vdupq_n_f32(0.0f);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
    const int32x4_t z = vdupq_n_s32(0);

    int i = 0;
    auto proc = [&](const uint8_t* blk, const int8x16_t& xlo, const int8x16_t& xhi, float xd, float32x4_t& vf) {
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const uint8x16_t qb = vld1q_u8(blk + 2);
        const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qb, m0f)), v8);
        const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), v8);
        const int32x4_t acc = vdotq_s32(vdotq_s32(z, wlo, xlo), whi, xhi);
        vf = vfmaq_n_f32(vf, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * xd);
    };

    for (; i + 1 < nb; i += 2) {
        const size_t off0 = static_cast<size_t>(i) * 18;
        const size_t off1 = off0 + 18;
        const int8x16_t x0lo = vld1q_s8(x_q8[i].qs);
        const int8x16_t x0hi = vld1q_s8(x_q8[i].qs + 16);
        const float xd0 = x_q8[i].d;
        const int8x16_t x1lo = vld1q_s8(x_q8[i + 1].qs);
        const int8x16_t x1hi = vld1q_s8(x_q8[i + 1].qs + 16);
        const float xd1 = x_q8[i + 1].d;

        proc(w0 + off0, x0lo, x0hi, xd0, vf0);
        proc(w1 + off0, x0lo, x0hi, xd0, vf1);
        proc(w2 + off0, x0lo, x0hi, xd0, vf2);
        proc(w3 + off0, x0lo, x0hi, xd0, vf3);

        proc(w0 + off1, x1lo, x1hi, xd1, vg0);
        proc(w1 + off1, x1lo, x1hi, xd1, vg1);
        proc(w2 + off1, x1lo, x1hi, xd1, vg2);
        proc(w3 + off1, x1lo, x1hi, xd1, vg3);
    }
    for (; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 18;
        const int8x16_t xlo = vld1q_s8(x_q8[i].qs);
        const int8x16_t xhi = vld1q_s8(x_q8[i].qs + 16);
        const float xd = x_q8[i].d;
        proc(w0 + off, xlo, xhi, xd, vf0);
        proc(w1 + off, xlo, xhi, xd, vf1);
        proc(w2 + off, xlo, xhi, xd, vf2);
        proc(w3 + off, xlo, xhi, xd, vf3);
    }
    o0 = vaddvq_f32(vaddq_f32(vf0, vg0));
    o1 = vaddvq_f32(vaddq_f32(vf1, vg1));
    o2 = vaddvq_f32(vaddq_f32(vf2, vg2));
    o3 = vaddvq_f32(vaddq_f32(vf3, vg3));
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
    float32x4_t vg0 = vdupq_n_f32(0.0f);
    float32x4_t vg1 = vdupq_n_f32(0.0f);
    float32x4_t vg2 = vdupq_n_f32(0.0f);
    float32x4_t vg3 = vdupq_n_f32(0.0f);
    const int32x4_t z = vdupq_n_s32(0);

    int i = 0;
    auto proc = [&](const uint8_t* blk, const int8x16_t& xlo, const int8x16_t& xhi, float xd, float32x4_t& vf) {
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const int8x16_t q0 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2));
        const int8x16_t q1 = vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18));
        const int32x4_t acc = vdotq_s32(vdotq_s32(z, q0, xlo), q1, xhi);
        vf = vfmaq_n_f32(vf, vcvtq_f32_s32(acc), fp16_to_fp32(dh) * xd);
    };

    for (; i + 1 < nb; i += 2) {
        const size_t off0 = static_cast<size_t>(i) * 34;
        const size_t off1 = off0 + 34;
        const int8x16_t x0lo = vld1q_s8(x_q8[i].qs);
        const int8x16_t x0hi = vld1q_s8(x_q8[i].qs + 16);
        const float xd0 = x_q8[i].d;
        const int8x16_t x1lo = vld1q_s8(x_q8[i + 1].qs);
        const int8x16_t x1hi = vld1q_s8(x_q8[i + 1].qs + 16);
        const float xd1 = x_q8[i + 1].d;

        proc(w0 + off0, x0lo, x0hi, xd0, vf0);
        proc(w1 + off0, x0lo, x0hi, xd0, vf1);
        proc(w2 + off0, x0lo, x0hi, xd0, vf2);
        proc(w3 + off0, x0lo, x0hi, xd0, vf3);

        proc(w0 + off1, x1lo, x1hi, xd1, vg0);
        proc(w1 + off1, x1lo, x1hi, xd1, vg1);
        proc(w2 + off1, x1lo, x1hi, xd1, vg2);
        proc(w3 + off1, x1lo, x1hi, xd1, vg3);
    }
    for (; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 34;
        const int8x16_t xlo = vld1q_s8(x_q8[i].qs);
        const int8x16_t xhi = vld1q_s8(x_q8[i].qs + 16);
        const float xd = x_q8[i].d;
        proc(w0 + off, xlo, xhi, xd, vf0);
        proc(w1 + off, xlo, xhi, xd, vf1);
        proc(w2 + off, xlo, xhi, xd, vf2);
        proc(w3 + off, xlo, xhi, xd, vf3);
    }
    o0 = vaddvq_f32(vaddq_f32(vf0, vg0));
    o1 = vaddvq_f32(vaddq_f32(vf1, vg1));
    o2 = vaddvq_f32(vaddq_f32(vf2, vg2));
    o3 = vaddvq_f32(vaddq_f32(vf3, vg3));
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
        __builtin_prefetch(blk + 630, 0, 0);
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

#if defined(AGY_USE_NEON)
inline void unpack_q4_k_scales_mins(const uint8_t* scales,
                                    uint32_t& s0123,
                                    uint32_t& s4567,
                                    uint8x8_t& mins_v) {
    uint32_t u0 = 0, u1 = 0, u2 = 0;
    std::memcpy(&u0, scales + 0, 4);
    std::memcpy(&u1, scales + 4, 4);
    std::memcpy(&u2, scales + 8, 4);
    s0123 = u0 & 0x3f3f3f3fu;
    s4567 = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const uint32_t m0123 = u1 & 0x3f3f3f3fu;
    const uint32_t m4567 = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    const uint64_t m64 = static_cast<uint64_t>(m0123) | (static_cast<uint64_t>(m4567) << 32);
    mins_v = vcreate_u8(m64);
}
#endif

inline float dot_q4_k_q8_k(const uint8_t* w_row, const BlockQ8_K* x_q8k, int nb) {
#if defined(AGY_USE_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t vf = vdupq_n_f32(0.0f);
    float ms = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 144;
        __builtin_prefetch(blk + 576, 0, 0);
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);

        uint32_t s0123 = 0, s4567 = 0;
        uint8x8_t mins_v{};
        unpack_q4_k_scales_mins(blk + 4, s0123, s4567, mins_v);

        const BlockQ8_K& xb = x_q8k[i];
        const int16x8x2_t bs2 = vld2q_s16(xb.bsums);
        const int16x8_t bs32 = vaddq_s16(bs2.val[0], bs2.val[1]);
        const int16x8_t m16 = vreinterpretq_s16_u16(vmovl_u8(mins_v));
        const int32x4_t mp0 = vmull_s16(vget_low_s16(m16), vget_low_s16(bs32));
        const int32x4_t mp1 = vmull_s16(vget_high_s16(m16), vget_high_s16(bs32));
        vf = vfmaq_n_f32(vf, vcvtq_f32_s32(vaddq_s32(mp0, mp1)), -(dmin * xb.d));

        int32x4_t isum0 = z;
        int32x4_t isum1 = z;
        const uint8_t* q = blk + 16;
        const int8_t* qx = xb.qs;
        for (int j = 0; j < 8; j += 2) {
            const uint32_t sw = (j >= 4) ? s4567 : s0123;
            const uint32_t shift = static_cast<uint32_t>(j & 3) * 8u;
            const int32_t sc0 = static_cast<int32_t>((sw >> shift) & 0xFFu);
            const int32_t sc1 = static_cast<int32_t>((sw >> (shift + 8u)) & 0xFFu);
            const uint8x16_t qa = vld1q_u8(q);
            const uint8x16_t qb = vld1q_u8(q + 16);
            const int32x4_t a0 = vdotq_s32(
                vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(qa, m4b)), vld1q_s8(qx)),
                vreinterpretq_s8_u8(vandq_u8(qb, m4b)), vld1q_s8(qx + 16));
            const int32x4_t a1 = vdotq_s32(
                vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)), vld1q_s8(qx + 32)),
                vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), vld1q_s8(qx + 48));
            isum0 = vmlaq_n_s32(isum0, a0, sc0);
            isum1 = vmlaq_n_s32(isum1, a1, sc1);
            q += 32;
            qx += 64;
        }
        vf = vfmaq_n_f32(vf, vcvtq_f32_s32(vaddq_s32(isum0, isum1)), d * xb.d);
    }
    return vaddvq_f32(vf) + ms;
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 144;
        __builtin_prefetch(blk + 288, 0, 0);
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const BlockQ8_K& xb = x_q8k[i];
        int32_t isum = 0, msum = 0;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(j + 0, scales, sc1, m1);
            get_scale_min_k4(j + 1, scales, sc2, m2);
            int32_t d1 = 0, d2 = 0;
            for (int l = 0; l < 32; ++l) {
                d1 += (q[l] & 0x0F) * xb.qs[j * 32 + l];
                d2 += (q[l] >> 4)   * xb.qs[(j + 1) * 32 + l];
            }
            isum += d1 * sc1 + d2 * sc2;
            msum += m1 * (xb.bsums[j * 2] + xb.bsums[j * 2 + 1]) +
                    m2 * (xb.bsums[j * 2 + 2] + xb.bsums[j * 2 + 3]);
            q += 32;
        }
        sumf += (d * static_cast<float>(isum) - dmin * static_cast<float>(msum)) * xb.d;
    }
    return sumf;
#endif
}

inline void dot4_q4_k_q8_k(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_K* x_q8k,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 144;
        const uint8_t* blks[4] = {w0 + off, w1 + off, w2 + off, w3 + off};
        __builtin_prefetch(blks[0] + 576, 0, 0);
        __builtin_prefetch(blks[1] + 576, 0, 0);
        __builtin_prefetch(blks[2] + 576, 0, 0);
        __builtin_prefetch(blks[3] + 576, 0, 0);
        const BlockQ8_K& xb = x_q8k[i];
        const float xd = xb.d;
        const int16x8x2_t bs2 = vld2q_s16(xb.bsums);
        const int16x8_t bs32 = vaddq_s16(bs2.val[0], bs2.val[1]);

        float d_arr[4];
        uint32_t s0123[4], s4567[4];
        for (int r = 0; r < 4; ++r) {
            uint16_t dh = 0, dmh = 0;
            std::memcpy(&dh, blks[r], 2);
            std::memcpy(&dmh, blks[r] + 2, 2);
            d_arr[r] = fp16_to_fp32(dh) * xd;
            const float dm = fp16_to_fp32(dmh) * xd;
            uint8x8_t mins_v{};
            unpack_q4_k_scales_mins(blks[r] + 4, s0123[r], s4567[r], mins_v);
            const int16x8_t m16 = vreinterpretq_s16_u16(vmovl_u8(mins_v));
            const int32x4_t mp0 = vmull_s16(vget_low_s16(m16), vget_low_s16(bs32));
            const int32x4_t mp1 = vmull_s16(vget_high_s16(m16), vget_high_s16(bs32));
            vf[r] = vfmaq_n_f32(vf[r], vcvtq_f32_s32(vaddq_s32(mp0, mp1)), -dm);
        }

        int32x4_t isum0[4] = {z, z, z, z};
        int32x4_t isum1[4] = {z, z, z, z};
        for (int j = 0; j < 8; j += 2) {
            const int8_t* qx = xb.qs + j * 32;
            const int8x16_t x0a = vld1q_s8(qx + 0);
            const int8x16_t x0b = vld1q_s8(qx + 16);
            const int8x16_t x1a = vld1q_s8(qx + 32);
            const int8x16_t x1b = vld1q_s8(qx + 48);
            const size_t qoff = 16 + static_cast<size_t>(j) * 16;
            const uint32_t shift = static_cast<uint32_t>(j & 3) * 8u;
            const bool hi_half = (j >= 4);

            for (int r = 0; r < 4; ++r) {
                const uint32_t sw = hi_half ? s4567[r] : s0123[r];
                const int32_t sc0 = static_cast<int32_t>((sw >> shift) & 0xFFu);
                const int32_t sc1 = static_cast<int32_t>((sw >> (shift + 8u)) & 0xFFu);
                const uint8_t* q = blks[r] + qoff;
                const uint8x16_t qa = vld1q_u8(q);
                const uint8x16_t qb = vld1q_u8(q + 16);
                const int32x4_t a0 = vdotq_s32(
                    vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(qa, m0f)), x0a),
                    vreinterpretq_s8_u8(vandq_u8(qb, m0f)), x0b);
                const int32x4_t a1 = vdotq_s32(
                    vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)), x1a),
                    vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), x1b);
                isum0[r] = vmlaq_n_s32(isum0[r], a0, sc0);
                isum1[r] = vmlaq_n_s32(isum1[r], a1, sc1);
            }
        }
        for (int r = 0; r < 4; ++r) {
            vf[r] = vfmaq_n_f32(vf[r], vcvtq_f32_s32(vaddq_s32(isum0[r], isum1[r])), d_arr[r]);
        }
    }
    o0 = vaddvq_f32(vf[0]);
    o1 = vaddvq_f32(vf[1]);
    o2 = vaddvq_f32(vf[2]);
    o3 = vaddvq_f32(vf[3]);
#else
    o0 = dot_q4_k_q8_k(w0, x_q8k, nb);
    o1 = dot_q4_k_q8_k(w1, x_q8k, nb);
    o2 = dot_q4_k_q8_k(w2, x_q8k, nb);
    o3 = dot_q4_k_q8_k(w3, x_q8k, nb);
#endif
}

inline void dot_q4_k_q8_k_4tok(const uint8_t* w,
                               const BlockQ8_K* x0,
                               const BlockQ8_K* x1,
                               const BlockQ8_K* x2,
                               const BlockQ8_K* x3,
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
        __builtin_prefetch(blk + 576, 0, 0);
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);

        uint32_t s0123 = 0, s4567 = 0;
        uint8x8_t mins_v{};
        unpack_q4_k_scales_mins(blk + 4, s0123, s4567, mins_v);
        const int16x8_t m16 = vreinterpretq_s16_u16(vmovl_u8(mins_v));

        const BlockQ8_K* xb[4] = {x0 + i, x1 + i, x2 + i, x3 + i};
        for (int t = 0; t < 4; ++t) {
            const int16x8x2_t bs2 = vld2q_s16(xb[t]->bsums);
            const int16x8_t bs32 = vaddq_s16(bs2.val[0], bs2.val[1]);
            const int32x4_t mp0 = vmull_s16(vget_low_s16(m16), vget_low_s16(bs32));
            const int32x4_t mp1 = vmull_s16(vget_high_s16(m16), vget_high_s16(bs32));
            ms[t] -= dmin * xb[t]->d * static_cast<float>(vaddvq_s32(vaddq_s32(mp0, mp1)));
        }

        int32x4_t isum0[4] = {z, z, z, z};
        int32x4_t isum1[4] = {z, z, z, z};
        const uint8_t* q = blk + 16;
        for (int j = 0; j < 8; j += 2) {
            const uint8x16_t qa = vld1q_u8(q);
            const uint8x16_t qb = vld1q_u8(q + 16);
            const int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, m0f));
            const int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, m0f));
            const int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
            const int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
            const uint32_t sw = (j >= 4) ? s4567 : s0123;
            const uint32_t shift = static_cast<uint32_t>(j & 3) * 8u;
            const int32_t sc0 = static_cast<int32_t>((sw >> shift) & 0xFFu);
            const int32_t sc1 = static_cast<int32_t>((sw >> (shift + 8u)) & 0xFFu);
            const int qoff = j * 32;
            for (int t = 0; t < 4; ++t) {
                const int8_t* qx = xb[t]->qs + qoff;
                const int32x4_t a0 = vdotq_s32(vdotq_s32(z, loa, vld1q_s8(qx + 0)),  lob, vld1q_s8(qx + 16));
                const int32x4_t a1 = vdotq_s32(vdotq_s32(z, hia, vld1q_s8(qx + 32)), hib, vld1q_s8(qx + 48));
                isum0[t] = vmlaq_n_s32(isum0[t], a0, sc0);
                isum1[t] = vmlaq_n_s32(isum1[t], a1, sc1);
            }
            q += 32;
        }
        for (int t = 0; t < 4; ++t) {
            vf[t] = vfmaq_n_f32(vf[t], vcvtq_f32_s32(vaddq_s32(isum0[t], isum1[t])), d * xb[t]->d);
        }
    }
    o0 = vaddvq_f32(vf[0]) + ms[0];
    o1 = vaddvq_f32(vf[1]) + ms[1];
    o2 = vaddvq_f32(vf[2]) + ms[2];
    o3 = vaddvq_f32(vf[3]) + ms[3];
#else
    o0 = dot_q4_k_q8_k(w, x0, nb);
    o1 = dot_q4_k_q8_k(w, x1, nb);
    o2 = dot_q4_k_q8_k(w, x2, nb);
    o3 = dot_q4_k_q8_k(w, x3, nb);
#endif
}

inline float dot_q6_k_q8_k(const uint8_t* w_row, const BlockQ8_K* x_q8k, int nb) {
#if defined(AGY_USE_NEON)
    const uint8x16_t m6b = vdupq_n_u8(0x3F);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);
    float32x4_t vf = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 210;
        __builtin_prefetch(blk + 630, 0, 0);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const BlockQ8_K& xb = x_q8k[i];

        int32x4_t isum0 = z;
        int32x4_t isum1 = z;
        for (int half = 0; half < 2; ++half) {
            const int8_t* qx = xb.qs + half * 128;
            for (int l = 0; l < 32; l += 16) {
                const int is = l >> 4;
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql0, qhv, 4), m6b)), c32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql1, vshrq_n_u8(qhv, 2), 4), m6b)), c32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(vshrq_n_u8(ql0, 4), vshrq_n_u8(qhv, 4), 4), m6b)), c32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(qhv, 6), 4)), c32);

                isum0 = vmlaq_n_s32(isum0, vdotq_s32(z, q1, vld1q_s8(qx + 0 + l)),  static_cast<int32_t>(sc[is + 0]));
                isum1 = vmlaq_n_s32(isum1, vdotq_s32(z, q2, vld1q_s8(qx + 32 + l)), static_cast<int32_t>(sc[is + 2]));
                isum0 = vmlaq_n_s32(isum0, vdotq_s32(z, q3, vld1q_s8(qx + 64 + l)), static_cast<int32_t>(sc[is + 4]));
                isum1 = vmlaq_n_s32(isum1, vdotq_s32(z, q4, vld1q_s8(qx + 96 + l)), static_cast<int32_t>(sc[is + 6]));
            }
            ql += 64; qh += 32; sc += 8;
        }
        vf = vfmaq_n_f32(vf, vcvtq_f32_s32(vaddq_s32(isum0, isum1)), d * xb.d);
    }
    return vaddvq_f32(vf);
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w_row + static_cast<size_t>(i) * 210;
        __builtin_prefetch(blk + 630, 0, 0);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const BlockQ8_K& xb = x_q8k[i];
        int32_t isum = 0;
        for (int half = 0; half < 2; ++half) {
            const int8_t* qx = xb.qs + half * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                isum += q1 * sc[is + 0] * qx[l + 0] +
                        q2 * sc[is + 2] * qx[l + 32] +
                        q3 * sc[is + 4] * qx[l + 64] +
                        q4 * sc[is + 6] * qx[l + 96];
            }
            ql += 64; qh += 32; sc += 8;
        }
        sumf += d * xb.d * static_cast<float>(isum);
    }
    return sumf;
#endif
}

inline void dot4_q6_k_q8_k(const uint8_t* w0,
                           const uint8_t* w1,
                           const uint8_t* w2,
                           const uint8_t* w3,
                           const BlockQ8_K* x_q8k,
                           int nb,
                           float& o0,
                           float& o1,
                           float& o2,
                           float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    const uint8x16_t m6b = vdupq_n_u8(0x3F);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const size_t off = static_cast<size_t>(i) * 210;
        const uint8_t* b[4] = {w0 + off, w1 + off, w2 + off, w3 + off};
        __builtin_prefetch(b[0] + 630, 0, 0);
        __builtin_prefetch(b[1] + 630, 0, 0);
        __builtin_prefetch(b[2] + 630, 0, 0);
        __builtin_prefetch(b[3] + 630, 0, 0);
        const BlockQ8_K& xb = x_q8k[i];
        const float xd = xb.d;

        float d[4];
        const uint8_t* ql[4];
        const uint8_t* qh[4];
        const int8_t* sc[4];
        for (int r = 0; r < 4; ++r) {
            uint16_t dh = 0;
            std::memcpy(&dh, b[r] + 208, 2);
            d[r] = fp16_to_fp32(dh) * xd;
            ql[r] = b[r];
            qh[r] = b[r] + 128;
            sc[r] = reinterpret_cast<const int8_t*>(b[r] + 192);
        }

        int32x4_t isum0[4] = {z, z, z, z};
        int32x4_t isum1[4] = {z, z, z, z};
        for (int half = 0; half < 2; ++half) {
            const int8_t* qx = xb.qs + half * 128;
            for (int l = 0; l < 32; l += 16) {
                const int is = l >> 4;
                const int8x16_t x0 = vld1q_s8(qx + 0 + l);
                const int8x16_t x1 = vld1q_s8(qx + 32 + l);
                const int8x16_t x2 = vld1q_s8(qx + 64 + l);
                const int8x16_t x3 = vld1q_s8(qx + 96 + l);

                for (int r = 0; r < 4; ++r) {
                    const uint8x16_t ql0 = vld1q_u8(ql[r] + l);
                    const uint8x16_t ql1 = vld1q_u8(ql[r] + 32 + l);
                    const uint8x16_t qhv = vld1q_u8(qh[r] + l);

                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql0, qhv, 4), m6b)), c32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql1, vshrq_n_u8(qhv, 2), 4), m6b)), c32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(vshrq_n_u8(ql0, 4), vshrq_n_u8(qhv, 4), 4), m6b)), c32);
                    const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(qhv, 6), 4)), c32);

                    const int8_t* sr = sc[r];
                    isum0[r] = vmlaq_n_s32(isum0[r], vdotq_s32(z, q1, x0), static_cast<int32_t>(sr[is + 0]));
                    isum1[r] = vmlaq_n_s32(isum1[r], vdotq_s32(z, q2, x1), static_cast<int32_t>(sr[is + 2]));
                    isum0[r] = vmlaq_n_s32(isum0[r], vdotq_s32(z, q3, x2), static_cast<int32_t>(sr[is + 4]));
                    isum1[r] = vmlaq_n_s32(isum1[r], vdotq_s32(z, q4, x3), static_cast<int32_t>(sr[is + 6]));
                }
            }
            for (int r = 0; r < 4; ++r) {
                ql[r] += 64;
                qh[r] += 32;
                sc[r] += 8;
            }
        }
        for (int r = 0; r < 4; ++r) {
            vf[r] = vfmaq_n_f32(vf[r], vcvtq_f32_s32(vaddq_s32(isum0[r], isum1[r])), d[r]);
        }
    }
    o0 = vaddvq_f32(vf[0]);
    o1 = vaddvq_f32(vf[1]);
    o2 = vaddvq_f32(vf[2]);
    o3 = vaddvq_f32(vf[3]);
#else
    o0 = dot_q6_k_q8_k(w0, x_q8k, nb);
    o1 = dot_q6_k_q8_k(w1, x_q8k, nb);
    o2 = dot_q6_k_q8_k(w2, x_q8k, nb);
    o3 = dot_q6_k_q8_k(w3, x_q8k, nb);
#endif
}

inline void dot_q6_k_q8_k_4tok(const uint8_t* w,
                               const BlockQ8_K* x0,
                               const BlockQ8_K* x1,
                               const BlockQ8_K* x2,
                               const BlockQ8_K* x3,
                               int nb,
                               float& o0,
                               float& o1,
                               float& o2,
                               float& o3) {
#if defined(AGY_USE_NEON)
    float32x4_t vf[4] = {
        vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)
    };
    const uint8x16_t m6b = vdupq_n_u8(0x3F);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);

    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = w + static_cast<size_t>(i) * 210;
        __builtin_prefetch(blk + 630, 0, 0);
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const BlockQ8_K* xb[4] = {x0 + i, x1 + i, x2 + i, x3 + i};

        int32x4_t isum0[4] = {z, z, z, z};
        int32x4_t isum1[4] = {z, z, z, z};
        for (int half = 0; half < 2; ++half) {
            const int h_off = half * 128;
            for (int l = 0; l < 32; l += 16) {
                const int is = l >> 4;
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + 32 + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);

                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql0, qhv, 4), m6b)), c32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql1, vshrq_n_u8(qhv, 2), 4), m6b)), c32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(vshrq_n_u8(ql0, 4), vshrq_n_u8(qhv, 4), 4), m6b)), c32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(qhv, 6), 4)), c32);

                const int32_t s0 = static_cast<int32_t>(sc[is + 0]);
                const int32_t s2 = static_cast<int32_t>(sc[is + 2]);
                const int32_t s4 = static_cast<int32_t>(sc[is + 4]);
                const int32_t s6 = static_cast<int32_t>(sc[is + 6]);

                for (int t = 0; t < 4; ++t) {
                    const int8_t* qx = xb[t]->qs + h_off + l;
                    isum0[t] = vmlaq_n_s32(isum0[t], vdotq_s32(z, q1, vld1q_s8(qx + 0)),  s0);
                    isum1[t] = vmlaq_n_s32(isum1[t], vdotq_s32(z, q2, vld1q_s8(qx + 32)), s2);
                    isum0[t] = vmlaq_n_s32(isum0[t], vdotq_s32(z, q3, vld1q_s8(qx + 64)), s4);
                    isum1[t] = vmlaq_n_s32(isum1[t], vdotq_s32(z, q4, vld1q_s8(qx + 96)), s6);
                }
            }
            ql += 64; qh += 32; sc += 8;
        }
        for (int t = 0; t < 4; ++t) {
            vf[t] = vfmaq_n_f32(vf[t], vcvtq_f32_s32(vaddq_s32(isum0[t], isum1[t])), d * xb[t]->d);
        }
    }
    o0 = vaddvq_f32(vf[0]);
    o1 = vaddvq_f32(vf[1]);
    o2 = vaddvq_f32(vf[2]);
    o3 = vaddvq_f32(vf[3]);
#else
    o0 = dot_q6_k_q8_k(w, x0, nb);
    o1 = dot_q6_k_q8_k(w, x1, nb);
    o2 = dot_q6_k_q8_k(w, x2, nb);
    o3 = dot_q6_k_q8_k(w, x3, nb);
#endif
}

inline void dot4x4_q4_k_q8_k(const uint8_t* w_base,
                             size_t row_bytes,
                             const BlockQ8_K* x0,
                             const BlockQ8_K* x1,
                             const BlockQ8_K* x2,
                             const BlockQ8_K* x3,
                             int nb,
                             float (&out)[4][4]) {
#if defined(AGY_USE_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int32x4_t z = vdupq_n_s32(0);

    // Process 4 rows as two 2x4 tiles: vf[2][4] + isum[2][4] = 16 NEON regs,
    // leaving 16 registers free for unpacking and dot-product temporaries.
    for (int rb = 0; rb < 4; rb += 2) {
        float32x4_t vf[2][4];
        float32x4_t ms_v[2][4];
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < 4; ++t) {
                vf[r][t] = vdupq_n_f32(0.0f);
                ms_v[r][t] = vdupq_n_f32(0.0f);
            }
        }
        const uint8_t* rbase0 = w_base + static_cast<size_t>(rb + 0) * row_bytes;
        const uint8_t* rbase1 = w_base + static_cast<size_t>(rb + 1) * row_bytes;

        for (int i = 0; i < nb; ++i) {
            const size_t off = static_cast<size_t>(i) * 144;
            const uint8_t* blks[2] = {rbase0 + off, rbase1 + off};
            __builtin_prefetch(blks[0] + 576, 0, 0);
            __builtin_prefetch(blks[1] + 576, 0, 0);

            const BlockQ8_K* xb[4] = {x0 + i, x1 + i, x2 + i, x3 + i};
            int16x8_t bs32[4];
            for (int t = 0; t < 4; ++t) {
                const int16x8x2_t bs2 = vld2q_s16(xb[t]->bsums);
                bs32[t] = vaddq_s16(bs2.val[0], bs2.val[1]);
            }

            float d_arr[2];
            uint32_t s0123[2], s4567[2];
            for (int r = 0; r < 2; ++r) {
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blks[r], 2);
                std::memcpy(&dmh, blks[r] + 2, 2);
                d_arr[r] = fp16_to_fp32(dh);
                const float dm = fp16_to_fp32(dmh);
                uint8x8_t mins_v{};
                unpack_q4_k_scales_mins(blks[r] + 4, s0123[r], s4567[r], mins_v);
                const int16x8_t m16 = vreinterpretq_s16_u16(vmovl_u8(mins_v));
                for (int t = 0; t < 4; ++t) {
                    const int32x4_t mp0 = vmull_s16(vget_low_s16(m16), vget_low_s16(bs32[t]));
                    const int32x4_t mp1 = vmull_s16(vget_high_s16(m16), vget_high_s16(bs32[t]));
                    ms_v[r][t] = vfmaq_n_f32(ms_v[r][t], vcvtq_f32_s32(vaddq_s32(mp0, mp1)), dm * xb[t]->d);
                }
            }

            int32x4_t isum[2][4];
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < 4; ++t) isum[r][t] = z;
            }
            for (int j = 0; j < 8; j += 2) {
                const size_t qoff = 16 + static_cast<size_t>(j) * 16;
                const int xoff = j * 32;
                const uint32_t shift = static_cast<uint32_t>(j & 3) * 8u;
                const bool hi_half = (j >= 4);
                for (int r = 0; r < 2; ++r) {
                    const uint32_t sw = hi_half ? s4567[r] : s0123[r];
                    const int32_t sc0 = static_cast<int32_t>((sw >> shift) & 0xFFu);
                    const int32_t sc1 = static_cast<int32_t>((sw >> (shift + 8u)) & 0xFFu);
                    const uint8_t* q = blks[r] + qoff;
                    const uint8x16_t qa = vld1q_u8(q);
                    const uint8x16_t qb = vld1q_u8(q + 16);
                    const int8x16_t loa = vreinterpretq_s8_u8(vandq_u8(qa, m0f));
                    const int8x16_t lob = vreinterpretq_s8_u8(vandq_u8(qb, m0f));
                    const int8x16_t hia = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
                    const int8x16_t hib = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
                    for (int t = 0; t < 4; ++t) {
                        const int8_t* qx = xb[t]->qs + xoff;
                        const int32x4_t a0 = vdotq_s32(vdotq_s32(z, loa, vld1q_s8(qx + 0)),  lob, vld1q_s8(qx + 16));
                        const int32x4_t a1 = vdotq_s32(vdotq_s32(z, hia, vld1q_s8(qx + 32)), hib, vld1q_s8(qx + 48));
                        int32x4_t acc = vmlaq_n_s32(isum[r][t], a0, sc0);
                        isum[r][t] = vmlaq_n_s32(acc, a1, sc1);
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < 4; ++t) {
                    vf[r][t] = vfmaq_n_f32(vf[r][t], vcvtq_f32_s32(isum[r][t]), d_arr[r] * xb[t]->d);
                }
            }
        }
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < 4; ++t) {
                out[rb + r][t] = vaddvq_f32(vsubq_f32(vf[r][t], ms_v[r][t]));
            }
        }
    }
#else
    for (int r = 0; r < 4; ++r) {
        const uint8_t* rp = w_base + static_cast<size_t>(r) * row_bytes;
        dot_q4_k_q8_k_4tok(rp, x0, x1, x2, x3, nb, out[r][0], out[r][1], out[r][2], out[r][3]);
    }
#endif
}

inline void dot4x4_q6_k_q8_k(const uint8_t* w_base,
                             size_t row_bytes,
                             const BlockQ8_K* x0,
                             const BlockQ8_K* x1,
                             const BlockQ8_K* x2,
                             const BlockQ8_K* x3,
                             int nb,
                             float (&out)[4][4]) {
#if defined(AGY_USE_NEON)
    const uint8x16_t m6b = vdupq_n_u8(0x3F);
    const int8x16_t c32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);

    // Process 4 rows as two 2x4 tiles: vf[2][4] + isum[2][4] = 16 NEON regs,
    // leaving 16 registers free for unpacking and dot-product temporaries.
    for (int rb = 0; rb < 4; rb += 2) {
        float32x4_t vf[2][4];
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < 4; ++t) vf[r][t] = vdupq_n_f32(0.0f);
        }
        const uint8_t* rbase0 = w_base + static_cast<size_t>(rb + 0) * row_bytes;
        const uint8_t* rbase1 = w_base + static_cast<size_t>(rb + 1) * row_bytes;

        for (int i = 0; i < nb; ++i) {
            const size_t off = static_cast<size_t>(i) * 210;
            const uint8_t* b[2] = {rbase0 + off, rbase1 + off};
            float d[2];
            const uint8_t* ql[2];
            const uint8_t* qh[2];
            const int8_t* sc[2];
            for (int r = 0; r < 2; ++r) {
                __builtin_prefetch(b[r] + 630, 0, 0);
                uint16_t dh = 0;
                std::memcpy(&dh, b[r] + 208, 2);
                d[r] = fp16_to_fp32(dh);
                ql[r] = b[r];
                qh[r] = b[r] + 128;
                sc[r] = reinterpret_cast<const int8_t*>(b[r] + 192);
            }
            const BlockQ8_K* xb[4] = {x0 + i, x1 + i, x2 + i, x3 + i};

            int32x4_t isum[2][4];
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < 4; ++t) isum[r][t] = z;
            }
            for (int half = 0; half < 2; ++half) {
                const int h_off = half * 128;
                for (int l = 0; l < 32; l += 16) {
                    const int is = l >> 4;
                    for (int r = 0; r < 2; ++r) {
                        const uint8x16_t ql0 = vld1q_u8(ql[r] + l);
                        const uint8x16_t ql1 = vld1q_u8(ql[r] + 32 + l);
                        const uint8x16_t qhv = vld1q_u8(qh[r] + l);

                        const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql0, qhv, 4), m6b)), c32);
                        const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(ql1, vshrq_n_u8(qhv, 2), 4), m6b)), c32);
                        const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vsliq_n_u8(vshrq_n_u8(ql0, 4), vshrq_n_u8(qhv, 4), 4), m6b)), c32);
                        const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(qhv, 6), 4)), c32);

                        const int8_t* sr = sc[r];
                        const int32_t s0 = static_cast<int32_t>(sr[is + 0]);
                        const int32_t s2 = static_cast<int32_t>(sr[is + 2]);
                        const int32_t s4 = static_cast<int32_t>(sr[is + 4]);
                        const int32_t s6 = static_cast<int32_t>(sr[is + 6]);

                        for (int t = 0; t < 4; ++t) {
                            const int8_t* qx = xb[t]->qs + h_off + l;
                            int32x4_t acc = isum[r][t];
                            acc = vmlaq_n_s32(acc, vdotq_s32(z, q1, vld1q_s8(qx + 0)),  s0);
                            acc = vmlaq_n_s32(acc, vdotq_s32(z, q2, vld1q_s8(qx + 32)), s2);
                            acc = vmlaq_n_s32(acc, vdotq_s32(z, q3, vld1q_s8(qx + 64)), s4);
                            isum[r][t] = vmlaq_n_s32(acc, vdotq_s32(z, q4, vld1q_s8(qx + 96)), s6);
                        }
                    }
                }
                for (int r = 0; r < 2; ++r) {
                    ql[r] += 64;
                    qh[r] += 32;
                    sc[r] += 8;
                }
            }
            for (int r = 0; r < 2; ++r) {
                for (int t = 0; t < 4; ++t) {
                    vf[r][t] = vfmaq_n_f32(vf[r][t], vcvtq_f32_s32(isum[r][t]), d[r] * xb[t]->d);
                }
            }
        }
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < 4; ++t) {
                out[rb + r][t] = vaddvq_f32(vf[r][t]);
            }
        }
    }
#else
    for (int r = 0; r < 4; ++r) {
        const uint8_t* rp = w_base + static_cast<size_t>(r) * row_bytes;
        dot_q6_k_q8_k_4tok(rp, x0, x1, x2, x3, nb, out[r][0], out[r][1], out[r][2], out[r][3]);
    }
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
        case GgmlType::TQ2_0: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 66;
                const float d = tq_block_scale(blk, 64);
                float* out = dst + i * 256;
                for (int g = 0; g < 2; ++g) {
                    for (int l = 0; l < 4; ++l) {
                        for (int m = 0; m < 32; ++m) {
                            const int q = static_cast<int>((blk[g * 32 + m] >> (l * 2)) & 3) - 1;
                            out[g * 128 + l * 32 + m] = static_cast<float>(q) * d;
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::TQ1_0: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 54;
                const uint8_t* qs = blk;
                const uint8_t* qh = blk + 48;
                const float d = tq_block_scale(blk, 52);
                float* out = dst + i * 256;
                for (int n = 0; n < 5; ++n)
                    for (int m = 0; m < 32; ++m) out[n * 32 + m] = static_cast<float>(tq_trit(qs[m], n)) * d;
                for (int n = 0; n < 5; ++n)
                    for (int m = 0; m < 16; ++m) out[160 + n * 16 + m] = static_cast<float>(tq_trit(qs[32 + m], n)) * d;
                for (int n = 0; n < 4; ++n)
                    for (int j = 0; j < 4; ++j) out[240 + n * 4 + j] = static_cast<float>(tq_trit(qh[j], n)) * d;
            }
            return;
        }
        case GgmlType::PTQ1_0: {
            const int nb = cols / 128;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + i * 28;
                const uint8_t* qs = blk;
                const uint8_t* qh = blk + 24;
                const float d = tq_block_scale(blk, 26);
                float* out = dst + i * 128;
                for (int n = 0; n < 5; ++n)
                    for (int m = 0; m < 16; ++m) out[n * 16 + m] = static_cast<float>(tq_trit(qs[m], n)) * d;
                for (int n = 0; n < 5; ++n)
                    for (int m = 0; m < 8; ++m) out[80 + n * 8 + m] = static_cast<float>(tq_trit(qs[16 + m], n)) * d;
                for (int n = 0; n < 4; ++n)
                    for (int j = 0; j < 2; ++j) out[120 + n * 2 + j] = static_cast<float>(tq_trit(qh[j], n)) * d;
            }
            return;
        }
        case GgmlType::TQ9_128: {
            const int nb = cols / 128;
            for (int i = 0; i < nb; ++i) tqd_dequantize_block(src + static_cast<size_t>(i) * 54, dst + i * 128, 9, 16);
            return;
        }
        case GgmlType::TQ27_128: {
            const int nb = cols / 128;
            for (int i = 0; i < nb; ++i) tqd_dequantize_block(src + static_cast<size_t>(i) * 80, dst + i * 128, 27, 24);
            return;
        }
        case GgmlType::TQ81_128: {
            const int nb = cols / 128;
            for (int i = 0; i < nb; ++i) tqd_dequantize_block(src + static_cast<size_t>(i) * 106, dst + i * 128, 81, 32);
            return;
        }
        case GgmlType::Q2_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 84;
                const uint8_t* scales = blk;
                const uint8_t* qs = blk + 16;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk + 80, 2);
                std::memcpy(&dmh, blk + 82, 2);
                const float d = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dmh);
                float* out = dst + i * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* q = qs + (n / 128) * 32;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = j * 2;
                        const float dl0 = d * static_cast<float>(scales[is] & 0x0F);
                        const float ml0 = dmin * static_cast<float>(scales[is] >> 4);
                        ++is;
                        for (int l = 0; l < 16; ++l) out[n + j * 32 + l] = dl0 * static_cast<float>((q[l] >> shift) & 3) - ml0;
                        const float dl1 = d * static_cast<float>(scales[is] & 0x0F);
                        const float ml1 = dmin * static_cast<float>(scales[is] >> 4);
                        ++is;
                        for (int l = 0; l < 16; ++l) out[n + j * 32 + 16 + l] = dl1 * static_cast<float>((q[16 + l] >> shift) & 3) - ml1;
                    }
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 110;
                const uint8_t* hm = blk;
                const uint8_t* qs = blk + 32;
                const uint8_t* sc_raw = blk + 96;
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 108, 2);
                const float d = fp16_to_fp32(dh);
                int8_t scales[16];
                for (int j = 0; j < 4; ++j) {
                    scales[j + 0]  = static_cast<int8_t>(((sc_raw[j + 0] & 0x0F) | ((sc_raw[j + 8] & 0x03) << 4)) - 32);
                    scales[j + 4]  = static_cast<int8_t>(((sc_raw[j + 4] & 0x0F) | (((sc_raw[j + 8] >> 2) & 0x03) << 4)) - 32);
                    scales[j + 8]  = static_cast<int8_t>(((sc_raw[j + 0] >> 4)   | (((sc_raw[j + 8] >> 4) & 0x03) << 4)) - 32);
                    scales[j + 12] = static_cast<int8_t>(((sc_raw[j + 4] >> 4)   | (((sc_raw[j + 8] >> 6) & 0x03) << 4)) - 32);
                }
                float* out = dst + i * 256;
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* q = qs + (n / 128) * 32;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = j * 2;
                        const float dl0 = d * static_cast<float>(scales[is]);
                        const float dl1 = d * static_cast<float>(scales[is + 1]);
                        for (int l = 0; l < 16; ++l) {
                            const int qv0 = ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                            const int qv1 = ((q[16 + l] >> shift) & 3) - ((hm[16 + l] & m) ? 0 : 4);
                            out[n + j * 32 + l]      = dl0 * static_cast<float>(qv0);
                            out[n + j * 32 + 16 + l] = dl1 * static_cast<float>(qv1);
                        }
                        is += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            static constexpr int8_t kvalues_iq4nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
            };
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 136;
                uint16_t dh = 0, scales_h = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&scales_h, blk + 2, 2);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                const float d = fp16_to_fp32(dh);
                float* out = dst + i * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint8_t* q = qs + ib * 16;
                    for (int l = 0; l < 16; ++l) {
                        out[ib * 32 + l]      = dl * static_cast<float>(kvalues_iq4nl[q[l] & 0x0F]);
                        out[ib * 32 + l + 16] = dl * static_cast<float>(kvalues_iq4nl[q[l] >> 4]);
                    }
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 20;
                uint16_t dh = 0, mh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                const float d = fp16_to_fp32(dh);
                const float m = fp16_to_fp32(mh);
                const uint8_t* qs = blk + 4;
                float* out = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = static_cast<float>(qs[j] & 0x0F) * d + m;
                    out[j + 16] = static_cast<float>(qs[j] >> 4)   * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 22;
                uint16_t dh = 0;
                uint32_t qh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&qh, blk + 2, 4);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 6;
                float* out = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    out[j]      = static_cast<float>(((qs[j] & 0x0F) | xh0) - 16) * d;
                    out[j + 16] = static_cast<float>(((qs[j] >> 4)   | xh1) - 16) * d;
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 24;
                uint16_t dh = 0, mh = 0;
                uint32_t qh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                std::memcpy(&qh, blk + 4, 4);
                const float d = fp16_to_fp32(dh);
                const float m = fp16_to_fp32(mh);
                const uint8_t* qs = blk + 8;
                float* out = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                    const int xh1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                    out[j]      = static_cast<float>((qs[j] & 0x0F) | xh0) * d + m;
                    out[j + 16] = static_cast<float>((qs[j] >> 4)   | xh1) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const int nb = cols / 256;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 176;
                uint16_t dh = 0, dminh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dminh, blk + 2, 2);
                const float d = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dminh);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                float* out = dst + i * 256;
                int is = 0;
                uint8_t u1 = 1;
                uint8_t u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales, sc1, m1);
                    get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float min1 = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float min2 = dmin * static_cast<float>(m2);
                    const uint8_t* ql = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        out[j + l]      = d1 * static_cast<float>((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - min1;
                        out[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            static constexpr int8_t kvalues_iq4nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            const int nb = cols / 32;
            for (int i = 0; i < nb; ++i) {
                const uint8_t* blk = src + static_cast<size_t>(i) * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 2;
                float* out = dst + i * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = d * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0F]);
                    out[j + 16] = d * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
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

inline float eval_row_any(GgmlType type,
                          const uint8_t* row_ptr,
                          const float* x,
                          const BlockQ8_0_F32* x_q8,
                          const BlockQ8_K* x_q8k,
                          int cols,
                          int nb) {
    if (type == GgmlType::Q4_K && x_q8k) return dot_q4_k_q8_k(row_ptr, x_q8k, nb);
    if (type == GgmlType::Q6_K && x_q8k) return dot_q6_k_q8_k(row_ptr, x_q8k, nb);
    if (x_q8k && (cols % 256) == 0) {
        if (type == GgmlType::TQ9_128)  return dot_tqd_q8_k(row_ptr, x_q8k, cols / 256, 9, 16);
        if (type == GgmlType::TQ27_128) return dot_tqd_q8_k(row_ptr, x_q8k, cols / 256, 27, 24);
        if (type == GgmlType::TQ81_128) return dot_tqd_q8_k(row_ptr, x_q8k, cols / 256, 81, 32);
    }
    return eval_row(type, row_ptr, x, x_q8, cols, nb);
}

void eval_matvec_range(const TensorView& W,
                       const float* x,
                       const BlockQ8_0_F32* x_q8,
                       const BlockQ8_K* x_q8k,
                       const float* xd_sums,
                       float* y,
                       size_t row_bytes,
                       int nb,
                       int cols,
                       int r0,
                       int r1) {
    int r = r0;
    if (W.type == GgmlType::Q4_K && x_q8k) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q4_k_q8_k(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8k, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    } else if (W.type == GgmlType::Q6_K && x_q8k) {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p = W.data + static_cast<size_t>(r) * row_bytes;
            dot4_q6_k_q8_k(p, p + row_bytes, p + 2 * row_bytes, p + 3 * row_bytes,
                           x_q8k, nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
        }
    } else if (W.type == GgmlType::Q4_K) {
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
        y[r] = eval_row_any(W.type, W.data + static_cast<size_t>(r) * row_bytes, x, x_q8, x_q8k, cols, nb);
    }
}

} // namespace

void matvec(ThreadPool& pool,
            const TensorView& W,
            const float* x,
            const BlockQ8_0_F32* x_q8,
            const BlockQ8_K* x_q8k,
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
    if (W.type == GgmlType::Q4_K && !x_q8k && x_q8) {
        float* dst = xd_sums_stk;
        if (q8_blocks > 512) {
            xd_sums_vec.resize(static_cast<size_t>(q8_blocks));
            dst = xd_sums_vec.data();
        }
        compute_q8_block_sums(x_q8, dst, q8_blocks);
        xd_sums = dst;
    }

    pool.parallel_for(rows, [&](int r0, int r1) {
        eval_matvec_range(W, x, x_q8, x_q8k, xd_sums, y, row_bytes, nb, cols, r0, r1);
    });
}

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
                 int cols) {
    const size_t rb1 = (static_cast<size_t>(cols) / GgufFile::block_size(W1.type)) * GgufFile::type_size(W1.type);
    const size_t rb2 = (static_cast<size_t>(cols) / GgufFile::block_size(W2.type)) * GgufFile::type_size(W2.type);
    const int nb1 = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(W1.type));
    const int nb2 = static_cast<int>(static_cast<size_t>(cols) / GgufFile::block_size(W2.type));

    const int q8_blocks = cols / 32;
    float xd_sums_stk[512];
    std::vector<float> xd_sums_vec;
    const float* xd_sums = nullptr;
    if ((W1.type == GgmlType::Q4_K || W2.type == GgmlType::Q4_K) && !x_q8k && x_q8) {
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
            eval_matvec_range(W1, x, x_q8, x_q8k, xd_sums, y1, rb1, nb1, cols, s0, std::min(s1, rows1));
        }
        if (s1 > rows1) {
            eval_matvec_range(W2, x, x_q8, x_q8k, xd_sums, y2, rb2, nb2, cols, std::max(0, s0 - rows1), s1 - rows1);
        }
    });
}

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
    if ((Wq.type == GgmlType::Q4_K || Wk.type == GgmlType::Q4_K || Wv.type == GgmlType::Q4_K) && !x_q8k && x_q8) {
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
            eval_matvec_range(Wq, x, x_q8, x_q8k, xd_sums, yq, rbq, nbq, cols, s0, std::min(s1, off_k));
        }
        if (s1 > off_k && s0 < off_v) {
            eval_matvec_range(Wk, x, x_q8, x_q8k, xd_sums, yk, rbk, nbk, cols, std::max(0, s0 - off_k), std::min(s1, off_v) - off_k);
        }
        if (s1 > off_v) {
            eval_matvec_range(Wv, x, x_q8, x_q8k, xd_sums, yv, rbv, nbv, cols, std::max(0, s0 - off_v), s1 - off_v);
        }
    });
}

void matmul_batch(ThreadPool& pool,
                  const TensorView& W,
                  const float* X_f32,
                  const BlockQ8_0_F32* X_q8,
                  const BlockQ8_K* X_q8k,
                  float* Y,
                  int B,
                  int rows,
                  int cols) {
    if (B == 1) {
        matvec(pool, W, X_f32, X_q8, X_q8k, Y, rows, cols);
        return;
    }
    const size_t bs = GgufFile::block_size(W.type);
    const size_t ts = GgufFile::type_size(W.type);
    const size_t row_bytes = (static_cast<size_t>(cols) / bs) * ts;
    const int nb = static_cast<int>(static_cast<size_t>(cols) / bs);
    const int q8_stride = cols / 32;
    const int q8k_stride = cols / 256;

    const bool use_q8k = X_q8k && (W.type == GgmlType::Q4_K || W.type == GgmlType::Q6_K);
    if (use_q8k) {
        // L2-resident batch tiling: keep active X_q8k slice <= ~186 KB inside Cortex-A78 512 KB L2
        for (int b0 = 0; b0 < B; b0 += 16) {
            const int b_end = std::min(B, b0 + 16);
            const int n_row_groups = (rows + 3) / 4;
            pool.parallel_for(n_row_groups, [&](int g0, int g1) {
                for (int g = g0; g < g1; ++g) {
                    const int r_base = g * 4;
                    const int r_end = std::min(rows, r_base + 4);
                    if (r_end - r_base == 4) {
                        const uint8_t* w_base = W.data + static_cast<size_t>(r_base) * row_bytes;
                        int b = b0;
                        for (; b + 4 <= b_end; b += 4) {
                            const BlockQ8_K* k0 = X_q8k + static_cast<size_t>(b + 0) * q8k_stride;
                            const BlockQ8_K* k1 = X_q8k + static_cast<size_t>(b + 1) * q8k_stride;
                            const BlockQ8_K* k2 = X_q8k + static_cast<size_t>(b + 2) * q8k_stride;
                            const BlockQ8_K* k3 = X_q8k + static_cast<size_t>(b + 3) * q8k_stride;
                            float out4[4][4];
                            if (W.type == GgmlType::Q4_K) {
                                dot4x4_q4_k_q8_k(w_base, row_bytes, k0, k1, k2, k3, nb, out4);
                            } else {
                                dot4x4_q6_k_q8_k(w_base, row_bytes, k0, k1, k2, k3, nb, out4);
                            }
                            for (int rr = 0; rr < 4; ++rr) {
                                for (int tt = 0; tt < 4; ++tt) {
                                    Y[static_cast<size_t>(b + tt) * rows + (r_base + rr)] = out4[rr][tt];
                                }
                            }
                        }
                        for (; b < b_end; ++b) {
                            const BlockQ8_K* kb = X_q8k + static_cast<size_t>(b) * q8k_stride;
                            const size_t yoff = static_cast<size_t>(b) * rows + r_base;
                            if (W.type == GgmlType::Q4_K) {
                                dot4_q4_k_q8_k(w_base, w_base + row_bytes, w_base + 2 * row_bytes, w_base + 3 * row_bytes,
                                               kb, nb, Y[yoff + 0], Y[yoff + 1], Y[yoff + 2], Y[yoff + 3]);
                            } else {
                                dot4_q6_k_q8_k(w_base, w_base + row_bytes, w_base + 2 * row_bytes, w_base + 3 * row_bytes,
                                               kb, nb, Y[yoff + 0], Y[yoff + 1], Y[yoff + 2], Y[yoff + 3]);
                            }
                        }
                    } else {
                        for (int r = r_base; r < r_end; ++r) {
                            const uint8_t* row_ptr = W.data + static_cast<size_t>(r) * row_bytes;
                            int b = b0;
                            for (; b + 4 <= b_end; b += 4) {
                                const BlockQ8_K* k0 = X_q8k + static_cast<size_t>(b + 0) * q8k_stride;
                                const BlockQ8_K* k1 = X_q8k + static_cast<size_t>(b + 1) * q8k_stride;
                                const BlockQ8_K* k2 = X_q8k + static_cast<size_t>(b + 2) * q8k_stride;
                                const BlockQ8_K* k3 = X_q8k + static_cast<size_t>(b + 3) * q8k_stride;
                                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                                if (W.type == GgmlType::Q4_K) {
                                    dot_q4_k_q8_k_4tok(row_ptr, k0, k1, k2, k3, nb, o0, o1, o2, o3);
                                } else {
                                    dot_q6_k_q8_k_4tok(row_ptr, k0, k1, k2, k3, nb, o0, o1, o2, o3);
                                }
                                Y[static_cast<size_t>(b + 0) * rows + r] = o0;
                                Y[static_cast<size_t>(b + 1) * rows + r] = o1;
                                Y[static_cast<size_t>(b + 2) * rows + r] = o2;
                                Y[static_cast<size_t>(b + 3) * rows + r] = o3;
                            }
                            for (; b < b_end; ++b) {
                                Y[static_cast<size_t>(b) * rows + r] = eval_row_any(
                                    W.type,
                                    row_ptr,
                                    X_f32 + static_cast<size_t>(b) * cols,
                                    nullptr,
                                    X_q8k + static_cast<size_t>(b) * q8k_stride,
                                    cols,
                                    nb);
                            }
                        }
                    }
                }
            });
        }
        return;
    }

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
                Y[static_cast<size_t>(b) * rows + r] = eval_row_any(
                    W.type,
                    row_ptr,
                    X_f32 + static_cast<size_t>(b) * cols,
                    X_q8 ? (X_q8 + static_cast<size_t>(b) * q8_stride) : nullptr,
                    X_q8k ? (X_q8k + static_cast<size_t>(b) * q8k_stride) : nullptr,
                    cols,
                    nb
                );
            }
        }
    });
}

void rms_norm(float* out, const float* x, const float* w, int n, float eps, bool add_one) {
#if !defined(__ARM_NEON)
    if (simd_x86::has_avx2_fma_f16c()) {
        simd_x86::rms_norm_avx2(out, x, w, n, eps, add_one);
        return;
    }
#endif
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
    float32x4_t inv_den = vrecpeq_f32(den);
    inv_den = vmulq_f32(inv_den, vrecpsq_f32(den, inv_den));
    inv_den = vmulq_f32(inv_den, vrecpsq_f32(den, inv_den));
    const float32x4_t pade = vminq_f32(vmaxq_f32(vmulq_f32(num, inv_den), vdupq_n_f32(-1.0f)), vdupq_n_f32(1.0f));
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

void ffn_act_quant_q8_k(ThreadPool& pool, float* gate, const float* up, BlockQ8_K* out_q8k, int n, bool use_geglu) {
    const int n_sb = n / 256;
    pool.parallel_for(n_sb, [&](int sb0, int sb1) {
        const int off = sb0 * 256;
        const int cnt = (sb1 - sb0) * 256;
        if (use_geglu) geglu_mul(gate + off, up + off, cnt);
        else silu_mul(gate + off, up + off, cnt);
        quantize_row_q8_k(gate + off, out_q8k + sb0, cnt);
    });
    const int rem_off = n_sb * 256;
    if (rem_off < n) {
        if (use_geglu) geglu_mul(gate + rem_off, up + rem_off, n - rem_off);
        else silu_mul(gate + rem_off, up + rem_off, n - rem_off);
    }
}

void softmax_inplace(float* x, int n) {
    if (n <= 0) return;
    float maxv = x[0];
#if defined(AGY_USE_NEON)
    int mi = 0;
    if (n >= 4) {
        float32x4_t mv = vld1q_f32(x);
        mi = 4;
        for (; mi + 4 <= n; mi += 4) {
            mv = vmaxq_f32(mv, vld1q_f32(x + mi));
        }
        maxv = vmaxvq_f32(mv);
    }
    for (; mi < n; ++mi) {
        if (x[mi] > maxv) maxv = x[mi];
    }
#else
    for (int i = 1; i < n; ++i) {
        if (x[i] > maxv) maxv = x[i];
    }
#endif
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = std::exp(x[i] - maxv);
        x[i] = e;
        sum += e;
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
#if defined(AGY_USE_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv);
    int si = 0;
    for (; si + 4 <= n; si += 4) {
        vst1q_f32(x + si, vmulq_f32(vld1q_f32(x + si), vinv));
    }
    for (; si < n; ++si) x[si] *= inv;
#else
    for (int i = 0; i < n; ++i) x[i] *= inv;
#endif
}

float dot_f32_q8_0_blocks(const float* q, const BlockQ8_0_F32* k, int n_blocks) {
#if !defined(__ARM_NEON)
    if (simd_x86::has_avx2_fma_f16c()) {
        return simd_x86::dot_f32_q8_0_blocks_avx2(q, k, n_blocks);
    }
#endif
    float total = 0.0f;
#if defined(__ARM_NEON)
    float32x4_t total_v = vdupq_n_f32(0.0f);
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
        total_v = vfmaq_n_f32(total_v, sum4, k[b].d);
    }
    total = vaddvq_f32(total_v);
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

float dot_q8_0_q8_0_blocks(const BlockQ8_0_F32* q, const BlockQ8_0_F32* k, int n_blocks) {
    float total = 0.0f;
#if defined(AGY_USE_NEON)
    const int32x4_t z = vdupq_n_s32(0);
    for (int b = 0; b < n_blocks; ++b) {
        const int32x4_t s = vdotq_s32(
            vdotq_s32(z, vld1q_s8(q[b].qs), vld1q_s8(k[b].qs)),
            vld1q_s8(q[b].qs + 16), vld1q_s8(k[b].qs + 16));
        total += q[b].d * k[b].d * static_cast<float>(vaddvq_s32(s));
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            s += static_cast<int32_t>(q[b].qs[j]) * static_cast<int32_t>(k[b].qs[j]);
        }
        total += q[b].d * k[b].d * static_cast<float>(s);
    }
#endif
    return total;
}

void mad_f32_q8_0_blocks(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks) {
#if !defined(__ARM_NEON)
    if (simd_x86::has_avx2_fma_f16c()) {
        simd_x86::mad_f32_q8_0_blocks_avx2(out, weight, v, n_blocks);
        return;
    }
#endif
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

void add_inplace(float* dst, const float* src, int n) {
#if !defined(AGY_USE_NEON)
    if (simd_x86::has_avx2_fma_f16c()) {
        simd_x86::add_inplace_avx2(dst, src, n);
        return;
    }
#endif
    int i = 0;
#if defined(AGY_USE_NEON)
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i + 0, vaddq_f32(vld1q_f32(dst + i + 0), vld1q_f32(src + i + 0)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

void scale_inplace(float* dst, float scale, int n) {
#if !defined(AGY_USE_NEON)
    if (simd_x86::has_avx2_fma_f16c()) {
        simd_x86::scale_inplace_avx2(dst, scale, n);
        return;
    }
#endif
    int i = 0;
#if defined(AGY_USE_NEON)
    const float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i + 0, vmulq_f32(vld1q_f32(dst + i + 0), vs));
        vst1q_f32(dst + i + 4, vmulq_f32(vld1q_f32(dst + i + 4), vs));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    }
#endif
    for (; i < n; ++i) dst[i] *= scale;
}

} // namespace agy
