#include "simd_x86.hpp"
#include "kernels.hpp"

#include <cmath>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define AGY_X86_ARCH 1
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace agy {
namespace simd_x86 {

#if defined(AGY_X86_ARCH)

namespace {

inline void query_cpuid(int leaf, int subleaf, int regs[4]) {
#if defined(_MSC_VER)
    __cpuidex(regs, leaf, subleaf);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

inline uint64_t read_xcr0() {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(_xgetbv(0));
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

bool detect_avx2_fma_f16c() {
    int info[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, info);
    if (info[0] < 7) return false;

    query_cpuid(1, 0, info);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx     = (info[2] & (1 << 28)) != 0;
    const bool fma     = (info[2] & (1 << 12)) != 0;
    const bool f16c    = (info[2] & (1 << 29)) != 0;
    if (!osxsave || !avx || !fma || !f16c) return false;

    // Ensure OS saves/restores YMM state (XMM bit 1 + YMM bit 2)
    const uint64_t xcr0 = read_xcr0();
    if ((xcr0 & 0x6u) != 0x6u) return false;

    query_cpuid(7, 0, info);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    return avx2;
}

#if defined(__GNUC__) || defined(__clang__)
#define AGY_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define AGY_AVX2_TARGET
#endif

AGY_AVX2_TARGET inline float hsum256_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

} // namespace

bool has_avx2_fma_f16c() {
    static const bool supported = detect_avx2_fma_f16c();
    return supported;
}

AGY_AVX2_TARGET void rms_norm_avx2(float* out, const float* x, const float* w, int n, float eps, bool add_one) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(x0, x0, acc0);
        acc1 = _mm256_fmadd_ps(x1, x1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(x0, x0, acc0);
    }
    double ss = static_cast<double>(hsum256_ps(_mm256_add_ps(acc0, acc1)));
    for (; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps)));
    const __m256 vinv = _mm256_set1_ps(inv);
    int j = 0;
    if (add_one) {
        const __m256 vone = _mm256_set1_ps(1.0f);
        for (; j + 8 <= n; j += 8) {
            const __m256 xv = _mm256_mul_ps(_mm256_loadu_ps(x + j), vinv);
            const __m256 wv = _mm256_add_ps(vone, _mm256_loadu_ps(w + j));
            _mm256_storeu_ps(out + j, _mm256_mul_ps(xv, wv));
        }
        for (; j < n; ++j) out[j] = x[j] * inv * (1.0f + w[j]);
    } else {
        for (; j + 8 <= n; j += 8) {
            const __m256 xv = _mm256_mul_ps(_mm256_loadu_ps(x + j), vinv);
            _mm256_storeu_ps(out + j, _mm256_mul_ps(xv, _mm256_loadu_ps(w + j)));
        }
        for (; j < n; ++j) out[j] = x[j] * inv * w[j];
    }
}

AGY_AVX2_TARGET float dot_f32_q8_0_blocks_avx2(const float* q, const BlockQ8_0_F32* k, int n_blocks) {
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; ++b) {
        const float* qb = q + b * 32;
        const int8_t* ks = k[b].qs;
        __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(qb + 0),
                                  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 0)))));
        __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(qb + 8),
                                  _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 8)))));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 16),
                             _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 16)))),
                             s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qb + 24),
                             _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ks + 24)))),
                             s1);
        total = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), _mm256_set1_ps(k[b].d), total);
    }
    return hsum256_ps(total);
}

AGY_AVX2_TARGET void mad_f32_q8_0_blocks_avx2(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks) {
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 sc = _mm256_set1_ps(weight * v[b].d);
        float* ob = out + b * 32;
        const int8_t* vs = v[b].qs;
        for (int off = 0; off < 32; off += 8) {
            const __m256 fv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(vs + off))));
            _mm256_storeu_ps(ob + off, _mm256_fmadd_ps(sc, fv, _mm256_loadu_ps(ob + off)));
        }
    }
}

AGY_AVX2_TARGET void add_inplace_avx2(float* dst, const float* src, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i + 0, _mm256_add_ps(_mm256_loadu_ps(dst + i + 0), _mm256_loadu_ps(src + i + 0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(_mm256_loadu_ps(dst + i + 8), _mm256_loadu_ps(src + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

AGY_AVX2_TARGET void scale_inplace_avx2(float* dst, float scale, int n) {
    const __m256 vs = _mm256_set1_ps(scale);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i + 0, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 0), vs));
        _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 8), vs));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    }
    for (; i < n; ++i) dst[i] *= scale;
}

AGY_AVX2_TARGET float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

AGY_AVX2_TARGET void f16_to_f32_batch_f16c(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

#else

bool has_avx2_fma_f16c() { return false; }
void rms_norm_avx2(float*, const float*, const float*, int, float, bool) {}
float dot_f32_q8_0_blocks_avx2(const float*, const BlockQ8_0_F32*, int) { return 0.0f; }
void mad_f32_q8_0_blocks_avx2(float*, float, const BlockQ8_0_F32*, int) {}
void add_inplace_avx2(float*, const float*, int) {}
void scale_inplace_avx2(float*, float, int) {}
float dot_f32_avx2(const float*, const float*, int) { return 0.0f; }
void f16_to_f32_batch_f16c(const uint16_t*, float*, int) {}

#endif

} // namespace simd_x86
} // namespace agy
