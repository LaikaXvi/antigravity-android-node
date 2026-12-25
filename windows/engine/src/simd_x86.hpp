#pragma once

#include <cstdint>

namespace agy {
struct BlockQ8_0_F32;

namespace simd_x86 {

// Runtime CPU feature detection for x86_64 AVX2 + FMA + F16C (with OSXSAVE check).
// Always returns false on non-x86_64 architectures.
bool has_avx2_fma_f16c();

// AVX2/FMA accelerated kernels (caller must ensure has_avx2_fma_f16c() is true).
void rms_norm_avx2(float* out, const float* x, const float* w, int n, float eps, bool add_one);
float dot_f32_q8_0_blocks_avx2(const float* q, const BlockQ8_0_F32* k, int n_blocks);
void mad_f32_q8_0_blocks_avx2(float* out, float weight, const BlockQ8_0_F32* v, int n_blocks);
void add_inplace_avx2(float* dst, const float* src, int n);
void scale_inplace_avx2(float* dst, float scale, int n);
float dot_f32_avx2(const float* a, const float* b, int n);
void f16_to_f32_batch_f16c(const uint16_t* src, float* dst, int n);

} // namespace simd_x86
} // namespace agy
