// Host-side unit tests for ternary (TQ1_0 / TQ2_0 / PTQ1_0) kernels.
//
// Blocks are encoded here with an independent encoder written from the
// ggml block layouts (dequantize_row_tq*_ref / quantize_row_tq*_ref),
// then checked against the engine's dequantize_row and GEMV paths:
//   dequantized values must equal trit * scale exactly, and GEMV output
//   must equal the dot product against the same values (both the Q8_0
//   activation path and the FP32 fallback path).
//
// Build: cmake -DAGY_BUILD_TESTS=ON --target tq_kernel_test

#include "../src/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace agy;

static int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

static uint16_t fp16_bits(float v) {
    // Only exact powers-of-two scales are used in these tests (0.5).
    if (v == 0.5f) return 0x3800;
    std::fprintf(stderr, "test bug: unexpected scale\n");
    return 0;
}

static std::vector<int> make_trits(int n, uint32_t seed) {
    std::vector<int> v(static_cast<size_t>(n));
    uint32_t s = seed;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[static_cast<size_t>(i)] = static_cast<int>((s >> 16) % 3) - 1;
    }
    return v;
}

// Encode one TQ2_0 block (256 trits) following ggml's lane-plane layout.
static std::vector<uint8_t> encode_tq2(const std::vector<int>& v, float d) {
    std::vector<uint8_t> blk(66, 0);
    uint16_t dh = fp16_bits(d);
    std::memcpy(blk.data() + 64, &dh, 2);
    for (int g = 0; g < 2; ++g) {
        for (int l = 0; l < 4; ++l) {
            for (int m = 0; m < 32; ++m) {
                const int trit = v[static_cast<size_t>(g * 128 + l * 32 + m)] + 1;
                blk[static_cast<size_t>(g * 32 + m)] |=
                    static_cast<uint8_t>(trit << (l * 2));
            }
        }
    }
    return blk;
}

static uint8_t pack_trits_ceil(const std::vector<int>& trits01) {
    uint32_t q = 0;
    for (int t : trits01) q = q * 3 + static_cast<uint32_t>(t);
    if (trits01.size() == 4) q *= 3;  // qh shift (ggml quantize does this)
    return static_cast<uint8_t>(((q * 256) + (243 - 1)) / 243);
}

// Encode one TQ1_0 block (256 trits): 32-byte stage, 16-byte stage, qh.
static std::vector<uint8_t> encode_tq1(const std::vector<int>& v, float d) {
    std::vector<uint8_t> blk(54, 0);
    uint16_t dh = fp16_bits(d);
    std::memcpy(blk.data() + 52, &dh, 2);
    auto pack5 = [&](const int* base5, int stride) {
        std::vector<int> t;
        for (int n = 0; n < 5; ++n) t.push_back(base5[n * stride] + 1);
        return pack_trits_ceil(t);
    };
    for (int m = 0; m < 32; ++m) blk[static_cast<size_t>(m)] = pack5(&v[static_cast<size_t>(m)], 32);
    for (int m = 0; m < 16; ++m) blk[static_cast<size_t>(32 + m)] = pack5(&v[static_cast<size_t>(160 + m)], 16);
    for (int j = 0; j < 4; ++j) {
        std::vector<int> t;
        for (int m = 0; m < 4; ++m) t.push_back(v[static_cast<size_t>(240 + j + m * 4)] + 1);
        blk[static_cast<size_t>(48 + j)] = pack_trits_ceil(t);
    }
    return blk;
}

// Encode one PTQ1_0 block (128 trits): 16-byte stage, 8-byte stage, qh.
static std::vector<uint8_t> encode_ptq1(const std::vector<int>& v, float d) {
    std::vector<uint8_t> blk(28, 0);
    uint16_t dh = fp16_bits(d);
    std::memcpy(blk.data() + 26, &dh, 2);
    for (int m = 0; m < 16; ++m) {
        std::vector<int> t;
        for (int n = 0; n < 5; ++n) t.push_back(v[static_cast<size_t>(m + n * 16)] + 1);
        blk[static_cast<size_t>(m)] = pack_trits_ceil(t);
    }
    for (int m = 0; m < 8; ++m) {
        std::vector<int> t;
        for (int n = 0; n < 5; ++n) t.push_back(v[static_cast<size_t>(80 + m + n * 8)] + 1);
        blk[static_cast<size_t>(16 + m)] = pack_trits_ceil(t);
    }
    for (int j = 0; j < 2; ++j) {
        std::vector<int> t;
        for (int m = 0; m < 4; ++m) t.push_back(v[static_cast<size_t>(120 + j + m * 2)] + 1);
        blk[static_cast<size_t>(24 + j)] = pack_trits_ceil(t);
    }
    return blk;
}

static void check_case(const char* name, GgmlType type, const std::vector<uint8_t>& blk,
                       const std::vector<int>& v, float d) {
    const int cols = static_cast<int>(v.size());
    TensorView tv{};
    tv.type = type;
    tv.data = blk.data();

    // 1) Dequantize must reproduce trit * scale exactly.
    std::vector<float> out(static_cast<size_t>(cols), 0.0f);
    dequantize_row(tv, 0, out.data(), cols);
    bool deq_ok = true;
    for (int i = 0; i < cols; ++i) {
        if (std::fabs(out[static_cast<size_t>(i)] - static_cast<float>(v[static_cast<size_t>(i)]) * d) > 1e-6f) {
            deq_ok = false;
        }
    }
    if (!deq_ok) std::fprintf(stderr, "  (%s dequant mismatch)\n", name);
    CHECK(deq_ok);

    // 2) GEMV vs FP32 activations (dequant fallback path).
    std::vector<float> x(static_cast<size_t>(cols));
    uint32_t s = 42;
    for (int i = 0; i < cols; ++i) {
        s = s * 1664525u + 1013904223u;
        x[static_cast<size_t>(i)] = static_cast<float>((s >> 16) % 2000) / 1000.0f - 1.0f;
    }
    double expect = 0.0;
    for (int i = 0; i < cols; ++i) {
        expect += static_cast<double>(v[static_cast<size_t>(i)]) * d * x[static_cast<size_t>(i)];
    }
    ThreadPool pool(1);
    float y = 0.0f;
    matvec(pool, tv, x.data(), nullptr, nullptr, &y, 1, cols);
    const double tol = std::max(1.0, std::fabs(expect) * 1e-4);
    if (std::fabs(y - expect) > tol) {
        std::fprintf(stderr, "  (%s f32 gemv: got %f want %f)\n", name, y, expect);
    }
    CHECK(std::fabs(y - expect) <= tol);

    // 3) GEMV vs Q8_0-quantized activations (the fast path).
    const int nb8 = cols / 32;
    std::vector<BlockQ8_0_F32> xq(static_cast<size_t>(nb8));
    quantize_row_q8_0(x.data(), xq.data(), cols);
    double expect_q = 0.0;
    for (int b = 0; b < nb8; ++b) {
        for (int j = 0; j < 32; ++j) {
            expect_q += static_cast<double>(v[static_cast<size_t>(b * 32 + j)]) * d *
                        static_cast<double>(xq[static_cast<size_t>(b)].qs[j]) * xq[static_cast<size_t>(b)].d;
        }
    }
    y = 0.0f;
    matvec(pool, tv, x.data(), xq.data(), nullptr, &y, 1, cols);
    const double tolq = std::max(1.0, std::fabs(expect_q) * 1e-4);
    if (std::fabs(y - expect_q) > tolq) {
        std::fprintf(stderr, "  (%s q8 gemv: got %f want %f)\n", name, y, expect_q);
    }
    CHECK(std::fabs(y - expect_q) <= tolq);
}

int main() {
    const float d = 0.5f;
    check_case("TQ2_0", GgmlType::TQ2_0, encode_tq2(make_trits(256, 7), d), make_trits(256, 7), d);
    check_case("TQ1_0", GgmlType::TQ1_0, encode_tq1(make_trits(256, 99), d), make_trits(256, 99), d);
    check_case("PTQ1_0", GgmlType::PTQ1_0, encode_ptq1(make_trits(128, 1234), d), make_trits(128, 1234), d);

    // Multi-block row (cols=512, two TQ2 blocks) exercises block stride.
    {
        auto v1 = make_trits(256, 5);
        auto v2 = make_trits(256, 6);
        auto b1 = encode_tq2(v1, d);
        auto b2 = encode_tq2(v2, d);
        std::vector<uint8_t> both;
        both.insert(both.end(), b1.begin(), b1.end());
        both.insert(both.end(), b2.begin(), b2.end());
        std::vector<int> v = v1;
        v.insert(v.end(), v2.begin(), v2.end());
        check_case("TQ2_0x2", GgmlType::TQ2_0, both, v, d);
    }

    if (failures == 0) {
        std::printf("tq_kernel_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "tq_kernel_test: %d check(s) failed\n", failures);
    return 1;
}
