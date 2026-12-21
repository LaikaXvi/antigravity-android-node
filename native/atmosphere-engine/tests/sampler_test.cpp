// Host-side unit tests for sampler helpers (penalties + min_p/top_p cutoff).
// Build: cmake -DAGY_BUILD_TESTS=ON --target sampler_test

#include "../src/model.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b) CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) < 1e-6)

using namespace agy;

static void test_count_generated() {
    const int32_t toks[] = {5, 7, 5, 9, 5};
    GeneratedTokenCount out[8];
    const size_t uniq = count_generated_tokens(toks, 5, 2, out, 8);
    CHECK(uniq == 3);
    CHECK(out[0].id == 5 && out[0].count == 3 && out[0].recent_count == 1);
    CHECK(out[1].id == 7 && out[1].count == 1 && out[1].recent_count == 0);
    CHECK(out[2].id == 9 && out[2].count == 1 && out[2].recent_count == 1);
    // Capacity truncation keeps first-seen order.
    const size_t trunc = count_generated_tokens(toks, 5, 2, out, 2);
    CHECK(trunc == 2 && out[0].id == 5 && out[1].id == 7);
}

static void test_penalize() {
    const GeneratedTokenCount c{42, 4, 2};
    CHECK_NEAR(penalize_logit(10.0f, c, 0.0f, 0.0f, 1.0f), 10.0);
    CHECK_NEAR(penalize_logit(10.0f, c, 0.5f, 0.0f, 1.0f), 8.0);   // frequency
    CHECK_NEAR(penalize_logit(10.0f, c, 0.0f, 0.3f, 1.0f), 9.7);   // presence
    CHECK_NEAR(penalize_logit(10.0f, c, 0.0f, 0.0f, 2.0f), 5.0);   // repeat divides positive
    CHECK_NEAR(penalize_logit(-10.0f, c, 0.0f, 0.0f, 2.0f), -20.0); // repeat multiplies negative
    // Repeat penalty does not apply outside the recent window.
    const GeneratedTokenCount stale{42, 4, 0};
    CHECK_NEAR(penalize_logit(10.0f, stale, 0.0f, 0.0f, 2.0f), 10.0);
    // Combined: ((10 - 0.5*4) - 0.3) / 2 = 3.85
    CHECK_NEAR(penalize_logit(10.0f, c, 0.5f, 0.3f, 2.0f), 3.85);
}

static void test_cutoff() {
    const float probs[] = {0.5f, 0.3f, 0.15f, 0.05f};
    double cum = 0.0;
    CHECK(sampler_cutoff(probs, 4, 0.95f, 0.0f, cum) == 3);
    CHECK_NEAR(cum, 0.95);
    CHECK(sampler_cutoff(probs, 4, 1.0f, 0.0f, cum) == 4);
    CHECK_NEAR(cum, 1.0);
    // min_p=0.4 -> threshold 0.2: third token (0.15) excluded, mass is exact.
    CHECK(sampler_cutoff(probs, 4, 1.0f, 0.4f, cum) == 2);
    CHECK_NEAR(cum, 0.8);
    // min_p=1.0 keeps only the argmax.
    CHECK(sampler_cutoff(probs, 4, 1.0f, 1.0f, cum) == 1);
    CHECK_NEAR(cum, 0.5);
    // top_p tighter than min_p wins when it triggers first.
    CHECK(sampler_cutoff(probs, 4, 0.6f, 0.4f, cum) == 2);
    CHECK(sampler_cutoff(probs, 0, 0.95f, 0.0f, cum) == 0);
}

int main() {
    test_count_generated();
    test_penalize();
    test_cutoff();
    if (failures == 0) {
        std::printf("sampler_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "sampler_test: %d check(s) failed\n", failures);
    return 1;
}
