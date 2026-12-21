// Host-side unit tests for the optimized BPE merge loop.
//
// The merge implementation switched from O(n^2) rescans to a linked-list +
// lazy-heap. These tests pin the *observable* contract that must not
// change: highest-score / lowest-rank merges win, ties resolve to the
// leftmost pair (matching the old left-to-right rescan exactly).
//
// Build: cmake -DAGY_BUILD_TESTS=ON --target tokenizer_test

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf.hpp"
#define private public
#include "tokenizer.hpp"
#undef private

static int failures = 0;

#define CHECK_IDS(got, ...)                                                     \
    do {                                                                        \
        std::vector<int32_t> want_{__VA_ARGS__};                                \
        if ((got) != want_) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: got [", __FILE__, __LINE__);      \
            for (int32_t v : (got)) std::fprintf(stderr, "%d ", v);             \
            std::fprintf(stderr, "] want [");                                   \
            for (int32_t v : want_) std::fprintf(stderr, "%d ", v);             \
            std::fprintf(stderr, "]\n");                                        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static agy::Tokenizer make_spm_scorer() {
    agy::Tokenizer t;
    t.mode_ = agy::Tokenizer::Mode::SPM;
    t.vocab_ = {"a", "b", "c", "ab", "bc", "abc"};
    t.scores_ = {0.0f, 0.0f, 0.0f, 1.0f, 10.0f, 5.0f};
    for (size_t i = 0; i < t.vocab_.size(); ++i) {
        t.token_to_id_[t.vocab_[i]] = static_cast<int32_t>(i);
    }
    return t;
}

static void test_spm_score_merges() {
    auto t = make_spm_scorer();
    std::vector<int32_t> out;
    // bc (10.0) beats ab (1.0) regardless of position, then abc (5.0) forms.
    t.encode_segment_spm("abc", out);
    CHECK_IDS(out, 5);
    out.clear();
    // "ababc": bc merges first; the two ab pairs tie at 1.0 so the LEFTMOST
    // merges first, then a+bc -> abc. Result must be [ab, abc] = [3, 5];
    // a rightmost-first tie-break would produce [a, abc] then... [0,5]-shaped
    // output instead, so this pins tie-breaking.
    t.encode_segment_spm("ababc", out);
    CHECK_IDS(out, 3, 5);
    out.clear();
    // Unknown symbol with no byte-fallback token in vocab is dropped.
    t.encode_segment_spm("abz", out);
    CHECK_IDS(out, 3);
}

static void test_gpt2_rank_merges() {
    agy::Tokenizer t;
    t.mode_ = agy::Tokenizer::Mode::GPT2_BPE;
    t.init_gpt2_byte_map();
    // Printable ASCII bytes map to themselves in the GPT-2 byte alphabet.
    t.vocab_ = {"a", "b", "c", "ab", "bc", "abc", "ba", "aba"};
    for (size_t i = 0; i < t.vocab_.size(); ++i) {
        t.token_to_id_[t.vocab_[i]] = static_cast<int32_t>(i);
    }
    t.merge_rank_ = {{"a b", 5}, {"b c", 1}, {"a bc", 2}, {"ab c", 3}, {"b a", 1}, {"ab a", 9}};
    std::vector<int32_t> out;
    // Lowest rank first: bc (1) merges before ab (5), then a+bc (2) -> abc.
    t.encode_segment_bpe("abc", out);
    CHECK_IDS(out, 5);
    out.clear();
    // True tie at rank 1 ("a b" vs "b a"): leftmost pair merges first -> aba.
    // (Rightmost-first would yield [a, ba] = [0, 6] instead.)
    t.merge_rank_ = {{"a b", 1}, {"b a", 1}, {"ab a", 9}};
    t.encode_segment_bpe("aba", out);
    CHECK_IDS(out, 7);
}

int main() {
    test_spm_score_merges();
    test_gpt2_rank_merges();
    if (failures == 0) {
        std::printf("tokenizer_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "tokenizer_test: %d check(s) failed\n", failures);
    return 1;
}
