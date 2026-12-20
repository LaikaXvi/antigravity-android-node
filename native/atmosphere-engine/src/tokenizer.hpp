#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace agy {

struct ChatMessage {
    std::string role;
    std::string content;
    // Prior native tool calls for assistant turns: (function name, arguments JSON text).
    // Rendered back into the model's trained tool-call markup by format_chat.
    std::vector<std::pair<std::string, std::string>> tool_calls;
};

class Tokenizer {
public:
    bool init(const GgufFile& gguf, const std::string& arch, std::string& err);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode_token(int32_t id) const;
    std::vector<int32_t> format_chat(const std::vector<ChatMessage>& msgs,
                                     const std::string& arch,
                                     const std::string& assistant_prefill = "") const;

    bool is_eos(int32_t id) const { return eos_ids_.count(id) > 0; }
    bool has_token(const std::string& s) const { return find_token(s) >= 0; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t vocab_size() const { return static_cast<int32_t>(vocab_.size()); }

private:
    enum class Mode { GPT2_BPE, SPM };
    Mode mode_ = Mode::GPT2_BPE;

    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::unordered_set<int32_t> eos_ids_;
    std::unordered_set<int32_t> special_ids_;
    std::unordered_set<int32_t> hidden_control_ids_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    bool add_bos_default_ = false;

    // GPT-2 byte <-> unicode bijection (for Qwen / Llama3 BPE)
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    void init_gpt2_byte_map();
    void encode_segment_bpe(const std::string& seg, std::vector<int32_t>& out) const;
    void encode_segment_spm(const std::string& seg, std::vector<int32_t>& out) const;
    int32_t find_token(const std::string& s) const;
};

} // namespace agy
