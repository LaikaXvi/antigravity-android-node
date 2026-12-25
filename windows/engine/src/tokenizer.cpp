#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <queue>
#include <sstream>
#include <utility>

namespace agy {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}


// ---------------------------------------------------------------------------
// BPE merge loop, optimized.
//
// The original implementation rescanned every adjacent pair (building a
// concatenated lookup string per pair) after every single merge: O(n^2)
// string constructions + hash lookups for one long chunk. That is fine for
// ordinary words (chunks are split on spaces), but a long spaceless blob —
// base64, minified JS, a long URL/string literal in code — made prompt
// tokenization take seconds-to-minutes on device.
//
// This is the classic linked-list + lazy-heap formulation, and it makes
// *exactly the same merge choices* as the rescan version:
//   * key_of(a,b) is the priority of merging a+b (merge rank for BPE paths,
//     negative SentencePiece score for the score path); kNoMerge = no merge.
//   * The heap pops the smallest (key, left_index); left_index order is the
//     original left-to-right position, reproducing the rescan's
//     first-best-wins tie-breaking.
//   * Only the merged node and its left neighbour get new pair keys; stale
//     heap entries are skipped by checking the node's current key.
// Complexity: O((n + merges) log n) lookups instead of O(n * merges).
// ---------------------------------------------------------------------------
constexpr float kNoMergeKey = 1e30f;

template <typename KeyFn>
std::vector<std::string> bpe_merge_symbols(std::vector<std::string> syms, KeyFn&& key_of) {
    const int n = static_cast<int>(syms.size());
    if (n < 2) return syms;
    std::vector<int> next(static_cast<size_t>(n)), prev(static_cast<size_t>(n));
    std::vector<char> alive(static_cast<size_t>(n), 1);
    for (int i = 0; i < n; ++i) {
        next[static_cast<size_t>(i)] = (i + 1 < n) ? i + 1 : -1;
        prev[static_cast<size_t>(i)] = i - 1;
    }
    std::vector<float> pair_key(static_cast<size_t>(n), kNoMergeKey);
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    auto compute_key = [&](int i) -> float {
        const int j = next[static_cast<size_t>(i)];
        if (j < 0) return kNoMergeKey;
        return key_of(syms[static_cast<size_t>(i)], syms[static_cast<size_t>(j)]);
    };
    auto refresh = [&](int i) {
        float k = compute_key(i);
        pair_key[static_cast<size_t>(i)] = k;
        if (k < kNoMergeKey * 0.5f) heap.emplace(k, i);
    };
    for (int i = 0; i + 1 < n; ++i) refresh(i);

    while (!heap.empty()) {
        const auto [key, left] = heap.top();
        heap.pop();
        if (!alive[static_cast<size_t>(left)]) continue;
        const int right = next[static_cast<size_t>(left)];
        if (right < 0) continue;
        if (pair_key[static_cast<size_t>(left)] != key) continue;  // stale entry
        syms[static_cast<size_t>(left)] += syms[static_cast<size_t>(right)];
        alive[static_cast<size_t>(right)] = 0;
        const int nr = next[static_cast<size_t>(right)];
        next[static_cast<size_t>(left)] = nr;
        if (nr >= 0) prev[static_cast<size_t>(nr)] = left;
        refresh(left);
        const int p = prev[static_cast<size_t>(left)];
        if (p >= 0) refresh(p);
    }

    std::vector<std::string> out;
    out.reserve(syms.size());
    for (int i = 0; i < n; ++i) {
        if (alive[static_cast<size_t>(i)] && prev[static_cast<size_t>(i)] < 0) {
            for (int j = i; j >= 0; j = next[static_cast<size_t>(j)]) {
                out.push_back(std::move(syms[static_cast<size_t>(j)]));
            }
            break;
        }
    }
    return out;
}

} // namespace

void Tokenizer::init_gpt2_byte_map() {
    bool printable[256] = {};
    for (int b = '!'; b <= '~'; ++b) printable[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) printable[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) printable[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = printable[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_utf8_[b] = u;
        utf8_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

int32_t Tokenizer::find_token(const std::string& s) const {
    auto it = token_to_id_.find(s);
    return it != token_to_id_.end() ? it->second : -1;
}

bool Tokenizer::init(const GgufFile& gguf, const std::string& arch, std::string& err) {
    init_gpt2_byte_map();
    const auto* toks = gguf.get_str_array("tokenizer.ggml.tokens");
    if (!toks || toks->empty()) {
        err = "GGUF missing tokenizer.ggml.tokens";
        return false;
    }
    vocab_ = *toks;
    token_to_id_.reserve(vocab_.size() * 2);
    for (size_t i = 0; i < vocab_.size(); ++i) {
        token_to_id_[vocab_[i]] = static_cast<int32_t>(i);
    }

    if (const auto* sc = gguf.get_float_array("tokenizer.ggml.scores")) {
        scores_ = *sc;
    }

    const std::string model_type = gguf.get_str("tokenizer.ggml.model", "gpt2");
    if (model_type == "llama" || arch.find("gemma") != std::string::npos) {
        mode_ = Mode::SPM;
    } else {
        mode_ = Mode::GPT2_BPE;
    }

    if (const auto* merges = gguf.get_str_array("tokenizer.ggml.merges")) {
        merge_rank_.reserve(merges->size() * 2);
        for (size_t i = 0; i < merges->size(); ++i) {
            merge_rank_[(*merges)[i]] = static_cast<int32_t>(i);
        }
        // Gemma-3 uses SPM whitespace (▁) with BPE merges in GGUF
        if (mode_ == Mode::SPM && !merges->empty() && scores_.empty()) {
            // keep SPM mode; encode_segment_spm handles both scores and merges
        }
    }

    bos_id_ = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.bos_token_id", -1));
    eos_id_ = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.eos_token_id", -1));
    add_bos_default_ = gguf.get_bool("tokenizer.ggml.add_bos_token", arch.find("gemma") != std::string::npos);

    if (eos_id_ >= 0) eos_ids_.insert(eos_id_);
    const int32_t eot = static_cast<int32_t>(gguf.get_int("tokenizer.ggml.eot_token_id", -1));
    if (eot >= 0) eos_ids_.insert(eot);

    // Register common stop / chat control tokens
    static const char* kStopNames[] = {
        "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<start_of_turn>", "<|im_start|>",
        "<eos>", "</s>", "<|eot_id|>"
    };
    for (const char* name : kStopNames) {
        int32_t id = find_token(name);
        if (id >= 0) eos_ids_.insert(id);
    }

    // Collect hidden control/chat IDs (suppressed during decode_token) vs special <...> tokens (matched atomically during encode).
    // IMPORTANT: Do NOT put token_type == 4 (USER_DEFINED) multi-space tokens like "▁▁▁▁" into hidden_control_ids_,
    // or decode_token() will swallow all Python/code indentation!
    if (bos_id_ >= 0) hidden_control_ids_.insert(bos_id_);
    for (int32_t id : eos_ids_) hidden_control_ids_.insert(id);

    auto is_byte_token = [](const std::string& tok) {
        return tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>';
    };
    auto is_bracketed_special = [](const std::string& tok) {
        return tok.size() >= 3 && tok.front() == '<' && tok.back() == '>';
    };

    if (const auto* ttypes = gguf.get_int_array("tokenizer.ggml.token_type")) {
        for (size_t i = 0; i < ttypes->size() && i < vocab_.size(); ++i) {
            const int32_t tid = static_cast<int32_t>(i);
            const auto tt = (*ttypes)[i];
            const std::string& tok = vocab_[i];
            if (is_byte_token(tok)) continue;
            if (tt == 3 || tt == 4) { // CONTROL or USER_DEFINED
                if (is_bracketed_special(tok)) {
                    special_ids_.insert(tid);
                    special_tokens_.emplace_back(tok, tid);
                }
            }
            if (tt == 2 || tt == 3) { // UNKNOWN or CONTROL
                if (tok != "<tool_call>" && tok != "</tool_call>") {
                    hidden_control_ids_.insert(tid);
                }
            }
            if (tok.rfind("<unused", 0) == 0 && !tok.empty() && tok.back() == '>') {
                hidden_control_ids_.insert(tid);
            }
        }
    }
    static const char* kChatSpecials[] = {
        "<|im_start|>", "<|im_end|>", "<start_of_turn>", "<end_of_turn>",
        "<bos>", "<eos>", "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<think>", "</think>"
    };
    static const char* kHiddenControlNames[] = {
        "<|im_start|>", "<|im_end|>", "<start_of_turn>", "<end_of_turn>",
        "<bos>", "<eos>", "<s>", "</s>", "<pad>", "<unk>",
        "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<think>", "</think>"
    };
    for (const char* s : kChatSpecials) {
        int32_t id = find_token(s);
        if (id >= 0 && !special_ids_.count(id)) {
            special_ids_.insert(id);
            special_tokens_.emplace_back(s, id);
        }
    }
    static const char* kToolSpecials[] = { "<tool_call>", "</tool_call>" };
    for (const char* s : kToolSpecials) {
        int32_t id = find_token(s);
        if (id >= 0) {
            hidden_control_ids_.erase(id);
            if (!special_ids_.count(id)) {
                special_ids_.insert(id);
                special_tokens_.emplace_back(s, id);
            }
        }
    }
    for (const char* s : kHiddenControlNames) {
        int32_t id = find_token(s);
        if (id >= 0) hidden_control_ids_.insert(id);
    }
    // Sort longest first so greedy match picks the longest special token
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    return true;
}

void Tokenizer::encode_segment_bpe(const std::string& seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    std::vector<std::string> syms;
    auto flush_chunk = [&](size_t s0, size_t s1) {
        if (s0 >= s1) return;
        syms.clear();
        syms.reserve(s1 - s0);
        for (size_t k = s0; k < s1; ++k) {
            syms.push_back(byte_to_utf8_[static_cast<unsigned char>(seg[k])]);
        }
        if (syms.size() >= 2) {
            syms = bpe_merge_symbols(std::move(syms), [&](const std::string& a, const std::string& b) {
                std::string pair_str = a;
                pair_str.push_back(' ');
                pair_str += b;
                auto it = merge_rank_.find(pair_str);
                return (it == merge_rank_.end()) ? kNoMergeKey : static_cast<float>(it->second);
            });
        }
        // Collapse consecutive metaspace symbols ("▁") into Gemma multi-space indentation tokens when present in vocab
        {
            const std::string ms = "\xE2\x96\x81";
            size_t i = 0;
            while (i < syms.size()) {
                if (syms[i] != ms) {
                    ++i;
                    continue;
                }
                size_t run = 1;
                while (i + run < syms.size() && syms[i + run] == ms && run < 32) {
                    ++run;
                }
                if (run >= 2) {
                    size_t matched_run = 0;
                    for (size_t try_run = run; try_run >= 2; --try_run) {
                        std::string merged;
                        merged.reserve(try_run * 3);
                        for (size_t k = 0; k < try_run; ++k) merged += ms;
                        if (find_token(merged) >= 0) {
                            syms[i] = std::move(merged);
                            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(i + 1),
                                       syms.begin() + static_cast<std::ptrdiff_t>(i + try_run));
                            matched_run = try_run;
                            break;
                        }
                    }
                    if (matched_run == 0) i += run;
                    else ++i;
                } else {
                    ++i;
                }
            }
        }

        for (const auto& s : syms) {
            int32_t id = find_token(s);
            if (id >= 0) {
                out.push_back(id);
            } else {
                for (size_t i = 0; i < s.size();) {
                    size_t len = utf8_char_len(static_cast<unsigned char>(s[i]));
                    if (i + len > s.size()) len = s.size() - i;
                    int32_t cid = find_token(s.substr(i, len));
                    if (cid >= 0) out.push_back(cid);
                    i += len;
                }
            }
        }
    };

    // Split into O(1)-length word runs on newline / space transitions so BPE is O(N) total
    size_t start = 0;
    for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '\n') {
            flush_chunk(start, i);
            flush_chunk(i, i + 1);
            start = i + 1;
        } else if (i > start && seg[i] == ' ' && seg[i - 1] != ' ') {
            flush_chunk(start, i);
            start = i;
        }
    }
    flush_chunk(start, seg.size());
}

void Tokenizer::encode_segment_spm(const std::string& seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    std::string sp;
    std::vector<std::string> syms;

    auto flush_chunk = [&](size_t s0, size_t s1) {
        if (s0 >= s1) return;
        // Replace ASCII spaces with SentencePiece metaspace ▁ (U+2581 = \xE2\x96\x81)
        sp.clear();
        sp.reserve((s1 - s0) * 2);
        for (size_t k = s0; k < s1; ++k) {
            if (seg[k] == ' ') sp += "\xE2\x96\x81";
            else sp.push_back(seg[k]);
        }

        syms.clear();
        for (size_t i = 0; i < sp.size();) {
            size_t len = utf8_char_len(static_cast<unsigned char>(sp[i]));
            if (i + len > sp.size()) len = sp.size() - i;
            syms.push_back(sp.substr(i, len));
            i += len;
        }

        // Collapse consecutive metaspace symbols ("▁") into Gemma multi-space indentation tokens BEFORE BPE merges
        // so leading indentation matches user_defined_symbols ("▁▁▁▁" + "print") instead of ("▁▁▁" + "▁print").
        {
            const std::string ms = "\xE2\x96\x81";
            size_t i = 0;
            while (i < syms.size()) {
                if (syms[i] != ms) {
                    ++i;
                    continue;
                }
                size_t run = 1;
                while (i + run < syms.size() && syms[i + run] == ms && run < 32) {
                    ++run;
                }
                if (run >= 2) {
                    size_t matched_run = 0;
                    for (size_t try_run = run; try_run >= 2; --try_run) {
                        std::string merged;
                        merged.reserve(try_run * 3);
                        for (size_t k = 0; k < try_run; ++k) merged += ms;
                        if (find_token(merged) >= 0) {
                            syms[i] = std::move(merged);
                            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(i + 1),
                                       syms.begin() + static_cast<std::ptrdiff_t>(i + try_run));
                            matched_run = try_run;
                            break;
                        }
                    }
                    if (matched_run == 0) i += run;
                    else ++i;
                } else {
                    ++i;
                }
            }
        }

        if (!merge_rank_.empty()) {
            // Gemma-3 BPE merges over SentencePiece symbols
            syms = bpe_merge_symbols(std::move(syms), [&](const std::string& a, const std::string& b) {
                std::string pair_str = a;
                pair_str.push_back(' ');
                pair_str += b;
                auto it = merge_rank_.find(pair_str);
                return (it == merge_rank_.end()) ? kNoMergeKey : static_cast<float>(it->second);
            });
        } else if (!scores_.empty()) {
            // Classic SentencePiece highest-score merge (negated score as the
            // heap key: smallest key wins, leftmost on ties — same choices
            // as the old left-to-right rescan).
            syms = bpe_merge_symbols(std::move(syms), [&](const std::string& a, const std::string& b) {
                std::string pair_str = a;
                pair_str += b;
                int32_t id = find_token(pair_str);
                if (id >= 0 && static_cast<size_t>(id) < scores_.size()) return -scores_[static_cast<size_t>(id)];
                return kNoMergeKey;
            });
        }

        for (const auto& s : syms) {
            int32_t id = find_token(s);
            if (id >= 0) {
                out.push_back(id);
            } else {
                // Byte fallback <0xXX>
                for (unsigned char b : s) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", b);
                    int32_t bid = find_token(hex);
                    if (bid >= 0) out.push_back(bid);
                }
            }
        }
    };

    // Split on newline / space boundaries so SPM merges never scale O(N^2) on long prompts
    size_t start = 0;
    for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '\n') {
            flush_chunk(start, i);
            flush_chunk(i, i + 1);
            start = i + 1;
        } else if (i > start && seg[i] == ' ' && seg[i - 1] != ' ') {
            flush_chunk(start, i);
            start = i;
        }
    }
    flush_chunk(start, seg.size());
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos && bos_id_ >= 0) out.push_back(bos_id_);

    size_t pos = 0;
    while (pos < text.size()) {
        // Check special tokens at current position
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (const auto& [sp, id] : special_tokens_) {
            if (pos + sp.size() <= text.size() && text.compare(pos, sp.size(), sp) == 0) {
                matched_id = id;
                matched_len = sp.size();
                break;
            }
        }
        if (matched_id >= 0) {
            out.push_back(matched_id);
            pos += matched_len;
            continue;
        }

        // Scan until next potential special token start ('<')
        size_t next = text.find('<', pos + 1);
        if (next == std::string::npos) next = text.size();
        std::string chunk = text.substr(pos, next - pos);
        if (mode_ == Mode::GPT2_BPE) {
            encode_segment_bpe(chunk, out);
        } else {
            encode_segment_spm(chunk, out);
        }
        pos = next;
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return "";
    if (hidden_control_ids_.count(id) || eos_ids_.count(id)) return "";
    const std::string& piece = vocab_[id];

    // Byte token <0xXX>
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        unsigned int b = 0;
        if (std::sscanf(piece.c_str(), "<0x%02X>", &b) == 1) {
            return std::string(1, static_cast<char>(b));
        }
    }

    if (mode_ == Mode::SPM) {
        std::string out;
        out.reserve(piece.size());
        for (size_t i = 0; i < piece.size();) {
            if (i + 3 <= piece.size() &&
                static_cast<unsigned char>(piece[i]) == 0xE2 &&
                static_cast<unsigned char>(piece[i + 1]) == 0x96 &&
                static_cast<unsigned char>(piece[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(piece[i++]);
            }
        }
        return out;
    }

    // GPT-2 byte-level BPE reverse mapping
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        size_t len = utf8_char_len(static_cast<unsigned char>(piece[i]));
        if (i + len > piece.size()) len = piece.size() - i;
        std::string sym = piece.substr(i, len);
        auto it = utf8_to_byte_.find(sym);
        if (it != utf8_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += sym;
        }
        i += len;
    }
    return out;
}

std::vector<int32_t> Tokenizer::format_chat(const std::vector<ChatMessage>& msgs,
                                            const std::string& arch,
                                            const std::string& assistant_prefill) const {
    std::ostringstream ss;
    // Prior native tool calls rendered back in each template's trained markup
    // (arguments already JSON text). Without this, assistant tool-call turns
    // vanished from history (content is null/empty) and models lost the thread.
    auto esc_name = [](const std::string& n) {
        std::string o;
        for (char c : n) { if (c == '"' || c == '\\') o.push_back('\\'); o.push_back(c); }
        return o;
    };
    auto tool_suffix = [&](const ChatMessage& m, int style) {
        if (m.tool_calls.empty()) return std::string();
        std::string o;
        if (style == 2) { // Mistral [TOOL_CALLS][{...},{...}]
            o += "[TOOL_CALLS][";
            for (size_t i = 0; i < m.tool_calls.size(); ++i) {
                if (i) o += ",";
                o += "{\"name\":\"" + esc_name(m.tool_calls[i].first) + "\",\"arguments\":" + m.tool_calls[i].second + "}";
            }
            o += "]";
            return o;
        }
        for (const auto& tc : m.tool_calls) {
            if (style == 1) // Llama-3 python_tag
                o += "<|python_tag|>{\"name\":\"" + esc_name(tc.first) + "\",\"parameters\":" + tc.second + "}";
            else // ChatML/Gemma <tool_call> blocks
                o += "<tool_call>{\"name\":\"" + esc_name(tc.first) + "\",\"arguments\":" + tc.second + "}</tool_call>";
        }
        return o;
    };
    const bool is_gemma = arch.find("gemma") != std::string::npos;
    if (is_gemma) {
        std::string pending_sys;
        for (const auto& m : msgs) {
            if (m.role == "system") {
                if (!pending_sys.empty()) pending_sys += "\n\n";
                pending_sys += m.content;
                continue;
            }
            const std::string role = (m.role == "assistant" || m.role == "model") ? "model" : "user";
            ss << "<start_of_turn>" << role << "\n";
            if (role == "user" && !pending_sys.empty()) {
                ss << pending_sys << "\n\n";
                pending_sys.clear();
            }
            ss << m.content << tool_suffix(m, 0) << "<end_of_turn>\n";
        }
        ss << "<start_of_turn>model\n";
        if (!assistant_prefill.empty()) ss << assistant_prefill;
        return encode(ss.str(), true);
    }

    // Llama-3 (and derivatives) use header tokens, NOT ChatML. Detect by
    // vocab, not arch string: emitting <|im_start|> text pieces into a
    // Llama-3 model made the system turn invisible to its trained format.
    if (has_token("<|start_header_id|>")) {
        for (const auto& m : msgs) {
            std::string role = m.role;
            if (role != "system" && role != "user" && role != "assistant" && role != "tool") role = "user";
            if (role == "tool") role = "user"; // harness already folds tool results into user text
            ss << "<|start_header_id|>" << role << "<|end_header_id|>\n\n" << m.content << tool_suffix(m, 1) << "<|eot_id|>";
        }
        ss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
        if (!assistant_prefill.empty()) ss << assistant_prefill;
        return encode(ss.str(), add_bos_default_);
    }

    // Mistral / Llama-2 style [INST] models (no ChatML tokens in vocab):
    // system text merges into the first instruction as <<SYS>>...<</SYS>>.
    if (has_token("[INST]") && !has_token("<|im_start|>")) {
        std::string pending_sys;
        bool first_inst = true;
        for (const auto& m : msgs) {
            if (m.role == "system") {
                if (!pending_sys.empty()) pending_sys += "\n\n";
                pending_sys += m.content;
                continue;
            }
            if (m.role == "assistant") {
                ss << m.content << tool_suffix(m, 2) << "</s>";
                continue;
            }
            ss << "[INST] ";
            if (first_inst && !pending_sys.empty()) {
                ss << "<<SYS>>\n" << pending_sys << "\n<</SYS>>\n\n";
                pending_sys.clear();
            }
            first_inst = false;
            ss << m.content << " [/INST]";
        }
        if (!pending_sys.empty()) ss << "[INST] <<SYS>>\n" << pending_sys << "\n<</SYS>>\n\n[input]\n [/INST]";
        if (!assistant_prefill.empty()) ss << assistant_prefill;
        return encode(ss.str(), add_bos_default_);
    }

    // Qwen2 / Qwen3 / Qwen4 / ChatML default
    bool want_think = false;
    if (!msgs.empty()) {
        const auto& last = msgs.back().content;
        if (last.find("/think") != std::string::npos) want_think = true;
    }
    // Skip Qwen3/Qwen4's long hidden monologue by default so replies stream immediately.
    // Also include the empty think block on past assistant turns (matching Qwen4's native
    // chat template) so consecutive turns preserve an identical token prefix for KV cache reuse.
    const bool is_qwen4 = arch.find("qwen4") != std::string::npos;
    const bool is_qwen3 = arch.find("qwen3") != std::string::npos;
    const char* empty_think = is_qwen4 ? "<think></think>" : "<think>\n\n</think>\n\n";
    const bool qwen_no_think = (is_qwen3 || is_qwen4) && !want_think;
    for (const auto& m : msgs) {
        ss << "<|im_start|>" << m.role << "\n";
        if (qwen_no_think && m.role == "assistant" && m.content.rfind("<think>", 0) != 0) {
            ss << empty_think;
        }
        ss << m.content << tool_suffix(m, 0) << "<|im_end|>\n";
    }
    ss << "<|im_start|>assistant\n";
    if (qwen_no_think) {
        ss << empty_think;
    }
    if (!assistant_prefill.empty()) ss << assistant_prefill;
    return encode(ss.str(), add_bos_default_);
}

} // namespace agy
