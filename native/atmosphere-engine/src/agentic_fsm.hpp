#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace agy {

enum class AgyGrammarMode {
    NONE = 0,
    TOOL_JSON = 1,
    CODE_TAG = 2,
    PLAN = 3
};

inline AgyGrammarMode parse_agy_grammar_mode(const std::string& raw) {
    if (raw == "tool_json") return AgyGrammarMode::TOOL_JSON;
    if (raw == "code_tag") return AgyGrammarMode::CODE_TAG;
    if (raw == "plan") return AgyGrammarMode::PLAN;
    return AgyGrammarMode::NONE;
}

/**
 * Compacts an overflowing prompt while pinning its head (<bos> + system prompt / tool definitions)
 * so the KV-cache prefix and tool instructions survive deep multi-step reasoning loops.
 */
inline void compact_prompt_preserving_head(std::vector<int32_t>& prompt,
                                           int max_prompt,
                                           int preferred_head = 512) {
    if (max_prompt <= 0 || static_cast<int>(prompt.size()) <= max_prompt) return;
    if (preferred_head <= 0 || max_prompt < 64) {
        prompt.erase(prompt.begin(), prompt.end() - max_prompt);
        return;
    }
    const int keep_head = std::min(preferred_head, max_prompt * 3 / 4);
    const int keep_tail = max_prompt - keep_head;
    if (keep_head <= 0 || keep_tail <= 0 ||
        keep_head + keep_tail >= static_cast<int>(prompt.size())) {
        return;
    }
    prompt.erase(prompt.begin() + keep_head, prompt.end() - keep_tail);
}

/**
 * Streaming RFC-8259 JSON balance state machine for `<tool_call>{...}` outputs on small local models:
 *  - Tracks `{}` nesting and string/escape state starting from `assistant_prefill`.
 *  - Auto-escapes raw `\n`, `\r`, `\t` inside string literals so multi-line snippets stay valid JSON.
 *  - Signals `should_stop = true` on the exact closing `}` of the root JSON object so trailing
 *    hallucinated prose or second tool calls never execute.
 */
class ToolJsonFsm {
public:
    void seed(const std::string& prefill) {
        size_t start = 0;
        size_t tag = prefill.find("<tool_call>");
        if (tag != std::string::npos) {
            size_t brace = prefill.find('{', tag + 11);
            if (brace == std::string::npos) return;
            start = brace;
        } else {
            size_t brace = prefill.find('{');
            if (brace == std::string::npos) return;
            start = brace;
        }
        bool dummy_stop = false;
        feed_internal(prefill.substr(start), dummy_stop, false);
    }

    std::string feed(const std::string& piece, bool& should_stop) {
        should_stop = false;
        if (done_) {
            should_stop = true;
            return "";
        }
        return feed_internal(piece, should_stop, true);
    }

    bool is_done() const { return done_; }

private:
    bool started_ = false;
    int depth_ = 0;
    bool in_str_ = false;
    bool esc_ = false;
    bool done_ = false;

    std::string feed_internal(const std::string& s, bool& should_stop, bool emit_output) {
        std::string out;
        if (emit_output) out.reserve(s.size() + 4);
        for (size_t i = 0; i < s.size(); ++i) {
            const char c = s[i];
            if (!started_) {
                if (emit_output) out.push_back(c);
                if (c == '{') {
                    started_ = true;
                    depth_ = 1;
                }
                continue;
            }
            if (in_str_) {
                if (esc_) {
                    if (emit_output) out.push_back(c);
                    esc_ = false;
                } else if (c == '\\') {
                    if (emit_output) out.push_back(c);
                    esc_ = true;
                } else if (c == '"') {
                    if (emit_output) out.push_back(c);
                    in_str_ = false;
                } else if (c == '\n') {
                    if (emit_output) out += "\\n";
                } else if (c == '\r') {
                    if (emit_output) out += "\\r";
                } else if (c == '\t') {
                    if (emit_output) out += "\\t";
                } else {
                    if (emit_output) out.push_back(c);
                }
            } else {
                if (emit_output) out.push_back(c);
                if (c == '"') {
                    in_str_ = true;
                } else if (c == '{') {
                    ++depth_;
                } else if (c == '}') {
                    --depth_;
                    if (depth_ <= 0) {
                        done_ = true;
                        should_stop = true;
                        break;
                    }
                }
            }
        }
        return out;
    }
};

/**
 * Guards `<write_file path="...">` / `<edit_file path="...">` streaming output against accidental
 * opening Markdown code fences (` ```python\n `) right after the tag header without adding latency
 * to normal code.
 */
class CodeTagGuard {
public:
    void seed(const std::string& prefill) {
        header_closed_ = (prefill.find('>') != std::string::npos);
        checked_first_line_ = false;
        saw_fence_start_ = false;
        line_buf_.clear();
    }

    std::string feed(const std::string& piece) {
        if (checked_first_line_) return piece;
        std::string out;
        out.reserve(piece.size());
        for (size_t i = 0; i < piece.size(); ++i) {
            const char c = piece[i];
            if (checked_first_line_) {
                out.append(piece, i, piece.size() - i);
                break;
            }
            if (!header_closed_) {
                out.push_back(c);
                if (c == '>') header_closed_ = true;
                continue;
            }
            // Buffer potential leading backtick fence line; otherwise emit immediately.
            if (!saw_fence_start_) {
                if (c == '`' ) {
                    saw_fence_start_ = true;
                    line_buf_.push_back(c);
                } else if (c == '\n' || c == '\r' || c == ' ' || c == '\t') {
                    line_buf_.push_back(c);
                } else {
                    out += line_buf_;
                    line_buf_.clear();
                    out.push_back(c);
                    checked_first_line_ = true;
                }
            } else {
                line_buf_.push_back(c);
                if (c == '\n') {
                    if (!is_fence_line(line_buf_)) {
                        out += line_buf_;
                    }
                    line_buf_.clear();
                    checked_first_line_ = true;
                } else if (line_buf_.size() > 36) {
                    out += line_buf_;
                    line_buf_.clear();
                    checked_first_line_ = true;
                }
            }
        }
        return out;
    }

private:
    bool header_closed_ = false;
    bool checked_first_line_ = false;
    bool saw_fence_start_ = false;
    std::string line_buf_;

    static bool is_fence_line(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        return i + 3 <= s.size() && s[i] == '`' && s[i + 1] == '`' && s[i + 2] == '`';
    }
};

} // namespace agy
