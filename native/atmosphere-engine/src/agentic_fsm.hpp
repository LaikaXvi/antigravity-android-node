#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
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

// ---------------------------------------------------------------------------
// Native tool-call streaming interceptor.
//
// When a request carries OpenAI `tools`, instruct models emit tool calls in
// their trained markup instead of prose. This interceptor sits between the
// sampler and the token sink: it holds back any suffix that could be the
// start of a tool-call marker (markers split across tokens are the norm),
// buffers a complete tool-call block, parses it into (name, arguments), and
// reports it via `completed` so the server can emit a REAL delta.tool_calls
// chunk (HTTP) / 0x06 frame (UDS) instead of leaking markup as content.
// Supported wire shapes (what the models were actually trained to emit):
//   Qwen/Hermes/ChatML : <tool_call>{"name":N,"arguments":A}</tool_call>
//   Mistral            : [TOOL_CALLS][{"name":N,"arguments":A}, ...]
//   Llama-3.x          : <|python_tag|>{"name":N,"parameters":A}
//   Bare JSON (any)    : {"name":N,"arguments":A} as the first content
// ---------------------------------------------------------------------------

struct ToolCallEvent {
    std::string id;
    std::string name;
    std::string arguments; // JSON text (object string verbatim, or string contents)
};

namespace agy_detail {

inline bool json_string_value(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u': {
                    if (pos + 4 <= s.size()) {
                        unsigned int cp = 0;
                        std::sscanf(s.substr(pos, 4).c_str(), "%x", &cp);
                        pos += 4;
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

// Index just past the balanced JSON value starting at s[start] ('{' or '['),
// or std::string::npos if incomplete. String/escape aware.
inline size_t json_balanced_end(const std::string& s, size_t start) {
    if (start >= s.size() || (s[start] != '{' && s[start] != '[')) return std::string::npos;
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = start; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') {
            if (--depth == 0) return i + 1;
        }
    }
    return std::string::npos;
}

inline size_t skip_json_ws(const std::string& s, size_t p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    return p;
}

// Find `"key"` at the top level of a JSON object slice; on hit, pos is just
// past the ':' and leading whitespace of the value.
inline bool json_object_value_pos(const std::string& obj, const std::string& key, size_t& vpos) {
    size_t p = skip_json_ws(obj, 0);
    if (p < obj.size() && obj[p] == '{') ++p; // step inside the object
    std::string k;
    while (p < obj.size()) {
        p = skip_json_ws(obj, p);
        if (p >= obj.size() || obj[p] == '}') break;
        if (obj[p] == ',') { ++p; continue; }
        if (obj[p] != '"') break;
        if (!json_string_value(obj, p, k)) break;
        p = skip_json_ws(obj, p);
        if (p >= obj.size() || obj[p] != ':') break;
        ++p;
        p = skip_json_ws(obj, p);
        if (k == key) { vpos = p; return true; }
        // skip this value
        if (p < obj.size() && (obj[p] == '{' || obj[p] == '[')) {
            size_t e = json_balanced_end(obj, p);
            if (e == std::string::npos) return false;
            p = e;
        } else if (p < obj.size() && obj[p] == '"') {
            std::string dummy;
            if (!json_string_value(obj, p, dummy)) return false;
        } else {
            while (p < obj.size() && obj[p] != ',' && obj[p] != '}') ++p;
        }
    }
    return false;
}

inline bool parse_tool_call_object(const std::string& obj, ToolCallEvent& ev) {
    size_t vp = 0;
    if (!json_object_value_pos(obj, "name", vp)) return false;
    if (!json_string_value(obj, vp, ev.name) || ev.name.empty()) return false;
    ev.arguments = "{}";
    size_t ap = 0;
    if (json_object_value_pos(obj, "arguments", ap) || json_object_value_pos(obj, "parameters", ap)) {
        if (ap < obj.size() && obj[ap] == '"') {
            std::string v;
            if (json_string_value(obj, ap, v)) ev.arguments = v;
        } else if (ap < obj.size() && (obj[ap] == '{' || obj[ap] == '[')) {
            size_t e = json_balanced_end(obj, ap);
            if (e != std::string::npos) ev.arguments = obj.substr(ap, e - ap);
        }
    }
    return true;
}

} // namespace agy_detail

class ToolCallInterceptor {
public:
    explicit ToolCallInterceptor(std::vector<std::string> tool_names = {})
        : tool_names_(std::move(tool_names)) {}

    // Feed one decoded piece. Returns content safe to emit now (may be "").
    // Completed tool calls (0 or more) are appended to `completed`.
    std::string feed(const std::string& piece, std::vector<ToolCallEvent>& completed) {
        if (done_) return "";
        pending_ += piece;
        std::string emit;
        while (true) {
            if (state_ == State::Normal) {
                // Bare-JSON tool call at the very start of generation.
                if (!emitted_any_ && !bare_checked_) {
                    size_t p = agy_detail::skip_json_ws(pending_, 0);
                    if (p < pending_.size() && pending_[p] == '{') {
                        size_t e = agy_detail::json_balanced_end(pending_, p);
                        if (e == std::string::npos) {
                            if (pending_.size() > 16384) { bare_checked_ = true; continue; }
                            break; // wait for more
                        }
                        ToolCallEvent ev;
                        std::string obj = pending_.substr(p, e - p);
                        if (agy_detail::parse_tool_call_object(obj, ev) && name_allowed(ev.name)) {
                            ev.id = next_id();
                            completed.push_back(std::move(ev));
                            done_ = true;
                            return emit;
                        }
                        bare_checked_ = true;
                        continue; // fall through to normal marker scan / emit
                    }
                    if (p < pending_.size()) bare_checked_ = true;
                    else break; // only whitespace so far; wait
                }
                // Earliest full marker?
                size_t best_pos = std::string::npos;
                int best_kind = -1;
                for (int k = 0; k < 3; ++k) {
                    size_t f = pending_.find(kMarkers[k]);
                    if (f != std::string::npos && (best_pos == std::string::npos || f < best_pos)) {
                        best_pos = f; best_kind = k;
                    }
                }
                if (best_pos != std::string::npos) {
                    emit += pending_.substr(0, best_pos);
                    if (best_pos > 0) emitted_any_ = true;
                    tool_buf_ = pending_.substr(best_pos);
                    pending_.clear();
                    kind_ = best_kind;
                    state_ = State::InTool;
                    continue;
                }
                // Hold back a suffix that is a proper prefix of some marker.
                size_t hold = 0;
                for (int k = 0; k < 3; ++k) {
                    const std::string& m = kMarkers[k];
                    size_t maxl = std::min(pending_.size(), m.size() - 1);
                    for (size_t len = maxl; len > 0; --len) {
                        if (pending_.compare(pending_.size() - len, len, m, 0, len) == 0) {
                            hold = std::max(hold, len);
                            break;
                        }
                    }
                }
                size_t emit_len = pending_.size() - hold;
                emit += pending_.substr(0, emit_len);
                if (emit_len > 0) emitted_any_ = true;
                pending_.erase(0, emit_len);
                break;
            }
            // InTool: accumulate and look for completion.
            if (!pending_.empty()) { tool_buf_ += pending_; pending_.clear(); }
            {
                size_t before = completed.size();
                if (!try_complete(completed)) break;
                if (completed.size() == before) emit += tool_buf_; // malformed block: surface raw as content
                done_ = true;
                break;
            }
        }
        return emit;
    }

    // End of generation: return anything still held (incomplete markup is
    // surfaced as plain content, exactly as the compat path would show it).
    std::string flush() {
        if (done_) { pending_.clear(); tool_buf_.clear(); return ""; }
        std::string out = (state_ == State::InTool) ? tool_buf_ : pending_;
        pending_.clear(); tool_buf_.clear();
        return out;
    }

    bool done() const { return done_; }
    bool in_tool() const { return state_ == State::InTool; }

private:
    enum class State { Normal, InTool };
    static constexpr const char* kMarkers[3] = {"<tool_call>", "[TOOL_CALLS]", "<|python_tag|>"};

    std::string next_id() { return "call_" + std::to_string(call_index_++); }
    bool name_allowed(const std::string& n) const {
        if (tool_names_.empty()) return true;
        return std::find(tool_names_.begin(), tool_names_.end(), n) != tool_names_.end();
    }

    bool try_complete(std::vector<ToolCallEvent>& completed) {
        if (kind_ == 0) { // <tool_call>{...}</tool_call>
            size_t close = tool_buf_.find("</tool_call>");
            if (close == std::string::npos) return false;
            finish_array(tool_buf_.substr(0, close), completed, false);
            return true;
        }
        if (kind_ == 1) { // [TOOL_CALLS][{...},...]
            size_t p = agy_detail::skip_json_ws(tool_buf_, std::string(kMarkers[1]).size());
            if (p >= tool_buf_.size()) return false;
            size_t e = agy_detail::json_balanced_end(tool_buf_, p);
            if (e == std::string::npos) return false;
            finish_array(tool_buf_.substr(p, e - p), completed, true);
            return true;
        }
        // <|python_tag|>{...}
        size_t p = agy_detail::skip_json_ws(tool_buf_, std::string(kMarkers[2]).size());
        if (p >= tool_buf_.size()) return false;
        size_t e = agy_detail::json_balanced_end(tool_buf_, p);
        if (e == std::string::npos) return false;
        finish_array(tool_buf_.substr(p, e - p), completed, false);
        return true;
    }

    // Parse one JSON object (array=false) or a JSON array of objects
    // (array=true) into events. Unparseable blocks surface as content via
    // flush semantics: caller treats no-event completion as done with the
    // raw text already consumed — instead we re-emit nothing and let the
    // harness fall back to its own text parsing of content (empty here).
    void finish_array(const std::string& text, std::vector<ToolCallEvent>& completed, bool array) {
        size_t count_before = completed.size();
        if (!array) {
            size_t b = text.find('{');
            if (b != std::string::npos) {
                ToolCallEvent ev;
                size_t e = agy_detail::json_balanced_end(text, b);
                if (e != std::string::npos && agy_detail::parse_tool_call_object(text.substr(b, e - b), ev) && name_allowed(ev.name)) {
                    ev.id = next_id();
                    completed.push_back(std::move(ev));
                }
            }
        } else {
            size_t p = 0;
            while (p < text.size()) {
                size_t b = text.find('{', p);
                if (b == std::string::npos) break;
                size_t e = agy_detail::json_balanced_end(text, b);
                if (e == std::string::npos) break;
                ToolCallEvent ev;
                if (agy_detail::parse_tool_call_object(text.substr(b, e - b), ev) && name_allowed(ev.name)) {
                    ev.id = next_id();
                    completed.push_back(std::move(ev));
                }
                p = e;
            }
        }
        (void)count_before;
    }

    std::vector<std::string> tool_names_;
    State state_ = State::Normal;
    int kind_ = -1;
    bool done_ = false;
    bool emitted_any_ = false;
    bool bare_checked_ = false;
    int call_index_ = 0;
    std::string pending_;
    std::string tool_buf_;
};

} // namespace agy
