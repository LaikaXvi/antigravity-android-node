#pragma once

// Top-level request-JSON extraction for the HTTP/UDS chat endpoints.
//
// Why this exists: the old extractors searched the raw body for the first
// `"temperature"` / `"messages"` / ... substring anywhere in the payload.
// A user message (code, JSON examples, tool output echoed back in history)
// containing e.g.  "messages": [ ... ]  as *text* therefore hijacked the
// parse — the escaped quotes inside a JSON string still contain the
// substring, and find() happily matched inside string values.
//
// Everything here goes through agy_detail::json_object_value_pos, which
// only matches keys at the top level of the request object and skips
// string/nested values wholesale, so lookalike text inside message
// content can never be mistaken for request fields.

#include "agentic_fsm.hpp"
#include "tokenizer.hpp"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace agy::req {

inline bool top_value_pos(const std::string& body, const std::string& key, size_t& vpos) {
    return agy_detail::json_object_value_pos(body, key, vpos);
}

inline double extract_json_number(const std::string& body, const std::string& key, double def) {
    size_t p = 0;
    if (!top_value_pos(body, key, p)) return def;
    if (p < body.size() && body[p] == '"') {
        std::string s;
        if (!agy_detail::json_string_value(body, p, s)) return def;
        char* end = nullptr;
        double v = std::strtod(s.c_str(), &end);
        return (end != s.c_str()) ? v : def;
    }
    char* end = nullptr;
    double v = (p < body.size()) ? std::strtod(body.c_str() + p, &end) : def;
    return (end != body.c_str() + p) ? v : def;
}

inline std::string extract_json_string(const std::string& body, const std::string& key) {
    size_t p = 0;
    if (!top_value_pos(body, key, p)) return "";
    std::string out;
    if (p < body.size() && body[p] == '"') agy_detail::json_string_value(body, p, out);
    return out;
}

inline std::vector<std::string> extract_json_stop(const std::string& body) {
    std::vector<std::string> out;
    size_t p = 0;
    if (!top_value_pos(body, "stop", p) || p >= body.size()) return out;
    if (body[p] == '"') {
        std::string s;
        if (agy_detail::json_string_value(body, p, s) && !s.empty()) out.push_back(std::move(s));
        return out;
    }
    if (body[p] != '[') return out;  // null / other: no stop strings
    size_t e = agy_detail::json_balanced_end(body, p);
    if (e == std::string::npos) return out;
    while (p < e) {
        size_t q = body.find('"', p);
        if (q == std::string::npos || q >= e) break;
        p = q;
        std::string s;
        if (!agy_detail::json_string_value(body, p, s)) break;
        if (!s.empty()) out.push_back(std::move(s));
    }
    return out;
}

inline std::string sanitize_id(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    return out;
}

// Collect (name, arguments) entries from a raw OpenAI tool_calls JSON array:
// [{"id":...,"type":"function","function":{"name":N,"arguments":A}}, ...]
inline std::vector<std::pair<std::string, std::string>> extract_tool_call_entries(const std::string& arr) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t p = 0;
    while (true) {
        size_t b = arr.find('{', p);
        if (b == std::string::npos) break;
        size_t e = agy_detail::json_balanced_end(arr, b);
        if (e == std::string::npos) break;
        std::string elem = arr.substr(b, e - b);
        // The function object carries name/arguments; fall back to the element itself.
        std::string target = elem;
        size_t fp = 0;
        if (agy_detail::json_object_value_pos(elem, "function", fp)) {
            size_t fe = agy_detail::json_balanced_end(elem, fp);
            if (fe != std::string::npos) target = elem.substr(fp, fe - fp);
        }
        agy::ToolCallEvent ev;
        if (agy_detail::parse_tool_call_object(target, ev) && !ev.name.empty()) {
            out.emplace_back(ev.name, ev.arguments);
        }
        p = e;
    }
    return out;
}

// Tool function names from a request `tools` array (for native-tool validation).
inline std::vector<std::string> extract_tool_names(const std::string& body) {
    std::vector<std::string> names;
    size_t p = 0;
    if (!top_value_pos(body, "tools", p)) return names;
    p = agy_detail::skip_json_ws(body, p);
    if (p >= body.size() || body[p] != '[') return names;
    size_t e = agy_detail::json_balanced_end(body, p);
    if (e == std::string::npos) return names;
    std::string arr = body.substr(p, e - p);
    size_t q = 0;
    while (true) {
        size_t b = arr.find('{', q);
        if (b == std::string::npos) break;
        size_t be = agy_detail::json_balanced_end(arr, b);
        if (be == std::string::npos) break;
        std::string elem = arr.substr(b, be - b);
        size_t fp = 0;
        std::string target = elem;
        if (agy_detail::json_object_value_pos(elem, "function", fp)) {
            size_t fe = agy_detail::json_balanced_end(elem, fp);
            if (fe != std::string::npos) target = elem.substr(fp, fe - fp);
        }
        size_t np = 0;
        std::string nm;
        if (agy_detail::json_object_value_pos(target, "name", np) && agy_detail::json_string_value(target, np, nm) && !nm.empty()) {
            names.push_back(nm);
        }
        q = be;
    }
    return names;
}

inline std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t p = 0;
    if (!top_value_pos(body, "messages", p)) return msgs;
    p = agy_detail::skip_json_ws(body, p);
    if (p >= body.size() || body[p] != '[') return msgs;
    ++p;

    auto skip_ws = [&](size_t& x) { x = agy_detail::skip_json_ws(body, x); };

    while (p < body.size()) {
        skip_ws(p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') { ++p; continue; }
        ++p;

        ChatMessage m;
        int depth = 1;
        while (p < body.size() && depth > 0) {
            skip_ws(p);
            if (p >= body.size()) break;
            if (body[p] == '}') { --depth; ++p; break; }
            if (body[p] == ',') { ++p; continue; }
            if (body[p] != '"') { ++p; continue; }

            std::string k;
            if (!agy_detail::json_string_value(body, p, k)) break;
            skip_ws(p);
            if (p < body.size() && body[p] == ':') ++p;
            skip_ws(p);

            if (p < body.size() && body[p] == '"') {
                std::string val;
                agy_detail::json_string_value(body, p, val);
                if (k == "role") m.role = std::move(val);
                else if (k == "content") m.content = std::move(val);
            } else if (k == "tool_calls" && p < body.size() && body[p] == '[') {
                size_t e = agy_detail::json_balanced_end(body, p);
                if (e != std::string::npos) {
                    m.tool_calls = extract_tool_call_entries(body.substr(p, e - p));
                    p = e;
                } else {
                    break;
                }
            } else {
                // Skip non-string value (nested object/array/primitive)
                int sub = 0;
                while (p < body.size()) {
                    char ch = body[p];
                    if (ch == '"') {
                        std::string dummy;
                        agy_detail::json_string_value(body, p, dummy);
                        continue;
                    }
                    if (ch == '{' || ch == '[') ++sub;
                    else if (ch == '}' || ch == ']') {
                        if (sub == 0) break;
                        --sub;
                    } else if (ch == ',' && sub == 0) {
                        break;
                    }
                    ++p;
                }
            }
        }
        if (!m.role.empty() && (!m.content.empty() || !m.tool_calls.empty())) {
            msgs.push_back(std::move(m));
        }
    }
    return msgs;
}

} // namespace agy::req
