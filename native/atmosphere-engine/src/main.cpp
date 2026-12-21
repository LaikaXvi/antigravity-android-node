#include "model.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal JSON string extractor starting at opening '"'
bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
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
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
}

double extract_json_number(const std::string& body, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    skip_ws(body, p);
    char* end = nullptr;
    double v = std::strtod(body.c_str() + p, &end);
    return (end != body.c_str() + p) ? v : def;
}

std::string extract_json_string(const std::string& body, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return "";
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    ++p;
    skip_ws(body, p);
    std::string out;
    if (parse_json_string(body, p, out)) return out;
    return "";
}

std::vector<std::string> extract_json_stop(const std::string& body) {
    std::vector<std::string> out;
    size_t search_from = 0;
    while (search_from < body.size()) {
        size_t p = body.find("\"stop\"", search_from);
        if (p == std::string::npos) break;
        search_from = p + 6;
        if (p > 0 && body[p - 1] == '\\') continue;
        size_t colon = p + 6;
        skip_ws(body, colon);
        if (colon >= body.size() || body[colon] != ':') continue;
        size_t v = colon + 1;
        skip_ws(body, v);
        if (v < body.size() && body[v] == '[') {
            ++v;
            while (v < body.size()) {
                skip_ws(body, v);
                if (v >= body.size() || body[v] == ']') break;
                if (body[v] == ',') { ++v; continue; }
                if (body[v] == '"') {
                    std::string s;
                    if (parse_json_string(body, v, s) && !s.empty()) out.push_back(std::move(s));
                } else {
                    break;
                }
            }
            return out;
        } else if (v < body.size() && body[v] == '"') {
            std::string s;
            if (parse_json_string(body, v, s) && !s.empty()) out.push_back(std::move(s));
            return out;
        }
    }
    return out;
}

std::string sanitize_id(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    return out;
}

// Collect (name, arguments) entries from a raw OpenAI tool_calls JSON array:
// [{"id":...,"type":"function","function":{"name":N,"arguments":A}}, ...]
std::vector<std::pair<std::string, std::string>> extract_tool_call_entries(const std::string& arr) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t p = 0;
    while (true) {
        size_t b = arr.find('{', p);
        if (b == std::string::npos) break;
        size_t e = agy::agy_detail::json_balanced_end(arr, b);
        if (e == std::string::npos) break;
        std::string elem = arr.substr(b, e - b);
        // The function object carries name/arguments; fall back to the element itself.
        std::string target = elem;
        size_t fp = 0;
        if (agy::agy_detail::json_object_value_pos(elem, "function", fp)) {
            size_t fe = agy::agy_detail::json_balanced_end(elem, fp);
            if (fe != std::string::npos) target = elem.substr(fp, fe - fp);
        }
        agy::ToolCallEvent ev;
        if (agy::agy_detail::parse_tool_call_object(target, ev) && !ev.name.empty()) {
            out.emplace_back(ev.name, ev.arguments);
        }
        p = e;
    }
    return out;
}

// Tool function names from a request `tools` array (for native-tool validation).
std::vector<std::string> extract_tool_names(const std::string& body) {
    std::vector<std::string> names;
    size_t p = body.find("\"tools\"");
    if (p == std::string::npos) return names;
    p = body.find('[', p);
    if (p == std::string::npos) return names;
    size_t e = agy::agy_detail::json_balanced_end(body, p);
    if (e == std::string::npos) return names;
    std::string arr = body.substr(p, e - p);
    size_t q = 0;
    while (true) {
        size_t b = arr.find('{', q);
        if (b == std::string::npos) break;
        size_t be = agy::agy_detail::json_balanced_end(arr, b);
        if (be == std::string::npos) break;
        std::string elem = arr.substr(b, be - b);
        size_t fp = 0;
        std::string target = elem;
        if (agy::agy_detail::json_object_value_pos(elem, "function", fp)) {
            size_t fe = agy::agy_detail::json_balanced_end(elem, fp);
            if (fe != std::string::npos) target = elem.substr(fp, fe - fp);
        }
        size_t np = 0;
        std::string nm;
        if (agy::agy_detail::json_object_value_pos(target, "name", np) && agy::agy_detail::json_string_value(target, np, nm) && !nm.empty()) {
            names.push_back(nm);
        }
        q = be;
    }
    return names;
}

std::vector<agy::ChatMessage> extract_messages(const std::string& body) {
    std::vector<agy::ChatMessage> msgs;
    size_t p = body.find("\"messages\"");
    if (p == std::string::npos) return msgs;
    p = body.find('[', p);
    if (p == std::string::npos) return msgs;
    ++p;

    while (p < body.size()) {
        skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') { ++p; continue; }
        ++p;

        agy::ChatMessage m;
        int depth = 1;
        while (p < body.size() && depth > 0) {
            skip_ws(body, p);
            if (p >= body.size()) break;
            if (body[p] == '}') { --depth; ++p; break; }
            if (body[p] == ',') { ++p; continue; }
            if (body[p] != '"') { ++p; continue; }

            std::string k;
            if (!parse_json_string(body, p, k)) break;
            skip_ws(body, p);
            if (p < body.size() && body[p] == ':') ++p;
            skip_ws(body, p);

            if (p < body.size() && body[p] == '"') {
                std::string val;
                parse_json_string(body, p, val);
                if (k == "role") m.role = std::move(val);
                else if (k == "content") m.content = std::move(val);
            } else if (k == "tool_calls" && p < body.size() && body[p] == '[') {
                // Capture raw array, parse entries after the message loop below
                // (store temporarily in content-independent field via tool_calls).
                size_t e = agy::agy_detail::json_balanced_end(body, p);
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
                        parse_json_string(body, p, dummy);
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

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

bool recv_all(int fd, char* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, dst + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool send_bin_frame(int fd, uint8_t frame_type, const std::string& payload) {
    uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
    char hdr[5];
    hdr[0] = static_cast<char>(frame_type);
    std::memcpy(hdr + 1, &net_len, 4);
    if (!send_all(fd, hdr, 5)) return false;
    if (!payload.empty() && !send_all(fd, payload.data(), payload.size())) return false;
    return true;
}

void pin_cpu_mask(const std::string& hex_mask) {
    if (hex_mask.empty()) return;
    unsigned long mask = std::strtoul(hex_mask.c_str(), nullptr, 0);
    if (mask == 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i) {
        if ((mask >> i) & 1UL) CPU_SET(i, &set);
    }
    ::sched_setaffinity(0, sizeof(set), &set);
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8767;
    int ctx_size = 2048;
#if defined(__ANDROID__)
    // Default to ALL cores; the harness passes an explicit --threads for
    // eco/balanced profiles. (Was hard-coded 4, capping turbo at 4 cores
    // even on 8-core devices.)
    int threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (threads <= 0) threads = 4;
#else
    int threads = std::max(4, static_cast<int>(std::thread::hardware_concurrency()));
#endif
    int gpu_layers = 0;
    int gpu_budget_mb = 0; // --gpu-budget-mb: explicit Adreno upload budget (0 = auto-conservative)
    int prio = 0; // --prio N: request nice = -N (best effort; 0 = untouched)
    std::string cpu_mask;
    std::string kv_dir;
    std::string uds_path;
    std::string api_key = std::getenv("AGY_API_KEY") ? std::getenv("AGY_API_KEY") : "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model" || a == "-m") model_path = next();
        else if (a == "--host") host = next();
        else if (a == "--port" || a == "-p") port = std::atoi(next().c_str());
        else if (a == "--ctx-size" || a == "-c") ctx_size = std::atoi(next().c_str());
        else if (a == "--threads" || a == "-t") threads = std::atoi(next().c_str());
        else if (a == "--gpu-layers" || a == "-ngl") gpu_layers = std::atoi(next().c_str());
        else if (a == "--gpu-budget-mb") gpu_budget_mb = std::atoi(next().c_str());
        else if (a == "--cpu-mask") cpu_mask = next();
        else if (a == "--kv-dir") kv_dir = next();
        else if (a == "--uds") uds_path = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--prio") prio = std::atoi(next().c_str());
    }

    if (model_path.empty()) {
        std::cerr << "[atmosphere-engine] Usage: atmosphere-engine --model <path.gguf> [--host 127.0.0.1] [--port 8767] [--ctx-size 2048] [--threads N] [--gpu-layers 0] [--api-key TOKEN]\n";
        return 1;
    }

    std::string model_basename = model_path;
    {
        size_t slash = model_basename.find_last_of("/\\");
        if (slash != std::string::npos) model_basename = model_basename.substr(slash + 1);
    }

    // Process priority: --prio N asks for nice=-N (turbo). Unprivileged
    // processes may not be able to raise priority below 0 — best effort.
    // With no --cpu-mask the scheduler is free to spread pool threads over
    // all cores (turbo); a mask pins the main thread's affinity set, which
    // the ThreadPool then respects when choosing its 1:1 core pins.
    if (prio != 0) ::setpriority(PRIO_PROCESS, 0, -prio);
    pin_cpu_mask(cpu_mask);

    std::cerr << "[atmosphere-engine] v0.3.0 (Systematic 5-Stage Agentic FSM + Pinned-Head KV Context + Adreno/NEON Co-Exec) loading " << model_path << "...\n";
    agy::TransformerModel model;
    std::string err;
    if (!model.load(model_path, ctx_size, threads, gpu_layers, err, gpu_budget_mb)) {
        std::cerr << "[atmosphere-engine] Load failed: " << err << "\n";
        return 2;
    }
    const auto& cfg = model.config();
    std::cerr << "[atmosphere-engine] Ready! arch=" << cfg.arch
              << " layers=" << cfg.n_layers
              << " embd=" << cfg.n_embd
              << " heads=" << cfg.n_heads << "/" << cfg.n_kv_heads
              << " vocab=" << cfg.vocab_size
              << " ctx=" << cfg.max_ctx
              << " threads=" << threads << "\n";

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::cerr << "[atmosphere-engine] socket() failed\n";
        return 3;
    }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 8) != 0) {
        std::cerr << "[atmosphere-engine] bind/listen failed on " << host << ":" << port << "\n";
        ::close(srv);
        return 4;
    }
    std::cerr << "[atmosphere-engine] Listening on http://" << host << ":" << port << "\n";

    int srv_uds = -1;
    if (!uds_path.empty()) {
        ::unlink(uds_path.c_str());
        srv_uds = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (srv_uds >= 0) {
            sockaddr_un uaddr{};
            uaddr.sun_family = AF_UNIX;
            if (uds_path.size() < sizeof(uaddr.sun_path)) {
                std::strncpy(uaddr.sun_path, uds_path.c_str(), sizeof(uaddr.sun_path) - 1);
                if (::bind(srv_uds, reinterpret_cast<sockaddr*>(&uaddr), sizeof(uaddr)) == 0 && ::listen(srv_uds, 8) == 0) {
                    std::cerr << "[atmosphere-engine] Binary AF_UNIX IPC listening on " << uds_path << "\n";
                } else {
                    std::cerr << "[atmosphere-engine] AF_UNIX bind/listen failed on " << uds_path << "\n";
                    ::close(srv_uds);
                    srv_uds = -1;
                }
            } else {
                ::close(srv_uds);
                srv_uds = -1;
            }
        }
    }

    std::string active_conv_id;

    auto handle_chat_generation = [&](
        int cli,
        const std::string& body,
        const std::function<bool(const std::string&)>& emit_piece,
        const std::function<void(const std::string&, const std::string&)>& emit_status,
        const std::function<bool(const std::string& id, const std::string& name, const std::string& arguments)>& emit_tool_call
    ) -> std::string {
        auto msgs = extract_messages(body);
        std::string req_cid = sanitize_id(extract_json_string(body, "conversation_id"));
        agy::SamplerConfig sc;
        sc.temperature    = static_cast<float>(extract_json_number(body, "temperature", 0.7));
        sc.top_k          = static_cast<int>(extract_json_number(body, "top_k", 64));
        sc.top_p          = static_cast<float>(extract_json_number(body, "top_p", 0.95));
        sc.repeat_penalty = static_cast<float>(extract_json_number(body, "repeat_penalty", 1.08));
        sc.max_tokens     = static_cast<int>(extract_json_number(body, "max_tokens", 512));
        sc.stop           = extract_json_stop(body);
        sc.assistant_prefill = extract_json_string(body, "assistant_prefill");
        sc.grammar_mode   = agy::parse_agy_grammar_mode(extract_json_string(body, "agy_mode"));
        // Native OpenAI tool protocol: tools present + choice != "none" turns
        // on the interceptor (trained markup -> structured tool_call events)
        // instead of the legacy compat <tool_call> text protocol.
        {
            std::string choice = extract_json_string(body, "tool_choice");
            sc.tool_names = extract_tool_names(body);
            sc.native_tools = !sc.tool_names.empty() && choice != "none";
        }

        if (!kv_dir.empty() && !req_cid.empty() && req_cid != active_conv_id) {
            if (!active_conv_id.empty()) {
                emit_status("Saving previous conversation KV cache…", "");
                model.save_kv_snapshot_async(kv_dir + "/" + active_conv_id + ".kv");
            }
            emit_status("Checking flash KV cache…", "");
            auto tkv0 = std::chrono::steady_clock::now();
            int restored = model.load_kv_snapshot(kv_dir + "/" + req_cid + ".kv");
            auto kv_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - tkv0).count();
            if (restored > 0) {
                emit_status("",
                    "{\"id\":\"kv_restore\",\"status\":\"done\",\"label\":\"Restored " +
                    std::to_string(restored) + " cached tokens from flash\",\"durationMs\":" +
                    std::to_string(kv_ms) + "}");
            }
            active_conv_id = req_cid;
        }

        auto client_gone = [&]() -> bool {
            char c = 0;
            ssize_t r = ::recv(cli, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            return r == 0;
        };
        int n_gen = model.generate(msgs, sc, emit_piece, client_gone, emit_status,
            [&](const agy::ToolCallEvent& ev) {
                return emit_tool_call(ev.id, ev.name, ev.arguments);
            });
        std::cerr << "[atmosphere-engine] Generated " << n_gen << " tokens (" << model.last_tok_per_sec() << " tok/s)\n";
        return req_cid;
    };

    for (;;) {
        pollfd pfds[2];
        nfds_t nfds = 1;
        pfds[0] = {srv, POLLIN, 0};
        if (srv_uds >= 0) {
            pfds[1] = {srv_uds, POLLIN, 0};
            nfds = 2;
        }
        if (::poll(pfds, nfds, -1) <= 0) continue;

        if (srv_uds >= 0 && (pfds[1].revents & POLLIN)) {
            int ucli = ::accept(srv_uds, nullptr, nullptr);
            if (ucli >= 0) {
                uint32_t net_len = 0;
                if (recv_all(ucli, reinterpret_cast<char*>(&net_len), 4)) {
                    uint32_t blen = ntohl(net_len);
                    if (blen > 0 && blen <= 8 * 1024 * 1024) {
                        std::string ubody(blen, '\0');
                        if (recv_all(ucli, &ubody[0], blen)) {
                            std::string ucid = handle_chat_generation(
                                ucli,
                                ubody,
                                [&](const std::string& piece) {
                                    return send_bin_frame(ucli, 0x01, piece);
                                },
                                [&](const std::string& status, const std::string& phase_json) {
                                    if (!status.empty()) send_bin_frame(ucli, 0x02, status);
                                    if (!phase_json.empty()) send_bin_frame(ucli, 0x03, phase_json);
                                },
                                [&](const std::string& id, const std::string& name, const std::string& arguments) {
                                    // 0x06 = native tool call; payload is a JSON array of
                                    // OpenAI-shaped tool_call objects (one per event).
                                    std::string payload = "[{\"id\":\"" + json_escape(id) +
                                        "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(name) +
                                        "\",\"arguments\":\"" + json_escape(arguments) + "\"}}]";
                                    return send_bin_frame(ucli, 0x06, payload);
                                }
                            );
                            send_bin_frame(ucli, 0x04, "");
                            ::close(ucli);
                            if (!kv_dir.empty() && !ucid.empty()) {
                                model.save_kv_snapshot_async(kv_dir + "/" + ucid + ".kv");
                            }
                            continue;
                        }
                    }
                }
                send_bin_frame(ucli, 0x05, "Invalid binary IPC request");
                ::close(ucli);
            }
        }

        if (!(pfds[0].revents & POLLIN)) continue;
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        // Read HTTP headers
        std::string req;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && req.size() < 65536) {
            ssize_t n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            hdr_end = req.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) {
            ::close(cli);
            continue;
        }

        std::string headers = req.substr(0, hdr_end);
        std::string body = req.substr(hdr_end + 4);
        size_t content_len = 0;
        {
            std::string lower = headers;
            for (char& ch : lower) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            size_t cl = lower.find("content-length:");
            if (cl != std::string::npos) {
                content_len = static_cast<size_t>(std::strtoull(lower.c_str() + cl + 15, nullptr, 10));
            }
        }
        while (body.size() < content_len && body.size() < 8 * 1024 * 1024) {
            ssize_t n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, static_cast<size_t>(n));
        }

        // Parse request line
        std::istringstream rl(headers.substr(0, headers.find("\r\n")));
        std::string method, path;
        rl >> method >> path;

        if (method == "OPTIONS") {
            std::string pre =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n";
            send_str(cli, pre);
            ::close(cli);
            continue;
        }

        auto is_authorized = [&]() -> bool {
            if (api_key.empty()) return true;
            std::string lower_hdr = headers;
            for (char& ch : lower_hdr) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            size_t pos = lower_hdr.find("\nauthorization:");
            if (pos == std::string::npos) return false;
            size_t line_start = pos + 15;
            size_t line_end = headers.find("\r\n", line_start);
            std::string val = headers.substr(line_start, line_end == std::string::npos ? std::string::npos : line_end - line_start);
            size_t first = val.find_first_not_of(" \t");
            if (first == std::string::npos) return false;
            val = val.substr(first);
            size_t last = val.find_last_not_of(" \t\r\n");
            if (last != std::string::npos) val.resize(last + 1);
            return val == ("Bearer " + api_key);
        };

        if (method == "GET" && path == "/health") {
            std::ostringstream js;
            js << "{\"status\":\"ok\",\"engine\":\"atmosphere-engine\",\"version\":\"0.3.0\",\"arch\":\""
               << json_escape(cfg.arch) << "\",\"model\":\"" << json_escape(model_basename)
               << "\",\"threads\":" << threads
               << ",\"auth_required\":" << (api_key.empty() ? "false" : "true")
               << ",\"gpu_layers\":" << model.gpu_layers_loaded()
               << ",\"tok_per_sec\":" << model.last_tok_per_sec()
               << ",\"agentic_features\":[\"kv_prefix_rollback\",\"pinned_head_ctx\",\"tool_json_fsm\",\"code_tag_guard\",\"plan_mode\"]}";
            std::string payload = js.str();
            std::ostringstream resp;
            resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << payload.size() << "\r\nConnection: close\r\n\r\n" << payload;
            send_str(cli, resp.str());
            ::close(cli);
            continue;
        }

        if (!is_authorized()) {
            std::string err_body = "{\"error\":\"Unauthorized\"}";
            std::ostringstream resp;
            resp << "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << err_body.size() << "\r\nConnection: close\r\n\r\n" << err_body;
            send_str(cli, resp.str());
            ::close(cli);
            continue;
        }

        if (method == "GET" && path == "/v1/models") {
            std::ostringstream js;
            js << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_basename)
               << "\",\"object\":\"model\",\"owned_by\":\"atmosphere-engine\"}]}";
            std::string payload = js.str();
            std::ostringstream resp;
            resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << payload.size() << "\r\nConnection: close\r\n\r\n" << payload;
            send_str(cli, resp.str());
            ::close(cli);
            continue;
        }

        if (method == "POST" && path == "/v1/chat/completions") {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(cli, sse_hdr)) {
                ::close(cli);
                continue;
            }
            bool sent_tool_call = false;
            int tool_call_index = 0;
            std::string req_cid = handle_chat_generation(
                cli,
                body,
                [&](const std::string& piece) {
                    std::string ev = "data: {\"choices\":[{\"delta\":{\"content\":\"" + json_escape(piece) + "\"}}]}\n\n";
                    return send_str(cli, ev);
                },
                [&](const std::string& status, const std::string& phase_json) {
                    if (!status.empty()) {
                        send_str(cli, "data: {\"agy_status\":\"" + json_escape(status) + "\"}\n\n");
                    }
                    if (!phase_json.empty()) {
                        send_str(cli, "data: {\"agy_phase\":" + phase_json + "}\n\n");
                    }
                },
                [&](const std::string& id, const std::string& name, const std::string& arguments) {
                    sent_tool_call = true;
                    std::string ev = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":" +
                        std::to_string(tool_call_index++) +
                        ",\"id\":\"" + json_escape(id) +
                        "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(name) +
                        "\",\"arguments\":\"" + json_escape(arguments) + "\"}}]}}]}\n\n";
                    return send_str(cli, ev);
                }
            );
            if (sent_tool_call) {
                send_str(cli, "data: {\"choices\":[{\"finish_reason\":\"tool_calls\",\"delta\":{}}]}\n\n");
            }
            send_str(cli, "data: [DONE]\n\n");
            ::close(cli);
            // Persist updated KV cache snapshot AFTER closing client socket -> zero user-facing latency!
            if (!kv_dir.empty() && !req_cid.empty()) {
                model.save_kv_snapshot_async(kv_dir + "/" + req_cid + ".kv");
            }
            continue;
        }

        std::string nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
        send_str(cli, nf);
        ::close(cli);
    }
    return 0;
}
