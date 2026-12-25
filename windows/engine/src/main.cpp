#include "model.hpp"
#include "request_parse.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;
inline void close_socket(socket_t s) { ::closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
inline void close_socket(socket_t s) { ::close(s); }
#endif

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

// Request-JSON extraction lives in request_parse.hpp (top-level-key aware;
// see that header for why substring search over the raw body was unsafe).


// Bound every accepted socket so a stalled/slow-loris client cannot park
// the single generation pipeline forever. 120s is far above normal
// header/body transfer and inter-token gaps (progress heartbeats are
// emitted far more often), but finite.
inline void set_sock_timeouts(socket_t fd, int sec = 120) {
#ifdef _WIN32
    DWORD ms = static_cast<DWORD>(sec) * 1000u;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    timeval tv{};
    tv.tv_sec = sec;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

bool send_all(socket_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int chunk = static_cast<int>(std::min<size_t>(len - sent, 1 << 20));
        int n = ::send(fd, data + sent, chunk, 0);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(socket_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

#ifndef _WIN32
bool recv_all(socket_t fd, char* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, dst + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool send_bin_frame(socket_t fd, uint8_t frame_type, const std::string& payload) {
    uint32_t net_len = htonl(static_cast<uint32_t>(payload.size()));
    char hdr[5];
    hdr[0] = static_cast<char>(frame_type);
    std::memcpy(hdr + 1, &net_len, 4);
    if (!send_all(fd, hdr, 5)) return false;
    if (!payload.empty() && !send_all(fd, payload.data(), payload.size())) return false;
    return true;
}
#endif

void pin_cpu_mask(const std::string& hex_mask) {
    if (hex_mask.empty()) return;
    unsigned long long mask = std::strtoull(hex_mask.c_str(), nullptr, 0);
    if (mask == 0) return;
#ifdef _WIN32
    SetProcessAffinityMask(GetCurrentProcess(), static_cast<DWORD_PTR>(mask));
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i) {
        if ((mask >> i) & 1ULL) CPU_SET(i, &set);
    }
    ::sched_setaffinity(0, sizeof(set), &set);
#endif
}

} // namespace

using namespace agy::req;

int main(int argc, char** argv) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[atmosphere-engine] WSAStartup failed\n";
        return 1;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif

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
    int moe_top_k = 0;     // --moe-top-k N: optional active MoE expert cap (0 = model default)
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
        else if (a == "--moe-top-k") moe_top_k = std::atoi(next().c_str());
        else if (a == "--cpu-mask") cpu_mask = next();
        else if (a == "--kv-dir") kv_dir = next();
        else if (a == "--uds") uds_path = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--prio") prio = std::atoi(next().c_str());
    }

    if (model_path.empty()) {
        std::cerr << "[atmosphere-engine] Usage: atmosphere-engine --model <path.gguf> [--host 127.0.0.1] [--port 8767] [--ctx-size 2048] [--threads N] [--gpu-layers 0] [--moe-top-k 0] [--api-key TOKEN]\n";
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
#ifdef _WIN32
    if (prio > 0) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#else
    if (prio != 0) ::setpriority(PRIO_PROCESS, 0, -prio);
#endif
    pin_cpu_mask(cpu_mask);

    std::cerr << "[atmosphere-engine] v0.3.0 (Systematic 5-Stage Agentic FSM + Pinned-Head KV Context + OpenCL/SIMD Co-Exec) loading " << model_path << "...\n";
    agy::TransformerModel model;
    std::string err;
    if (!model.load(model_path, ctx_size, threads, gpu_layers, err, gpu_budget_mb)) {
        std::cerr << "[atmosphere-engine] Load failed: " << err << "\n";
        return 2;
    }
    if (moe_top_k > 0) {
        model.set_moe_top_k_cap(moe_top_k);
    }
    const auto& cfg = model.config();
    std::cerr << "[atmosphere-engine] Ready! arch=" << cfg.arch
              << " layers=" << cfg.n_layers
              << " embd=" << cfg.n_embd
              << " heads=" << cfg.n_heads << "/" << cfg.n_kv_heads
              << " vocab=" << cfg.vocab_size
              << " ctx=" << cfg.max_ctx
              << " threads=" << threads << "\n";

    socket_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSocket) {
        std::cerr << "[atmosphere-engine] socket() failed\n";
        return 3;
    }
    int opt = 1;
#ifdef _WIN32
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 8) != 0) {
        std::cerr << "[atmosphere-engine] bind/listen failed on " << host << ":" << port << "\n";
        close_socket(srv);
        return 4;
    }
    std::cerr << "[atmosphere-engine] Listening on http://" << host << ":" << port << "\n";

#ifndef _WIN32
    socket_t srv_uds = kInvalidSocket;
    if (!uds_path.empty()) {
        ::unlink(uds_path.c_str());
        srv_uds = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (srv_uds != kInvalidSocket) {
            sockaddr_un uaddr{};
            uaddr.sun_family = AF_UNIX;
            if (uds_path.size() < sizeof(uaddr.sun_path)) {
                std::strncpy(uaddr.sun_path, uds_path.c_str(), sizeof(uaddr.sun_path) - 1);
                if (::bind(srv_uds, reinterpret_cast<sockaddr*>(&uaddr), sizeof(uaddr)) == 0 && ::listen(srv_uds, 8) == 0) {
                    std::cerr << "[atmosphere-engine] Binary AF_UNIX IPC listening on " << uds_path << "\n";
                } else {
                    std::cerr << "[atmosphere-engine] AF_UNIX bind/listen failed on " << uds_path << "\n";
                    close_socket(srv_uds);
                    srv_uds = kInvalidSocket;
                }
            } else {
                close_socket(srv_uds);
                srv_uds = kInvalidSocket;
            }
        }
    }
#else
    if (!uds_path.empty()) {
        std::cerr << "[atmosphere-engine] --uds ignored on Windows; using HTTP/SSE TCP on " << host << ":" << port << "\n";
    }
#endif

    std::string active_conv_id;

    std::recursive_mutex gen_mutex;
    auto handle_chat_generation = [&](
        socket_t cli,
        const std::string& body,
        const std::function<bool(const std::string&)>& emit_piece,
        const std::function<void(const std::string&, const std::string&)>& emit_status,
        const std::function<bool(const std::string& id, const std::string& name, const std::string& arguments)>& emit_tool_call
    ) -> std::string {
        std::lock_guard<std::recursive_mutex> gen_lock(gen_mutex);
        auto msgs = extract_messages(body);
        std::string req_cid = sanitize_id(extract_json_string(body, "conversation_id"));
        agy::SamplerConfig sc;
        sc.temperature    = static_cast<float>(extract_json_number(body, "temperature", 0.7));
        sc.top_k          = static_cast<int>(extract_json_number(body, "top_k", 64));
        sc.top_p          = static_cast<float>(extract_json_number(body, "top_p", 0.95));
        sc.repeat_penalty = static_cast<float>(extract_json_number(body, "repeat_penalty", 1.08));
        sc.min_p = static_cast<float>(extract_json_number(body, "min_p", 0.0));
        sc.frequency_penalty = static_cast<float>(extract_json_number(body, "frequency_penalty", 0.0));
        sc.presence_penalty = static_cast<float>(extract_json_number(body, "presence_penalty", 0.0));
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
#ifdef _WIN32
            WSAPOLLFD pfd{};
            pfd.fd = cli;
            pfd.events = POLLIN;
            if (::WSAPoll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR))) {
                char c = 0;
                int r = ::recv(cli, &c, 1, MSG_PEEK);
                return r == 0 || (pfd.revents & (POLLHUP | POLLERR));
            }
            return false;
#else
            char c = 0;
            ssize_t r = ::recv(cli, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            return r == 0;
#endif
        };
        int n_gen = model.generate(msgs, sc, emit_piece, client_gone, emit_status,
            [&](const agy::ToolCallEvent& ev) {
                return emit_tool_call(ev.id, ev.name, ev.arguments);
            });
        std::cerr << "[atmosphere-engine] Generated " << n_gen << " tokens (" << model.last_tok_per_sec() << " tok/s)\n";
        return req_cid;
    };

    // Per-connection handlers run on detached threads: generation itself
    // is serialized by gen_mutex inside handle_chat_generation, but
    // /health and /v1/models no longer queue behind a minutes-long
    // generation (the old single-threaded accept loop made the Kotlin
    // harness's 1s health check time out mid-turn, which it treated as
    // a dead engine and restarted it).
#ifndef _WIN32
    auto handle_uds_client = [&](socket_t ucli) {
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
                            close_socket(ucli);
                            if (!kv_dir.empty() && !ucid.empty()) {
                                std::lock_guard<std::recursive_mutex> lock(gen_mutex);
                                model.save_kv_snapshot_async(kv_dir + "/" + ucid + ".kv");
                            }
                            return;
                        }
                    }
                }
                send_bin_frame(ucli, 0x05, "Invalid binary IPC request");
                close_socket(ucli);
    };
#endif

    auto handle_tcp_client = [&](socket_t cli) {
        int nodelay = 1;
#ifdef _WIN32
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif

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
            close_socket(cli);
            return;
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
        constexpr size_t kMaxBodyBytes = 8 * 1024 * 1024;
        if (content_len > kMaxBodyBytes) {
            std::string err_body = "{\"error\":\"Request body too large\"}";
            std::ostringstream resp;
            resp << "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << err_body.size() << "\r\nConnection: close\r\n\r\n" << err_body;
            send_str(cli, resp.str());
            close_socket(cli);
            return;
        }
        bool body_complete = true;
        while (body.size() < content_len) {
            ssize_t n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) { body_complete = false; break; }
            body.append(buf, static_cast<size_t>(n));
        }
        if (!body_complete) {
            // Client vanished mid-body (or hit the socket timeout): never
            // generate from a truncated prompt.
            std::string err_body = "{\"error\":\"Incomplete request body\"}";
            std::ostringstream resp;
            resp << "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << err_body.size() << "\r\nConnection: close\r\n\r\n" << err_body;
            send_str(cli, resp.str());
            close_socket(cli);
            return;
        }

        // Parse request line
        std::istringstream rl(headers.substr(0, headers.find("\r\n")));
        std::string method, path;
        rl >> method >> path;
        // Tolerate query strings ("/health?probe=1") from generic clients.
        if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);

        if (method == "OPTIONS") {
            std::string pre =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n";
            send_str(cli, pre);
            close_socket(cli);
            return;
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
               << ",\"spec_accept_rate\":" << model.spec_accept_rate()
               << ",\"agentic_features\":[\"kv_prefix_rollback\",\"pinned_head_ctx\",\"tool_json_fsm\",\"code_tag_guard\",\"plan_mode\"]}";
            std::string payload = js.str();
            std::ostringstream resp;
            resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << payload.size() << "\r\nConnection: close\r\n\r\n" << payload;
            send_str(cli, resp.str());
            close_socket(cli);
            return;
        }

        if (!is_authorized()) {
            std::string err_body = "{\"error\":\"Unauthorized\"}";
            std::ostringstream resp;
            resp << "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                 << "Access-Control-Allow-Origin: *\r\nContent-Length: "
                 << err_body.size() << "\r\nConnection: close\r\n\r\n" << err_body;
            send_str(cli, resp.str());
            close_socket(cli);
            return;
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
            close_socket(cli);
            return;
        }

        if (method == "POST" && path == "/v1/chat/completions") {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(cli, sse_hdr)) {
                close_socket(cli);
                return;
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
            close_socket(cli);
            // Persist updated KV cache snapshot AFTER closing client socket -> zero user-facing latency!
            if (!kv_dir.empty() && !req_cid.empty()) {
                std::lock_guard<std::recursive_mutex> lock(gen_mutex);
                model.save_kv_snapshot_async(kv_dir + "/" + req_cid + ".kv");
            }
            return;
        }

        std::string nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
        send_str(cli, nf);
        close_socket(cli);
    };

    for (;;) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        if (::WSAPoll(&pfd, 1, -1) <= 0) continue;

        if (pfd.revents & POLLIN) {
            socket_t cli = ::accept(srv, nullptr, nullptr);
            if (cli != kInvalidSocket) {
                set_sock_timeouts(cli);
                try {
                    std::thread([h = handle_tcp_client, cli]() { h(cli); }).detach();
                } catch (...) {
                    handle_tcp_client(cli);
                }
            }
        }
#else
        pollfd pfds[2];
        nfds_t nfds = 1;
        pfds[0] = {srv, POLLIN, 0};
        if (srv_uds != kInvalidSocket) {
            pfds[1] = {srv_uds, POLLIN, 0};
            nfds = 2;
        }
        if (::poll(pfds, nfds, -1) <= 0) continue;

        if (srv_uds != kInvalidSocket && (pfds[1].revents & POLLIN)) {
            socket_t ucli = ::accept(srv_uds, nullptr, nullptr);
            if (ucli != kInvalidSocket) {
                set_sock_timeouts(ucli);
                try {
                    std::thread([h = handle_uds_client, ucli]() { h(ucli); }).detach();
                } catch (...) {
                    handle_uds_client(ucli);
                }
            }
        }

        if (pfds[0].revents & POLLIN) {
            socket_t cli = ::accept(srv, nullptr, nullptr);
            if (cli != kInvalidSocket) {
                set_sock_timeouts(cli);
                try {
                    std::thread([h = handle_tcp_client, cli]() { h(cli); }).detach();
                } catch (...) {
                    handle_tcp_client(cli);
                }
            }
        }
#endif
    }
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
