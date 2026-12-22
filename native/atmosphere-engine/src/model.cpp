#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <random>
#include <sys/resource.h>
#include <unistd.h>

#if defined(AGY_ARM64_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define AGY_USE_NEON 1
#endif

namespace agy {

namespace {

inline bool uses_q8k(const TensorView* tv) {
    return tv && (tv->type == GgmlType::Q4_K || tv->type == GgmlType::Q6_K);
}

bool find_ngram_draft(const std::vector<int32_t>& hist,
                      int32_t cur_tok,
                      int32_t draft[3]) {
    constexpr size_t kSkipHeader = 64;
    if (hist.size() < kSkipHeader + 7) return false;
    const size_t min_scan = std::max(kSkipHeader + 2, (hist.size() > 1024) ? (hist.size() - 1024) : (kSkipHeader + 2));
    const size_t start_m = hist.size() - 4;
    if (start_m < min_scan) return false;
    const int32_t p1 = hist[hist.size() - 1];
    const int32_t p2 = hist[hist.size() - 2];

    for (size_t m = start_m; m >= min_scan; --m) {
        if (hist[m] == cur_tok && hist[m - 1] == p1 && hist[m - 2] == p2) {
            draft[0] = hist[m + 1];
            draft[1] = hist[m + 2];
            draft[2] = hist[m + 3];
            return true;
        }
        if (m == min_scan) break;
    }
    return false;
}

bool load_norm_vec(const GgufFile& gguf, const std::string& name, int expected, std::vector<float>& out) {
    const auto* tv = gguf.find_tensor(name);
    if (!tv) return false;
    out.resize(static_cast<size_t>(expected));
    dequantize_row(*tv, 0, out.data(), expected);
    return true;
}

std::string json_escape_local(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

std::string make_phase_json(const std::string& id, const std::string& state, const std::string& label, int64_t dur_ms = -1) {
    std::string js = "{\"id\":\"" + json_escape_local(id) +
                     "\",\"status\":\"" + json_escape_local(state) +
                     "\",\"label\":\"" + json_escape_local(label) + "\"";
    if (dur_ms >= 0) {
        js += ",\"durationMs\":" + std::to_string(dur_ms);
    }
    js += "}";
    return js;
}

} // namespace

TransformerModel::~TransformerModel() {
    stop_warmup_.store(true, std::memory_order_release);
    if (warmup_thread_.joinable()) {
        warmup_thread_.join();
    }
    if (meminfo_fd_ >= 0) {
        ::close(meminfo_fd_);
        meminfo_fd_ = -1;
    }
}

size_t TransformerModel::avail_ram_mb() const {
    if (meminfo_fd_ < 0) return 0;
    char buf[512];
    const ssize_t n = ::pread(meminfo_fd_, buf, sizeof(buf) - 1, 0);
    if (n <= 0) return 0;
    buf[n] = '\0';
    const char* p = std::strstr(buf, "MemAvailable:");
    if (!p) return 0;
    p += 13;
    while (*p == ' ' || *p == '\t') ++p;
    const unsigned long long kb = std::strtoull(p, nullptr, 10);
    return static_cast<size_t>(kb / 1024ULL);
}

void TransformerModel::ensure_kv_capacity(int needed_tokens) {
    if (needed_tokens <= kv_cap_) return;
    if (cfg_.max_ctx > 0 && kv_cap_ >= cfg_.max_ctx) return;
    int next_cap = std::max(256, kv_cap_);
    while (next_cap < needed_tokens) next_cap += 256;
    if (cfg_.max_ctx > 0) next_cap = std::min(next_cap, cfg_.max_ctx);
    if (next_cap <= kv_cap_) return;
    const size_t new_elems = static_cast<size_t>(next_cap) * static_cast<size_t>(kv_blocks_per_pos_);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        k_cache_[l].resize(new_elems);
        v_cache_[l].resize(new_elems);
    }
    kv_cap_ = next_cap;
}

void TransformerModel::maybe_trim_layer_cache(int layer_idx) {
    // DELIBERATELY DISABLED (was: MADV_DONTNEED the last quarter of layers
    // whenever MemAvailable < 750 MB, checked EVERY token).
    // MemAvailable already EXCLUDES reclaimable page cache, so this guard
    // fired precisely when eviction was unnecessary — and then every
    // following token re-faulted those layers back from SSD, turning
    // decode into a page-fault storm. The kernel reclaims page cache
    // under real pressure far better than a userspace heuristic can.
    (void)layer_idx;
}

bool TransformerModel::load(const std::string& gguf_path, int max_ctx, int n_threads, int gpu_layers, std::string& err, int gpu_budget_mb) {
    if (!gguf_.open(gguf_path, err)) return false;

    cfg_.arch = gguf_.get_str("general.architecture", "qwen3");
    cfg_.is_gemma  = cfg_.arch.find("gemma") != std::string::npos;
    cfg_.is_gemma3 = cfg_.arch.find("gemma3") != std::string::npos;
    // GGUF Gemma-3 norm weights already have +1 baked in by llama.cpp convert_hf_to_gguf.py;
    // only raw HF weights need +1, so keep rms_add_one = false for standard GGUF files.
    cfg_.rms_add_one = false;
    cfg_.use_geglu = cfg_.is_gemma;

    auto k = [&](const std::string& suffix) { return cfg_.arch + "." + suffix; };

    cfg_.n_embd = static_cast<int>(gguf_.get_int(k("embedding_length"), 0));
    cfg_.n_layers = static_cast<int>(gguf_.get_int(k("block_count"), 0));
    cfg_.n_expert = static_cast<int>(gguf_.get_int(k("expert_count"), 0));
    cfg_.n_expert_used = static_cast<int>(gguf_.get_int(k("expert_used_count"), 0));
    cfg_.n_ff_exp = static_cast<int>(gguf_.get_int(k("expert_feed_forward_length"), 0));
    cfg_.n_ff_shexp = static_cast<int>(gguf_.get_int(k("expert_shared_feed_forward_length"), 0));
    cfg_.n_heads = static_cast<int>(gguf_.get_int(k("attention.head_count"), 0));
    cfg_.n_kv_heads = static_cast<int>(gguf_.get_int(k("attention.head_count_kv"), cfg_.n_heads));
    cfg_.head_dim = static_cast<int>(gguf_.get_int(k("attention.key_length"),
                                                   cfg_.n_heads > 0 ? cfg_.n_embd / cfg_.n_heads : 0));
    cfg_.n_ff = static_cast<int>(gguf_.get_int(k("feed_forward_length"), 0));
    cfg_.rms_eps = static_cast<float>(gguf_.get_float(k("attention.layer_norm_rms_epsilon"), 1e-6));
    cfg_.rope_freq_base = static_cast<float>(gguf_.get_float(k("rope.freq_base"), 1000000.0));
    cfg_.rope_local_freq_base = static_cast<float>(gguf_.get_float(k("rope.local_freq_base"), 10000.0));
    cfg_.rope_global_scale = static_cast<float>(gguf_.get_float(k("rope.scaling.factor"), cfg_.is_gemma3 ? 8.0 : 1.0));
    cfg_.sliding_window = static_cast<int>(gguf_.get_int(k("attention.sliding_window"), cfg_.is_gemma3 ? 1024 : 0));
    cfg_.max_ctx = std::max(256, max_ctx);
    cfg_.embd_scale = cfg_.is_gemma ? std::sqrt(static_cast<float>(cfg_.n_embd)) : 1.0f;

    if (cfg_.n_embd <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 || cfg_.head_dim <= 0) {
        err = "Unsupported or incomplete GGUF metadata for arch: " + cfg_.arch;
        return false;
    }

    if (!tokenizer_.init(gguf_, cfg_.arch, err)) return false;
    cfg_.vocab_size = tokenizer_.vocab_size();

    tok_embd_ = gguf_.require_tensor("token_embd.weight", err);
    if (!tok_embd_) return false;
    output_weight_ = gguf_.find_tensor("output.weight");
    if (!output_weight_) output_weight_ = tok_embd_; // tied embeddings (Gemma-3 / Qwen)

    if (!load_norm_vec(gguf_, "output_norm.weight", cfg_.n_embd, output_norm_) &&
        !load_norm_vec(gguf_, "final_norm.weight", cfg_.n_embd, output_norm_) &&
        !load_norm_vec(gguf_, "norm.weight", cfg_.n_embd, output_norm_) &&
        !load_norm_vec(gguf_, "output_norm.0.weight", cfg_.n_embd, output_norm_)) {
        std::cerr << "[atmosphere-engine] Warning: output_norm.weight not found for arch=" << cfg_.arch
                  << "; defaulting to unit norm vector\n";
        output_norm_.assign(static_cast<size_t>(cfg_.n_embd), 1.0f);
    }

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!load_norm_vec(gguf_, p + "attn_norm.weight", cfg_.n_embd, lw.attn_norm)) {
            err = "Missing " + p + "attn_norm.weight";
            return false;
        }
        load_norm_vec(gguf_, p + "post_attention_norm.weight", cfg_.n_embd, lw.post_attn_norm);
        if (!load_norm_vec(gguf_, p + "ffn_norm.weight", cfg_.n_embd, lw.ffn_norm)) {
            if (!lw.post_attn_norm.empty()) {
                // Qwen3.5/3.6/4 MoE stores pre-FFN norm as post_attention_norm.weight
                lw.ffn_norm = lw.post_attn_norm;
                lw.post_attn_norm.clear();
            } else {
                err = "Missing " + p + "ffn_norm.weight";
                return false;
            }
        }
        load_norm_vec(gguf_, p + "post_ffw_norm.weight", cfg_.n_embd, lw.post_ffn_norm);
        load_norm_vec(gguf_, p + "attn_q_norm.weight", cfg_.head_dim, lw.q_norm);
        load_norm_vec(gguf_, p + "attn_k_norm.weight", cfg_.head_dim, lw.k_norm);

        // Detect Gated DeltaNet linear-attention layers first (Qwen3.5/3.6/4 hybrid layers)
        lw.ssm_in     = gguf_.find_tensor(p + "ssm_in.weight");
        lw.ssm_out    = gguf_.find_tensor(p + "ssm_out.weight");
        lw.ssm_a      = gguf_.find_tensor(p + "ssm_a");
        lw.ssm_dt     = gguf_.find_tensor(p + "ssm_dt.bias");
        lw.ssm_conv1d = gguf_.find_tensor(p + "ssm_conv1d.weight");
        lw.is_deltanet = (lw.ssm_in != nullptr && lw.ssm_out != nullptr);

        if (!lw.is_deltanet) {
            lw.wq = gguf_.require_tensor(p + "attn_q.weight", err);
            lw.wk = gguf_.require_tensor(p + "attn_k.weight", err);
            lw.wv = gguf_.require_tensor(p + "attn_v.weight", err);
            lw.wo = gguf_.require_tensor(p + "attn_output.weight", err);
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo) {
                return false;
            }
        }
        if (cfg_.n_expert > 0) {
            lw.ffn_gate_inp   = gguf_.find_tensor(p + "ffn_gate_inp.weight");
            lw.ffn_gate_exps  = gguf_.find_tensor(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps    = gguf_.find_tensor(p + "ffn_up_exps.weight");
            lw.ffn_down_exps  = gguf_.find_tensor(p + "ffn_down_exps.weight");
            lw.ffn_gate_shexp = gguf_.find_tensor(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp   = gguf_.find_tensor(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp = gguf_.find_tensor(p + "ffn_down_shexp.weight");
            if (!lw.ffn_gate_inp || !lw.ffn_gate_exps || !lw.ffn_up_exps || !lw.ffn_down_exps) {
                // Fall back to dense FFN if this layer is dense (hybrid MoE models)
                lw.w_gate = gguf_.require_tensor(p + "ffn_gate.weight", err);
                lw.w_up   = gguf_.require_tensor(p + "ffn_up.weight", err);
                lw.w_down = gguf_.require_tensor(p + "ffn_down.weight", err);
                if (!lw.w_gate || !lw.w_up || !lw.w_down) return false;
            }
        } else {
            lw.w_gate = gguf_.require_tensor(p + "ffn_gate.weight", err);
            lw.w_up   = gguf_.require_tensor(p + "ffn_up.weight", err);
            lw.w_down = gguf_.require_tensor(p + "ffn_down.weight", err);
            if (!lw.w_gate || !lw.w_up || !lw.w_down) return false;
        }
    }

    // Optional Qwen4 on-disk N-Gram embedding table (mmap zero-copy row lookup) & MTP head
    ngram_embd_  = gguf_.find_tensor("ngram_embd.weight");
    if (!ngram_embd_) ngram_embd_ = gguf_.find_tensor("per_layer_token_embd.weight");
    mtp_norm_    = gguf_.find_tensor("mtp.norm.weight");
    mtp_fc_      = gguf_.find_tensor("mtp.fc.weight");
    mtp_lm_head_ = gguf_.find_tensor("mtp.lm_head.weight");
    if (!mtp_lm_head_) mtp_lm_head_ = output_weight_;

    deltanet_states_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        if (layers_[l].is_deltanet) {
            deltanet_states_[l].init(cfg_.n_heads, cfg_.head_dim);
        }
    }

    // Allocate Q8_0 KV cache lazily in 256-token chunks (~20 MB initial vs 160 MB upfront -> keeps GGUF hot!)
    kv_dim_ = cfg_.n_kv_heads * cfg_.head_dim;
    kv_blocks_per_pos_ = kv_dim_ / 32;
    kv_cap_ = 0;
    k_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    v_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    ensure_kv_capacity(256);
    cached_tokens_.clear();

    // Compute lightweight model signature so KV snapshots are only loaded for matching model+dims
    model_sig_ = static_cast<uint64_t>(gguf_.file_size()) ^
                 (static_cast<uint64_t>(cfg_.n_layers) << 40) ^
                 (static_cast<uint64_t>(cfg_.n_embd) << 24) ^
                 (static_cast<uint64_t>(cfg_.vocab_size) << 4) ^
                 static_cast<uint64_t>(kv_dim_);

    // Allocate reusable scratch buffers once
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    x_.resize(static_cast<size_t>(cfg_.n_embd));
    xb_.resize(static_cast<size_t>(std::max(cfg_.n_embd, q_dim)));
    xb2_.resize(static_cast<size_t>(cfg_.n_embd));
    q_.resize(static_cast<size_t>(q_dim));
    k_.resize(static_cast<size_t>(kv_dim_));
    v_.resize(static_cast<size_t>(kv_dim_));
    att_.resize(static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.max_ctx));
    h1_.resize(static_cast<size_t>(cfg_.n_ff));
    h2_.resize(static_cast<size_t>(cfg_.n_ff));
    logits_.resize(static_cast<size_t>(cfg_.vocab_size));
    q8_buf_.resize(static_cast<size_t>(std::max({cfg_.n_embd, q_dim, cfg_.n_ff}) / 32 + 1));
    q8k_buf_.resize(static_cast<size_t>(std::max({cfg_.n_embd, q_dim, cfg_.n_ff}) / 256 + 1));

    const int half_head = cfg_.head_dim / 2;
    rope_inv_global_.resize(static_cast<size_t>(half_head));
    rope_inv_local_.resize(static_cast<size_t>(half_head));
    rope_cos_.resize(static_cast<size_t>(half_head));
    rope_sin_.resize(static_cast<size_t>(half_head));
    for (int i = 0; i < half_head; ++i) {
        const float exp_f = static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim);
        rope_inv_global_[static_cast<size_t>(i)] = 1.0f / std::pow(cfg_.rope_freq_base, exp_f);
        rope_inv_local_[static_cast<size_t>(i)]  = 1.0f / std::pow(cfg_.rope_local_freq_base, exp_f);
    }

    // Pre-allocate batch scratchpads once for kBatchChunk tokens (zero prefill heap churn)
    const size_t b_chunk = static_cast<size_t>(kBatchChunk);
    b_x_.resize(b_chunk * static_cast<size_t>(cfg_.n_embd));
    b_xb_.resize(b_chunk * static_cast<size_t>(std::max(cfg_.n_embd, q_dim)));
    b_xb2_.resize(b_chunk * static_cast<size_t>(cfg_.n_embd));
    b_q_.resize(b_chunk * static_cast<size_t>(q_dim));
    b_k_.resize(b_chunk * static_cast<size_t>(kv_dim_));
    b_v_.resize(b_chunk * static_cast<size_t>(kv_dim_));
    b_h1_.resize(b_chunk * static_cast<size_t>(cfg_.n_ff));
    b_h2_.resize(b_chunk * static_cast<size_t>(cfg_.n_ff));
    b_xq8_.resize(b_chunk * static_cast<size_t>(std::max({cfg_.n_embd, q_dim, cfg_.n_ff}) / 32 + 1));
    b_xq8k_.resize(b_chunk * static_cast<size_t>(std::max({cfg_.n_embd, q_dim, cfg_.n_ff}) / 256 + 1));

    if (meminfo_fd_ >= 0) ::close(meminfo_fd_);
    meminfo_fd_ = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    ram_guard_logged_ = false;

    pool_ = std::make_unique<ThreadPool>(n_threads);
    if (!pool_->pinned_cores().empty()) {
        std::cerr << "[atmosphere-engine] ThreadPool 1:1 pinned cores (threads=" << pool_->size() << "):";
        for (int cid : pool_->pinned_cores()) std::cerr << " cpu" << cid;
        std::cerr << "\n";
    }

    // Always self-test layer-0 wq CPU speed & Q8_K/Q8_0 parity
    double cpu_wq_ms = 0.0;
    if (cfg_.n_layers > 0 && layers_[0].wq) {
        const auto* l0_wq = layers_[0].wq;
        std::vector<float> tx(static_cast<size_t>(cfg_.n_embd));
        for (int i = 0; i < cfg_.n_embd; ++i) tx[i] = static_cast<float>((i % 17) - 8) * 0.125f;
        std::vector<BlockQ8_0_F32> tx_q8(static_cast<size_t>(cfg_.n_embd / 32));
        std::vector<BlockQ8_K> tx_q8k(static_cast<size_t>(std::max(1, cfg_.n_embd / 256)));
        const bool l0_q8k = uses_q8k(l0_wq) && (cfg_.n_embd % 256 == 0);
        if (l0_q8k) quantize_row_q8_k(tx.data(), tx_q8k.data(), cfg_.n_embd);
        else quantize_row_q8_0(tx.data(), tx_q8.data(), cfg_.n_embd);

        std::vector<float> yc(static_cast<size_t>(q_dim), 0.0f);
        matvec(*pool_, *l0_wq, tx.data(), l0_q8k ? nullptr : tx_q8.data(), l0_q8k ? tx_q8k.data() : nullptr, yc.data(), q_dim, cfg_.n_embd);
        auto tc0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; ++r) {
            matvec(*pool_, *l0_wq, tx.data(), l0_q8k ? nullptr : tx_q8.data(), l0_q8k ? tx_q8k.data() : nullptr, yc.data(), q_dim, cfg_.n_embd);
        }
        cpu_wq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() / 3.0;

        std::vector<float> row0(static_cast<size_t>(cfg_.n_embd), 0.0f);
        dequantize_row(*l0_wq, 0, row0.data(), cfg_.n_embd);
        double ref0 = 0.0;
        for (int i = 0; i < cfg_.n_embd; ++i) ref0 += static_cast<double>(row0[i]) * static_cast<double>(tx[i]);
        const float cpu_err = std::fabs(yc[0] - static_cast<float>(ref0));
        char c_buf[32];
        std::snprintf(c_buf, sizeof(c_buf), "%.2f", cpu_wq_ms);
        std::cerr << "[atmosphere-engine] CPU NEON " << (l0_q8k ? "Q8_K" : "Q8_0")
                  << " wq_ms=" << c_buf << " err=" << cpu_err << "\n";
    }

    // Phase 2: Adreno OpenCL + CPU NEON Concurrent Co-Execution with empirical speed & parity gate
    gpu_layers_loaded_ = 0;
    if (gpu_layers > 0 && cfg_.n_layers > 0) {
        std::string cl_info;
        if (cl_.init(cl_info)) {
            const auto& l0 = layers_[0];
            bool use_opencl = (l0.wq && l0.w_up && l0.w_gate)
                           && cl_.upload_tensor(l0.wq)
                           && cl_.upload_tensor(l0.w_up);
            if (use_opencl) {
                const int q_dim = cfg_.n_heads * cfg_.head_dim;
                std::vector<float> tx(static_cast<size_t>(cfg_.n_embd));
                for (int i = 0; i < cfg_.n_embd; ++i) tx[i] = static_cast<float>((i % 17) - 8) * 0.125f;
                std::vector<float> yg(static_cast<size_t>(q_dim), 0.0f);
                std::vector<float> y_gate(static_cast<size_t>(cfg_.n_ff), 0.0f);
                std::vector<float> y_up(static_cast<size_t>(cfg_.n_ff), 0.0f);

                // Untimed warmup absorbs Qualcomm Adreno shader JIT overhead
                cl_.matvec(l0.wq, tx.data(), yg.data(), q_dim, cfg_.n_embd);
                cl_.matvec(l0.w_up, tx.data(), y_up.data(), cfg_.n_ff, cfg_.n_embd);

                auto tw0 = std::chrono::steady_clock::now();
                const bool ok_g = cl_.matvec(l0.wq, tx.data(), yg.data(), q_dim, cfg_.n_embd);
                double gpu_wq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                for (int rep = 0; rep < 2; ++rep) { // min-of-3: single-shot timings are noise-dominated
                    auto tr0 = std::chrono::steady_clock::now();
                    cl_.matvec(l0.wq, tx.data(), yg.data(), q_dim, cfg_.n_embd);
                    gpu_wq_ms = std::min(gpu_wq_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count());
                }

                // Parity check for Q4_K / Q6_K GEMV & GEMM on l0.wq and l0.w_up
                std::vector<float> row0(static_cast<size_t>(cfg_.n_embd), 0.0f);
                dequantize_row(*l0.wq, 0, row0.data(), cfg_.n_embd);
                double ref0 = 0.0;
                for (int i = 0; i < cfg_.n_embd; ++i) ref0 += static_cast<double>(row0[i]) * static_cast<double>(tx[i]);
                const float q4k_gemv_err = std::fabs(yg[0] - static_cast<float>(ref0));

                std::vector<float> row_up0(static_cast<size_t>(cfg_.n_embd), 0.0f);
                dequantize_row(*l0.w_up, 0, row_up0.data(), cfg_.n_embd);
                double ref_up0 = 0.0;
                for (int i = 0; i < cfg_.n_embd; ++i) ref_up0 += static_cast<double>(row_up0[i]) * static_cast<double>(tx[i]);
                const float wup_gemv_err = std::fabs(y_up[0] - static_cast<float>(ref_up0));

                const float batch_scales[4] = {1.0f, 0.5f, -0.5f, 0.25f};
                std::vector<float> tx4(static_cast<size_t>(4) * cfg_.n_embd);
                for (int b = 0; b < 4; ++b) {
                    for (int i = 0; i < cfg_.n_embd; ++i) {
                        tx4[static_cast<size_t>(b) * cfg_.n_embd + i] = tx[i] * batch_scales[b];
                    }
                }
                std::vector<float> yg4(static_cast<size_t>(4) * q_dim, 0.0f);
                const bool ok_g4 = cl_.matmul_batch(l0.wq, tx4.data(), yg4.data(), 4, q_dim, cfg_.n_embd);
                float q4k_gemm_err = 0.0f;
                for (int b = 0; b < 4; ++b) {
                    q4k_gemm_err = std::max(q4k_gemm_err, std::fabs(yg4[static_cast<size_t>(b) * q_dim] - static_cast<float>(ref0) * batch_scales[b]));
                }

                // Empirical CPU-dual vs GPU+CPU Concurrent Co-Execution benchmark on Layer-0 FFN (w_gate + w_up)
                const bool ffn_need_k = uses_q8k(l0.w_gate) || uses_q8k(l0.w_up);
                const bool ffn_need_0 = !uses_q8k(l0.w_gate) || !uses_q8k(l0.w_up);
                std::vector<BlockQ8_K> ffn_q8k(ffn_need_k ? static_cast<size_t>(cfg_.n_embd / 256) : 0);
                std::vector<BlockQ8_0_F32> ffn_q8(ffn_need_0 ? static_cast<size_t>(cfg_.n_embd / 32) : 0);
                if (ffn_need_k) quantize_row_q8_k(tx.data(), ffn_q8k.data(), cfg_.n_embd);
                if (ffn_need_0) quantize_row_q8_0(tx.data(), ffn_q8.data(), cfg_.n_embd);
                const BlockQ8_0_F32* pq8 = ffn_need_0 ? ffn_q8.data() : nullptr;
                const BlockQ8_K* pq8k = ffn_need_k ? ffn_q8k.data() : nullptr;

                matvec_dual(*pool_, *l0.w_gate, *l0.w_up, tx.data(), pq8, pq8k,
                            y_gate.data(), y_up.data(), cfg_.n_ff, cfg_.n_ff, cfg_.n_embd);
                double cpu_dual_ms = 1e30;
                for (int r = 0; r < 3; ++r) {
                    auto td0 = std::chrono::steady_clock::now();
                    matvec_dual(*pool_, *l0.w_gate, *l0.w_up, tx.data(), pq8, pq8k,
                                y_gate.data(), y_up.data(), cfg_.n_ff, cfg_.n_ff, cfg_.n_embd);
                    cpu_dual_ms = std::min(cpu_dual_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count());
                }

                bool ok_co = cl_.start_matvec_async(l0.w_up, tx.data(), cfg_.n_ff, cfg_.n_embd);
                if (ok_co) {
                    matvec(*pool_, *l0.w_gate, tx.data(), pq8, pq8k, y_gate.data(), cfg_.n_ff, cfg_.n_embd);
                    ok_co = cl_.finish_matvec_async(y_up.data(), cfg_.n_ff);
                }
                double coexec_ms = 1e30;
                for (int r = 0; r < 3 && ok_co; ++r) {
                    auto te0 = std::chrono::steady_clock::now();
                    ok_co = cl_.start_matvec_async(l0.w_up, tx.data(), cfg_.n_ff, cfg_.n_embd);
                    if (ok_co) {
                        matvec(*pool_, *l0.w_gate, tx.data(), pq8, pq8k, y_gate.data(), cfg_.n_ff, cfg_.n_embd);
                        ok_co = cl_.finish_matvec_async(y_up.data(), cfg_.n_ff);
                    }
                    if (ok_co) coexec_ms = std::min(coexec_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count());
                }

                char g_buf[32], c_buf[32], cd_buf[32], ce_buf[32];
                std::snprintf(g_buf, sizeof(g_buf), "%.2f", gpu_wq_ms);
                std::snprintf(c_buf, sizeof(c_buf), "%.2f", cpu_wq_ms);
                std::snprintf(cd_buf, sizeof(cd_buf), "%.2f", cpu_dual_ms);
                std::snprintf(ce_buf, sizeof(ce_buf), "%.2f", coexec_ms);
                std::cerr << "[atmosphere-engine] CoExec benchmark (" << cl_info << "): gpu_wq_ms=" << g_buf
                          << " cpu_wq_ms=" << c_buf << " cpu_dual_ms=" << cd_buf
                          << " coexec_ms=" << ce_buf << " gpu_err=" << std::max({q4k_gemv_err, wup_gemv_err, q4k_gemm_err}) << "\n";

                // Relative parity: outputs are dot products over 2.5k dims with
                // magnitude ~10-100, so an absolute 0.05 tolerance rejected the
                // GPU on accumulation-order noise alone (observed: coexec 0 layers
                // on a healthy Adreno). Pass at <=2% relative error.
                auto rel_err = [](float err, double ref) { return err / std::max(1.0, std::fabs(ref)); };
                const double gemv_rel = rel_err(q4k_gemv_err, ref0);
                const double wup_rel = rel_err(wup_gemv_err, ref_up0);
                const double gemm_rel = rel_err(q4k_gemm_err, ref0);
                std::cerr << "[atmosphere-engine] GPU parity rel_err: gemv=" << gemv_rel
                          << " wup=" << wup_rel << " gemm=" << gemm_rel << "\n";
                const bool parity_ok = ok_g && ok_g4 && ok_co &&
                    gemv_rel <= 0.02 && wup_rel <= 0.02 && gemm_rel <= 0.02;
                const bool speed_ok = (cpu_dual_ms > 0.0 && coexec_ms < cpu_dual_ms * 0.98);
                if (!parity_ok || !speed_ok) {
                    std::cerr << "[atmosphere-engine] Selecting zero-copy NEON CPU ("
                              << (!parity_ok ? "parity" : "coexec slower/equal") << ")\n";
                    cl_.shutdown();
                    use_opencl = false;
                }
            } else {
                std::cerr << "[atmosphere-engine] OpenCL layer-0 wq/w_up unsupported; using zero-copy NEON CPU\n";
                cl_.shutdown();
            }

            if (use_opencl) {
                const int target_layers = std::min(gpu_layers, cfg_.n_layers);
                const size_t avail_mb = avail_ram_mb();
                // Adreno shares unified RAM; budget tracks headroom above a
                // 1.2 GB floor for Android UI + KV cache + activations.
                // An explicit --gpu-budget-mb (turbo profile, computed from
                // device RAM by the harness) overrides the conservative cap.
                const size_t budget_mb = gpu_budget_mb > 0
                    ? static_cast<size_t>(gpu_budget_mb)
                    : (avail_mb > 1700 ? std::min<size_t>(900, ((avail_mb - 1200) * 60) / 100) : 0);
                const size_t budget_bytes = budget_mb * 1024ULL * 1024ULL;
                int tensors_uploaded = 2; // l0.wq + l0.w_up already uploaded

                // Interleave wq+w_up PER LAYER (was: all wq first, then all
                // w_up — budget could exhaust on wq alone leaving later
                // layers with only half the co-exec pair). Per-layer pairs
                // give every covered layer both GPU||CPU overlap points.
                for (int l = 1; l < target_layers; ++l) {
                    const TensorView* wq = layers_[l].wq;
                    if (wq && cl_.uploaded_bytes() + wq->nbytes <= budget_bytes && cl_.upload_tensor(wq)) ++tensors_uploaded;
                    const TensorView* w_up = layers_[l].w_up;
                    if (w_up && cl_.uploaded_bytes() + w_up->nbytes <= budget_bytes && cl_.upload_tensor(w_up)) ++tensors_uploaded;
                }
                // Pass B: remaining budget -> gate/down/wk/wv/wo per layer.
                // Prefill is GEMM-shaped and GPU-friendly; every uploaded tensor
                // is used by forward_batch's per-tensor GPU dispatch, and
                // complete layers also unlock full-GPU QKV/FFN decode paths.
                for (int l = 1; l < target_layers; ++l) {
                    const TensorView* rest[5] = {layers_[l].w_gate, layers_[l].w_down, layers_[l].wk, layers_[l].wv, layers_[l].wo};
                    for (const TensorView* tv : rest) {
                        if (tv && cl_.uploaded_bytes() + tv->nbytes <= budget_bytes && cl_.upload_tensor(tv)) ++tensors_uploaded;
                    }
                }
                // Offload lm_head (output_weight_) if remaining GPU budget fits it;
                // on large-vocab models (Gemma-3 256k / Qwen 152k) it is the single
                // biggest per-token matvec.
                if (output_weight_ && !cl_.has_tensor(output_weight_) &&
                    cl_.uploaded_bytes() + output_weight_->nbytes <= budget_bytes &&
                    cl_.upload_tensor(output_weight_)) {
                    ++tensors_uploaded;
                    std::cerr << "[atmosphere-engine] Offloaded lm_head ("
                              << (output_weight_->nbytes / (1024 * 1024)) << " MB) to GPU\n";
                }

                for (int l = 0; l < target_layers; ++l) {
                    if (cl_.has_tensor(layers_[l].wq) || cl_.has_tensor(layers_[l].w_up)) {
                        ++gpu_layers_loaded_;
                    }
                }
                std::cerr << "[atmosphere-engine] CoExec active (" << cl_info << "): "
                          << gpu_layers_loaded_ << "/" << cfg_.n_layers << " layers ("
                          << tensors_uploaded << " wq/w_up tensors, "
                          << (cl_.uploaded_bytes() / (1024 * 1024)) << "/" << budget_mb
                          << " MB) on GPU, paired ops on 4x NEON\n";

                if (gpu_layers_loaded_ > 0) {
                    size_t released_bytes = 0;
                    for (int l = 0; l < target_layers; ++l) {
                        const auto& lw = layers_[l];
                        const TensorView* list[] = {lw.wq, lw.wk, lw.wv, lw.wo, lw.w_gate, lw.w_up, lw.w_down};
                        for (const TensorView* tv : list) {
                            if (cl_.has_tensor(tv)) {
                                gguf_.release_pages(tv);
                                released_bytes += tv->nbytes;
                            }
                        }
                    }
                    std::cerr << "[atmosphere-engine] Released ~" << (released_bytes / (1024 * 1024))
                              << " MB of duplicate mmap page cache for GPU-resident tensors\n";
                }
            }
        } else {
            std::cerr << "[atmosphere-engine] OpenCL unavailable (" << cl_info << "); using zero-copy NEON CPU\n";
        }
    }
    const size_t init_avail = avail_ram_mb();
    {
        // Resident-vs-streaming weight access (see GgufFile::set_normal_access):
        // keep pages cached between tokens only when the file plausibly
        // fits available RAM. Threshold is 120% of MemAvailable: decode
        // re-reads every weight per token, so SEQUENTIAL drop-behind (which
        // guarantees flash re-reads) is only right when the file genuinely
        // dwarfs RAM and streaming readahead latency-hiding matters more.
        // Near the boundary NORMAL still wins: even a partial page-cache
        // hit rate beats guaranteed 0% hits, and the kernel reclaims under
        // pressure. (Observed on-device: 60% threshold left a 2.4GB model
        // on a ~3GB-avail phone in SEQUENTIAL -> ~0.6 tok/s decode.)
        const size_t weight_bytes = gguf_.file_size();
        const bool prefer_resident = init_avail == 0 ||
            weight_bytes <= (init_avail * 1024ULL * 1024ULL * 6ULL) / 5ULL;
        gguf_.set_normal_access(prefer_resident);
        std::cerr << "[atmosphere-engine] Weight access: "
                  << (prefer_resident ? "resident (MADV_NORMAL)" : "streaming (MADV_SEQUENTIAL)")
                  << " file=" << (weight_bytes >> 20) << "MB MemAvailable=" << init_avail << "MB\n";
        if (init_avail > 0) {
            std::cerr << "[atmosphere-engine] mmap active; MemAvailable=" << init_avail
                      << " MB (RAM floor=750 MB)\n";
        }
    }
    stop_warmup_.store(false, std::memory_order_release);
    if (warmup_thread_.joinable()) {
        stop_warmup_.store(true, std::memory_order_release);
        warmup_thread_.join();
        stop_warmup_.store(false, std::memory_order_release);
    }
    if (init_avail > 1400 && gguf_.file_size() > 0) {
        warmup_thread_ = std::thread([this]() {
            ::setpriority(PRIO_PROCESS, 0, 19);
            const size_t total = gguf_.file_size();
            auto run_pass = [&](size_t chunk_bytes, int pause_ms, size_t ram_floor) -> bool {
                if (gpu_layers_loaded_ > 0) {
                    auto warm_if_cpu = [&](const TensorView* tv) {
                        if (tv && !cl_.has_tensor(tv)) gguf_.warmup_tensor(tv);
                    };
                    warm_if_cpu(tok_embd_);
                    for (size_t l = 0; l < layers_.size(); ++l) {
                        if (stop_warmup_.load(std::memory_order_acquire)) return false;
                        while (in_flight_gen_.load(std::memory_order_relaxed)) {
                            if (stop_warmup_.load(std::memory_order_acquire)) return false;
                            std::this_thread::sleep_for(std::chrono::milliseconds(40));
                        }
                        const size_t cur_avail = avail_ram_mb();
                        if (cur_avail > 0 && cur_avail < ram_floor) return true;
                        const auto& lw = layers_[l];
                        warm_if_cpu(lw.wq);
                        warm_if_cpu(lw.wk);
                        warm_if_cpu(lw.wv);
                        warm_if_cpu(lw.wo);
                        warm_if_cpu(lw.w_gate);
                        warm_if_cpu(lw.w_up);
                        warm_if_cpu(lw.w_down);
                        std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
                    }
                    warm_if_cpu(output_weight_);
                    return true;
                }
                for (size_t off = 0; off < total; off += chunk_bytes) {
                    if (stop_warmup_.load(std::memory_order_acquire)) return false;
                    while (in_flight_gen_.load(std::memory_order_relaxed)) {
                        if (stop_warmup_.load(std::memory_order_acquire)) return false;
                        std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    }
                    const size_t cur_avail = avail_ram_mb();
                    if (cur_avail > 0 && cur_avail < ram_floor) return true;
                    gguf_.warmup_range(off, chunk_bytes);
                    std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
                }
                return true;
            };
            // ONE paced warmup pass only. The old code looped forever,
            // re-WILLNEED-ing the whole file every ~15s: pure SSD/CPU
            // waste competing with decode page faults for the same
            // bandwidth, for zero benefit once pages are resident.
            run_pass(16ULL * 1024ULL * 1024ULL, 10, 1150);
        });
    }
    return true;
}

void TransformerModel::linear(const TensorView& W,
                              const float* x,
                              const BlockQ8_0_F32* x_q8,
                              const BlockQ8_K* x_q8k,
                              float* y,
                              int rows,
                              int cols) {
    if (cl_.has_tensor(&W)) {
        if (cl_.matvec(&W, x, y, rows, cols)) return;
    }
    matvec(*pool_, W, x, x_q8, x_q8k, y, rows, cols);
}

void TransformerModel::gated_deltanet_step(GatedDeltaNetState& state,
                                           const float* q, const float* k, const float* v,
                                           const float* decay, const float* beta,
                                           float* out) {
    // Gated DeltaNet recurrent delta-rule update per head:
    //   S_t = decay_h * S_{t-1} + beta_h * (v_t - S_{t-1}^T k_t) k_t^T
    //   o_t = S_t^T q_t
    const int H = state.n_heads;
    const int D = state.head_dim;
    if (H <= 0 || D <= 0) return;
    for (int h = 0; h < H; ++h) {
        float* S = state.s.data() + static_cast<size_t>(h) * D * D;
        const float* qh = q + h * D;
        const float* kh = k + h * D;
        const float* vh = v + h * D;
        float* oh = out + h * D;
        const float g = decay ? decay[h] : 0.99f;
        const float b = beta ? beta[h] : 1.0f;

        // 1. Decay S and retrieve v_hat = S^T @ k
        std::vector<float> v_hat(static_cast<size_t>(D), 0.0f);
        for (int r = 0; r < D; ++r) {
            float* sr = S + r * D;
            const float kr = kh[r];
            for (int c = 0; c < D; ++c) {
                sr[c] *= g;
                v_hat[c] += sr[c] * kr;
            }
        }
        // 2. Delta update: S += b * (v - v_hat) * k^T, and readout o = S^T @ q
        std::fill(oh, oh + D, 0.0f);
        for (int r = 0; r < D; ++r) {
            float* sr = S + r * D;
            const float kr_b = kh[r] * b;
            const float qr = qh[r];
            for (int c = 0; c < D; ++c) {
                const float updated = sr[c] + kr_b * (vh[c] - v_hat[c]);
                sr[c] = updated;
                oh[c] += updated * qr;
            }
        }
    }
}

void TransformerModel::run_deltanet_layer(int layer_idx, const LayerWeights& lw, const float* x_norm, float* out) {
    const int E = cfg_.n_embd;
    std::fill(out, out + E, 0.0f);
    if (!lw.ssm_in || !lw.ssm_out || layer_idx < 0 || layer_idx >= static_cast<int>(deltanet_states_.size())) return;

    auto& state = deltanet_states_[static_cast<size_t>(layer_idx)];
    const int in_rows = static_cast<int>(lw.ssm_in->ne(1));
    const int out_cols = static_cast<int>(lw.ssm_out->ne(0));
    if (in_rows <= 0 || out_cols <= 0) return;

    quantize_row_q8_0(x_norm, q8_buf_.data(), E);
    quantize_row_q8_k(x_norm, q8k_buf_.data(), E);

    std::vector<float> proj(static_cast<size_t>(in_rows), 0.0f);
    matvec(*pool_, *lw.ssm_in, x_norm, q8_buf_.data(), q8k_buf_.data(), proj.data(), in_rows, E);

    const int qkv_dim = state.n_heads * state.head_dim;
    const float* q_ptr = proj.data();
    const float* k_ptr = (in_rows >= 2 * qkv_dim) ? (proj.data() + qkv_dim) : q_ptr;
    const float* v_ptr = (in_rows >= 3 * qkv_dim) ? (proj.data() + 2 * qkv_dim) : k_ptr;

    std::vector<float> ssm_y(static_cast<size_t>(std::max(qkv_dim, out_cols)), 0.0f);
    gated_deltanet_step(state, q_ptr, k_ptr, v_ptr, nullptr, nullptr, ssm_y.data());

    std::vector<BlockQ8_0_F32> sq8(static_cast<size_t>((out_cols + 31) / 32));
    std::vector<BlockQ8_K> sq8k(static_cast<size_t>((out_cols + 255) / 256));
    quantize_row_q8_0(ssm_y.data(), sq8.data(), out_cols);
    if ((out_cols % 256) == 0) quantize_row_q8_k(ssm_y.data(), sq8k.data(), out_cols);
    matvec(*pool_, *lw.ssm_out, ssm_y.data(), sq8.data(),
           (out_cols % 256) == 0 ? sq8k.data() : nullptr, out, E, out_cols);
}

int32_t TransformerModel::predict_mtp_token(const float* hidden_state, int32_t prev_token) {
    if (!mtp_fc_ || !mtp_lm_head_ || !tok_embd_) return -1;
    const int E = cfg_.n_embd;
    std::vector<float> emb(static_cast<size_t>(E), 0.0f);
    dequantize_row(*tok_embd_, std::max(0, std::min(prev_token, cfg_.vocab_size - 1)), emb.data(), E);
    std::vector<float> cat(static_cast<size_t>(2 * E), 0.0f);
    std::memcpy(cat.data(), hidden_state, static_cast<size_t>(E) * sizeof(float));
    std::memcpy(cat.data() + E, emb.data(), static_cast<size_t>(E) * sizeof(float));

    const int fc_cols = static_cast<int>(mtp_fc_->ne(0));
    const float* fc_in = (fc_cols == 2 * E) ? cat.data() : hidden_state;
    std::vector<BlockQ8_0_F32> cq8(static_cast<size_t>((fc_cols + 31) / 32));
    std::vector<BlockQ8_K> cq8k(static_cast<size_t>((fc_cols + 255) / 256));
    quantize_row_q8_0(fc_in, cq8.data(), fc_cols);
    if ((fc_cols % 256) == 0) quantize_row_q8_k(fc_in, cq8k.data(), fc_cols);

    std::vector<float> h(static_cast<size_t>(E), 0.0f);
    matvec(*pool_, *mtp_fc_, fc_in, cq8.data(), (fc_cols % 256) == 0 ? cq8k.data() : nullptr, h.data(), E, fc_cols);

    quantize_row_q8_0(h.data(), q8_buf_.data(), E);
    quantize_row_q8_k(h.data(), q8k_buf_.data(), E);
    std::vector<float> mtp_logits(static_cast<size_t>(cfg_.vocab_size), 0.0f);
    matvec(*pool_, *mtp_lm_head_, h.data(), q8_buf_.data(), q8k_buf_.data(), mtp_logits.data(), cfg_.vocab_size, E);

    int32_t best_id = 0;
    float best_val = mtp_logits[0];
    for (int32_t i = 1; i < cfg_.vocab_size; ++i) {
        if (mtp_logits[i] > best_val) { best_val = mtp_logits[i]; best_id = i; }
    }
    return best_id;
}

void TransformerModel::run_moe_ffn(const LayerWeights& lw, const float* x_norm, float* out) {
    const int E = cfg_.n_embd;
    const int n_exp = cfg_.n_expert;
    const int top_k = std::max(1, std::min(cfg_.n_expert_used, n_exp));
    const int n_ff_e = (cfg_.n_ff_exp > 0) ? cfg_.n_ff_exp
                     : (lw.ffn_gate_exps && lw.ffn_gate_exps->ne(1) > 0
                            ? static_cast<int>(lw.ffn_gate_exps->ne(1))
                            : cfg_.n_ff);

    std::fill(out, out + E, 0.0f);
    if (!lw.ffn_gate_inp || !lw.ffn_gate_exps || !lw.ffn_up_exps || !lw.ffn_down_exps || n_exp <= 0) return;

    // 1. Quantize x_norm once for router + all active experts
    quantize_row_q8_0(x_norm, q8_buf_.data(), E);
    quantize_row_q8_k(x_norm, q8k_buf_.data(), E);

    // 2. Router logits -> softmax -> top-K selection + renormalization
    std::vector<float> router_logits(static_cast<size_t>(n_exp), 0.0f);
    matvec(*pool_, *lw.ffn_gate_inp, x_norm, q8_buf_.data(), q8k_buf_.data(), router_logits.data(), n_exp, E);
    softmax_inplace(router_logits.data(), n_exp);

    std::vector<int> idx(static_cast<size_t>(n_exp));
    for (int i = 0; i < n_exp; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return router_logits[a] > router_logits[b]; });

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) w_sum += router_logits[idx[k]];
    const float inv_w = (w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(top_k));

    auto slice_expert = [](const TensorView* base, int e, int n_experts) -> TensorView {
        TensorView tv = *base;
        const size_t exp_bytes = base->nbytes / static_cast<size_t>(std::max(1, n_experts));
        tv.data = base->data + static_cast<size_t>(e) * exp_bytes;
        tv.offset = base->offset + static_cast<size_t>(e) * exp_bytes;
        tv.nbytes = exp_bytes;
        tv.n_dims = 2;
        tv.dims[2] = 1;
        return tv;
    };

    // Prefetch active expert slices from flash/page cache before computing
    for (int k = 0; k < top_k; ++k) {
        const int e = idx[k];
        const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
        const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
        const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
        gguf_.warmup_range(ge.offset, ge.nbytes);
        gguf_.warmup_range(ue.offset, ue.nbytes);
        gguf_.warmup_range(de.offset, de.nbytes);
    }

    std::vector<float> eg(static_cast<size_t>(n_ff_e));
    std::vector<float> eu(static_cast<size_t>(n_ff_e));
    std::vector<float> ed(static_cast<size_t>(E));
    std::vector<BlockQ8_0_F32> eq8(static_cast<size_t>((n_ff_e + 31) / 32));
    std::vector<BlockQ8_K> eq8k(static_cast<size_t>((n_ff_e + 255) / 256));

    // 3. Execute only the top-K active routed experts
    for (int k = 0; k < top_k; ++k) {
        const int e = idx[k];
        const float wt = router_logits[e] * inv_w;
        const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
        const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
        const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);

        matvec(*pool_, ge, x_norm, q8_buf_.data(), q8k_buf_.data(), eg.data(), n_ff_e, E);
        matvec(*pool_, ue, x_norm, q8_buf_.data(), q8k_buf_.data(), eu.data(), n_ff_e, E);
        if (cfg_.use_geglu) geglu_mul(eg.data(), eu.data(), n_ff_e);
        else silu_mul(eg.data(), eu.data(), n_ff_e);

        quantize_row_q8_0(eg.data(), eq8.data(), n_ff_e);
        if ((n_ff_e % 256) == 0) quantize_row_q8_k(eg.data(), eq8k.data(), n_ff_e);
        matvec(*pool_, de, eg.data(), eq8.data(), (n_ff_e % 256) == 0 ? eq8k.data() : nullptr, ed.data(), E, n_ff_e);
        for (int i = 0; i < E; ++i) out[i] += wt * ed[i];
    }

    // 4. Optional shared expert (Qwen3.6 / Qwen4 MoE)
    if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp) {
        const int n_ff_sh = (cfg_.n_ff_shexp > 0) ? cfg_.n_ff_shexp
                          : static_cast<int>(lw.ffn_gate_shexp->ne(1));
        if (n_ff_sh > 0) {
            std::vector<float> sg(static_cast<size_t>(n_ff_sh));
            std::vector<float> su(static_cast<size_t>(n_ff_sh));
            std::vector<BlockQ8_0_F32> sq8(static_cast<size_t>((n_ff_sh + 31) / 32));
            std::vector<BlockQ8_K> sq8k(static_cast<size_t>((n_ff_sh + 255) / 256));
            matvec(*pool_, *lw.ffn_gate_shexp, x_norm, q8_buf_.data(), q8k_buf_.data(), sg.data(), n_ff_sh, E);
            matvec(*pool_, *lw.ffn_up_shexp,   x_norm, q8_buf_.data(), q8k_buf_.data(), su.data(), n_ff_sh, E);
            if (cfg_.use_geglu) geglu_mul(sg.data(), su.data(), n_ff_sh);
            else silu_mul(sg.data(), su.data(), n_ff_sh);
            quantize_row_q8_0(sg.data(), sq8.data(), n_ff_sh);
            if ((n_ff_sh % 256) == 0) quantize_row_q8_k(sg.data(), sq8k.data(), n_ff_sh);
            matvec(*pool_, *lw.ffn_down_shexp, sg.data(), sq8.data(), (n_ff_sh % 256) == 0 ? sq8k.data() : nullptr, ed.data(), E, n_ff_sh);
            for (int i = 0; i < E; ++i) out[i] += ed[i];
        }
    }
}

void TransformerModel::forward_token(int32_t token_id, int pos, bool compute_logits) {
    ensure_kv_capacity(pos + 1);
    if (token_id < 0 || token_id >= cfg_.vocab_size) token_id = 0;
    dequantize_row(*tok_embd_, token_id, x_.data(), cfg_.n_embd);
    if (ngram_embd_ && ngram_embd_->ne(0) == static_cast<uint64_t>(cfg_.n_embd) &&
        static_cast<uint64_t>(token_id) < ngram_embd_->ne(1)) {
        // Qwen4 on-disk N-Gram table: zero-copy mmap single-row lookup (no full-table RAM load)
        dequantize_row(*ngram_embd_, token_id, xb_.data(), cfg_.n_embd);
        add_inplace(x_.data(), xb_.data(), cfg_.n_embd);
    }
    if (cfg_.embd_scale != 1.0f) {
        scale_inplace(x_.data(), cfg_.embd_scale, cfg_.n_embd);
    }

    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const int head_blocks = cfg_.head_dim / 32;

    static int s_tok_timings = 0;
    const bool do_time = compute_logits && (s_tok_timings < 3);
    double gpu_ms = 0.0, cpu_ms = 0.0, head_ms = 0.0;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto tl0 = do_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto& lw = layers_[l];
        const bool is_global = !cfg_.is_gemma3 || ((l + 1) % cfg_.global_layer_period == 0);
        const float* inv_freq = (cfg_.is_gemma3 && !is_global) ? rope_inv_local_.data() : rope_inv_global_.data();

        // 1. Pre-attention RMSNorm -> Gated DeltaNet (if linear-attn layer) OR standard QKV attention
        rms_norm(xb_.data(), x_.data(), lw.attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        if (lw.is_deltanet) {
            run_deltanet_layer(l, lw, xb_.data(), xb2_.data());
        } else {
        if (!cl_.matvec_qkv(lw.wq, lw.wk, lw.wv, xb_.data(),
                            q_.data(), q_dim, k_.data(), v_.data(), kv_dim_, cfg_.n_embd)) {
            const bool coexec_q = cl_.has_tensor(lw.wq) && !cl_.has_tensor(lw.wk) && !cl_.has_tensor(lw.wv)
                               && cl_.start_matvec_async(lw.wq, xb_.data(), q_dim, cfg_.n_embd);
            const bool need_k = (!coexec_q && uses_q8k(lw.wq)) || uses_q8k(lw.wk) || uses_q8k(lw.wv);
            const bool need_0 = (!coexec_q && !uses_q8k(lw.wq)) || !uses_q8k(lw.wk) || !uses_q8k(lw.wv);
            if (need_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
            if (need_0) quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
            const BlockQ8_0_F32* pq8 = need_0 ? q8_buf_.data() : nullptr;
            const BlockQ8_K* pq8k = need_k ? q8k_buf_.data() : nullptr;
            if (coexec_q) {
                matvec_dual(*pool_, *lw.wk, *lw.wv, xb_.data(), pq8, pq8k,
                            k_.data(), v_.data(), kv_dim_, kv_dim_, cfg_.n_embd);
                if (!cl_.finish_matvec_async(q_.data(), q_dim)) {
                    const bool q_k = uses_q8k(lw.wq);
                    if (q_k && !need_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
                    if (!q_k && !need_0) quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
                    matvec(*pool_, *lw.wq, xb_.data(),
                           q_k ? nullptr : q8_buf_.data(),
                           q_k ? q8k_buf_.data() : nullptr,
                           q_.data(), q_dim, cfg_.n_embd);
                }
            } else if (!cl_.has_tensor(lw.wq) && !cl_.has_tensor(lw.wk) && !cl_.has_tensor(lw.wv)) {
                matvec_qkv(*pool_, *lw.wq, *lw.wk, *lw.wv, xb_.data(), pq8, pq8k,
                           q_.data(), q_dim, k_.data(), v_.data(), kv_dim_, cfg_.n_embd);
            } else {
                linear(*lw.wq, xb_.data(), pq8, pq8k, q_.data(), q_dim, cfg_.n_embd);
                linear(*lw.wk, xb_.data(), pq8, pq8k, k_.data(), kv_dim_, cfg_.n_embd);
                linear(*lw.wv, xb_.data(), pq8, pq8k, v_.data(), kv_dim_, cfg_.n_embd);
            }
        }

        // 2. Per-head Q/K RMSNorm (Qwen3 & Gemma-3) + shared precomputed RoPE
        const float rope_pos = (cfg_.is_gemma3 && is_global && cfg_.rope_global_scale > 1.0f)
                               ? (static_cast<float>(pos) / cfg_.rope_global_scale)
                               : static_cast<float>(pos);
        compute_rope_cs(rope_cos_.data(), rope_sin_.data(), inv_freq, cfg_.head_dim / 2, rope_pos);
        for (int h = 0; h < cfg_.n_heads; ++h) {
            float* qh = q_.data() + h * cfg_.head_dim;
            if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox_cs(qh, rope_cos_.data(), rope_sin_.data(), cfg_.head_dim);
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            float* kh = k_.data() + h * cfg_.head_dim;
            if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox_cs(kh, rope_cos_.data(), rope_sin_.data(), cfg_.head_dim);
        }

        // 3. Store quantized K, V into Q8_0 KV Cache
        BlockQ8_0_F32* kc_pos = k_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_;
        BlockQ8_0_F32* vc_pos = v_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_;
        quantize_row_q8_0(k_.data(), kc_pos, kv_dim_);
        quantize_row_q8_0(v_.data(), vc_pos, kv_dim_);

        // 4. Multi-Head GQA Attention (grouped by KV head so K/V blocks stay hot across all gqa_ratio query heads!)
        const int t_start = (!is_global && cfg_.sliding_window > 0 && pos >= cfg_.sliding_window)
                            ? (pos - cfg_.sliding_window + 1) : 0;
        const int t_len = pos - t_start + 1;

        pool_->parallel_for(cfg_.n_kv_heads, [&](int kv0, int kv1) {
            for (int kvh = kv0; kvh < kv1; ++kvh) {
                const int h_base = kvh * gqa_ratio;
                for (int t = t_start; t <= pos; ++t) {
                    const BlockQ8_0_F32* kt = k_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const int h = h_base + g;
                        const float* qh = q_.data() + h * cfg_.head_dim;
                        float* att_h = att_.data() + static_cast<size_t>(h) * cfg_.max_ctx;
                        att_h[t - t_start] = dot_f32_q8_0_blocks(qh, kt, head_blocks) * attn_scale;
                    }
                }
                for (int g = 0; g < gqa_ratio; ++g) {
                    const int h = h_base + g;
                    softmax_inplace(att_.data() + static_cast<size_t>(h) * cfg_.max_ctx, t_len);
                    std::memset(xb_.data() + h * cfg_.head_dim, 0, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                }
                for (int t = t_start; t <= pos; ++t) {
                    const BlockQ8_0_F32* vt = v_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const int h = h_base + g;
                        const float a = att_[static_cast<size_t>(h) * cfg_.max_ctx + (t - t_start)];
                        mad_f32_q8_0_blocks(xb_.data() + h * cfg_.head_dim, a, vt, head_blocks);
                    }
                }
            }
        });

        // 5. Output projection + optional Gemma-3 post-attention norm + residual
        if (!cl_.has_tensor(lw.wo)) {
            if (uses_q8k(lw.wo)) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), q_dim);
            else quantize_row_q8_0(xb_.data(), q8_buf_.data(), q_dim);
        }
        linear(*lw.wo, xb_.data(), q8_buf_.data(), q8k_buf_.data(), xb2_.data(), cfg_.n_embd, q_dim);
        }
        if (!lw.post_attn_norm.empty()) {
            rms_norm(xb2_.data(), xb2_.data(), lw.post_attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        add_inplace(x_.data(), xb2_.data(), cfg_.n_embd);

        // 6. FFN: MoE routed experts (when present) OR dense SwiGLU/GeGLU
        rms_norm(xb_.data(), x_.data(), lw.ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        if (lw.ffn_gate_inp != nullptr) {
            run_moe_ffn(lw, xb_.data(), xb2_.data());
        } else {
        if (!cl_.matvec_dual(lw.w_gate, lw.w_up, xb_.data(), h1_.data(), h2_.data(), cfg_.n_ff, cfg_.n_embd)) {
            const bool coexec_up = cl_.has_tensor(lw.w_up) && !cl_.has_tensor(lw.w_gate)
                                && cl_.start_matvec_async(lw.w_up, xb_.data(), cfg_.n_ff, cfg_.n_embd);
            const bool need_k = uses_q8k(lw.w_gate) || (!coexec_up && uses_q8k(lw.w_up));
            const bool need_0 = !uses_q8k(lw.w_gate) || (!coexec_up && !uses_q8k(lw.w_up));
            if (need_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
            if (need_0) quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
            const BlockQ8_0_F32* pq8 = need_0 ? q8_buf_.data() : nullptr;
            const BlockQ8_K* pq8k = need_k ? q8k_buf_.data() : nullptr;
            if (coexec_up) {
                matvec(*pool_, *lw.w_gate, xb_.data(), pq8, pq8k, h1_.data(), cfg_.n_ff, cfg_.n_embd);
                if (!cl_.finish_matvec_async(h2_.data(), cfg_.n_ff)) {
                    const bool up_k = uses_q8k(lw.w_up);
                    if (up_k && !need_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
                    if (!up_k && !need_0) quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
                    matvec(*pool_, *lw.w_up, xb_.data(),
                           up_k ? nullptr : q8_buf_.data(),
                           up_k ? q8k_buf_.data() : nullptr,
                           h2_.data(), cfg_.n_ff, cfg_.n_embd);
                }
            } else if (!cl_.has_tensor(lw.w_gate) && !cl_.has_tensor(lw.w_up)) {
                matvec_dual(*pool_, *lw.w_gate, *lw.w_up, xb_.data(), pq8, pq8k,
                            h1_.data(), h2_.data(), cfg_.n_ff, cfg_.n_ff, cfg_.n_embd);
            } else {
                linear(*lw.w_gate, xb_.data(), pq8, pq8k, h1_.data(), cfg_.n_ff, cfg_.n_embd);
                linear(*lw.w_up,   xb_.data(), pq8, pq8k, h2_.data(), cfg_.n_ff, cfg_.n_embd);
            }
        }

        if (!cl_.has_tensor(lw.w_down) && uses_q8k(lw.w_down)) {
            ffn_act_quant_q8_k(*pool_, h1_.data(), h2_.data(), q8k_buf_.data(), cfg_.n_ff, cfg_.use_geglu);
        } else {
            if (cfg_.use_geglu) {
                geglu_mul(h1_.data(), h2_.data(), cfg_.n_ff);
            } else {
                silu_mul(h1_.data(), h2_.data(), cfg_.n_ff);
            }
            if (!cl_.has_tensor(lw.w_down)) {
                quantize_row_q8_0(h1_.data(), q8_buf_.data(), cfg_.n_ff);
            }
        }
        linear(*lw.w_down, h1_.data(), q8_buf_.data(), q8k_buf_.data(), xb2_.data(), cfg_.n_embd, cfg_.n_ff);
        }
        if (!lw.post_ffn_norm.empty()) {
            rms_norm(xb2_.data(), xb2_.data(), lw.post_ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        add_inplace(x_.data(), xb2_.data(), cfg_.n_embd);
        if (do_time) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            if (cl_.has_tensor(lw.w_up) || cl_.has_tensor(lw.wq)) gpu_ms += ms;
            else cpu_ms += ms;
        }
        if ((l & 1) == 1) maybe_trim_layer_cache(l);
    }

    if (compute_logits) {
        auto th0 = do_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        rms_norm(xb_.data(), x_.data(), output_norm_.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        if (!(cl_.has_tensor(output_weight_) && cl_.matvec(output_weight_, xb_.data(), logits_.data(), cfg_.vocab_size, cfg_.n_embd))) {
            const bool out_k = uses_q8k(output_weight_);
            if (out_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
            else quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
            matvec(*pool_, *output_weight_, xb_.data(),
                   out_k ? nullptr : q8_buf_.data(),
                   out_k ? q8k_buf_.data() : nullptr,
                   logits_.data(), cfg_.vocab_size, cfg_.n_embd);
        }
        if (do_time) {
            head_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            ++s_tok_timings;
            std::cerr << "[atmosphere-engine] Decode breakdown: coexec_layers(" << gpu_layers_loaded_ << ")="
                      << static_cast<int>(gpu_ms) << "ms cpu_layers(" << (cfg_.n_layers - gpu_layers_loaded_)
                      << ")=" << static_cast<int>(cpu_ms) << "ms lm_head=" << static_cast<int>(head_ms) << "ms\n";
        }
    }
}

void TransformerModel::forward_batch(const int32_t* token_ids,
                                     int start_pos,
                                     int B,
                                     bool compute_last_logits,
                                     const std::function<void(int done_layers, int total_layers)>& on_layer) {
    if (B <= 1) {
        if (B == 1) forward_token(token_ids[0], start_pos, compute_last_logits);
        return;
    }
    ensure_kv_capacity(start_pos + B);
    const int E = cfg_.n_embd;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const int head_blocks = cfg_.head_dim / 32;

    const int max_q8_stride  = std::max({E, q_dim, cfg_.n_ff}) / 32;
    const int max_q8k_stride = (std::max({E, q_dim, cfg_.n_ff}) + 255) / 256;
    const size_t need_x    = static_cast<size_t>(B) * E;
    const size_t need_xb   = static_cast<size_t>(B) * std::max(E, q_dim);
    const size_t need_q    = static_cast<size_t>(B) * q_dim;
    const size_t need_kv   = static_cast<size_t>(B) * kv_dim_;
    const size_t need_ff   = static_cast<size_t>(B) * cfg_.n_ff;
    const size_t need_xq8  = static_cast<size_t>(B) * max_q8_stride;
    const size_t need_xq8k = static_cast<size_t>(B) * max_q8k_stride;
    if (b_x_.size()    < need_x)    b_x_.resize(need_x);
    if (b_xb_.size()   < need_xb)   b_xb_.resize(need_xb);
    if (b_xb2_.size()  < need_x)    b_xb2_.resize(need_x);
    if (b_q_.size()    < need_q)    b_q_.resize(need_q);
    if (b_k_.size()    < need_kv)   b_k_.resize(need_kv);
    if (b_v_.size()    < need_kv)   b_v_.resize(need_kv);
    if (b_h1_.size()   < need_ff)   b_h1_.resize(need_ff);
    if (b_h2_.size()   < need_ff)   b_h2_.resize(need_ff);
    if (b_xq8_.size()  < need_xq8)  b_xq8_.resize(need_xq8);
    if (b_xq8k_.size() < need_xq8k) b_xq8k_.resize(need_xq8k);

    auto& X    = b_x_;
    auto& Xb   = b_xb_;
    auto& Xb2  = b_xb2_;
    auto& Q    = b_q_;
    auto& K    = b_k_;
    auto& V    = b_v_;
    auto& H1   = b_h1_;
    auto& H2   = b_h2_;
    auto& Xq8  = b_xq8_;
    auto& Xq8k = b_xq8k_;

    for (int b = 0; b < B; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
        float* row = X.data() + static_cast<size_t>(b) * E;
        dequantize_row(*tok_embd_, tid, row, E);
        if (ngram_embd_ && ngram_embd_->ne(0) == static_cast<uint64_t>(E) &&
            static_cast<uint64_t>(tid) < ngram_embd_->ne(1)) {
            dequantize_row(*ngram_embd_, tid, xb_.data(), E);
            add_inplace(row, xb_.data(), E);
        }
        if (cfg_.embd_scale != 1.0f) {
            scale_inplace(row, cfg_.embd_scale, E);
        }
    }

    const int e_q8_stride  = E / 32;
    const int e_q8k_stride = E / 256;
    const int q_q8_stride  = q_dim / 32;
    const int q_q8k_stride = q_dim / 256;
    const int f_q8_stride  = cfg_.n_ff / 32;
    const int f_q8k_stride = cfg_.n_ff / 256;
    const int half_head    = cfg_.head_dim / 2;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        const bool is_global = !cfg_.is_gemma3 || ((l + 1) % cfg_.global_layer_period == 0);
        const float* inv_freq = (cfg_.is_gemma3 && !is_global) ? rope_inv_local_.data() : rope_inv_global_.data();

        auto batch_lin = [&](const TensorView& W, const float* Xin, const BlockQ8_0_F32* Xq0, const BlockQ8_K* Xqk, float* Yout, int rows, int cols) {
            if (cl_.has_tensor(&W) && cl_.matmul_batch(&W, Xin, Yout, B, rows, cols)) return;
            matmul_batch(*pool_, W, Xin, Xq0, Xqk, Yout, B, rows, cols);
        };

        const bool qkv_gpu = !lw.is_deltanet && cl_.has_tensor(lw.wq) && cl_.has_tensor(lw.wk) && cl_.has_tensor(lw.wv);
        const bool qkv_need_k = !lw.is_deltanet && !qkv_gpu && (uses_q8k(lw.wq) || uses_q8k(lw.wk) || uses_q8k(lw.wv));
        const bool qkv_need_0 = !lw.is_deltanet && !qkv_gpu && (!uses_q8k(lw.wq) || !uses_q8k(lw.wk) || !uses_q8k(lw.wv));
        pool_->parallel_for(B, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                float* xb_b = Xb.data() + static_cast<size_t>(b) * E;
                rms_norm(xb_b, X.data() + static_cast<size_t>(b) * E,
                         lw.attn_norm.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
                if (qkv_need_k) quantize_row_q8_k(xb_b, Xq8k.data() + static_cast<size_t>(b) * e_q8k_stride, E);
                if (qkv_need_0) quantize_row_q8_0(xb_b, Xq8.data()  + static_cast<size_t>(b) * e_q8_stride, E);
            }
        });
        if (lw.is_deltanet) {
            for (int b = 0; b < B; ++b) {
                run_deltanet_layer(l, lw, Xb.data() + static_cast<size_t>(b) * E, Xb2.data() + static_cast<size_t>(b) * E);
            }
        } else {
        const BlockQ8_0_F32* pq8_attn  = qkv_need_0 ? Xq8.data()  : nullptr;
        const BlockQ8_K*     pq8k_attn = qkv_need_k ? Xq8k.data() : nullptr;
        batch_lin(*lw.wq, Xb.data(), pq8_attn, pq8k_attn, Q.data(), q_dim, E);
        batch_lin(*lw.wk, Xb.data(), pq8_attn, pq8k_attn, K.data(), kv_dim_, E);
        batch_lin(*lw.wv, Xb.data(), pq8_attn, pq8k_attn, V.data(), kv_dim_, E);

        pool_->parallel_for(B, [&](int b0, int b1) {
            std::vector<float> cos_dyn, sin_dyn;
            float cos_stk[256], sin_stk[256];
            float* cptr = cos_stk;
            float* sptr = sin_stk;
            if (half_head > 256) {
                cos_dyn.resize(static_cast<size_t>(half_head));
                sin_dyn.resize(static_cast<size_t>(half_head));
                cptr = cos_dyn.data();
                sptr = sin_dyn.data();
            }
            for (int b = b0; b < b1; ++b) {
                const int pos = start_pos + b;
                const float rope_pos = (cfg_.is_gemma3 && is_global && cfg_.rope_global_scale > 1.0f)
                                       ? (static_cast<float>(pos) / cfg_.rope_global_scale)
                                       : static_cast<float>(pos);
                compute_rope_cs(cptr, sptr, inv_freq, half_head, rope_pos);
                float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                float* kb = K.data() + static_cast<size_t>(b) * kv_dim_;
                float* vb = V.data() + static_cast<size_t>(b) * kv_dim_;
                for (int h = 0; h < cfg_.n_heads; ++h) {
                    float* qh = qb + h * cfg_.head_dim;
                    if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
                    apply_rope_neox_cs(qh, cptr, sptr, cfg_.head_dim);
                }
                for (int h = 0; h < cfg_.n_kv_heads; ++h) {
                    float* kh = kb + h * cfg_.head_dim;
                    if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
                    apply_rope_neox_cs(kh, cptr, sptr, cfg_.head_dim);
                }
                quantize_row_q8_0(kb, k_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);
                quantize_row_q8_0(vb, v_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);
            }
        });

        // Causal attention grouped by KV head for every token in the batch
        const bool wo_gpu = cl_.has_tensor(lw.wo);
        const bool wo_k = uses_q8k(lw.wo);
        // Causal attention grouped by KV head for every token in the batch.
        // Parallelized as ONE flattened (token x kv-head) dispatch per layer:
        // the old shape launched a pool barrier per token per layer
        // (256 tokens x 36 layers = 9216 barriers per prefill chunk), each
        // with spin/parking overhead on every worker. Items are independent
        // (disjoint output head slices) and use a per-thread score scratch
        // instead of the shared att_ buffer, so results are identical.
        {
            const int n_attn_items = B * cfg_.n_kv_heads;
            pool_->parallel_for(n_attn_items, [&](int i0, int i1) {
                thread_local std::vector<float> att_scratch;
                for (int item = i0; item < i1; ++item) {
                    const int b = item / cfg_.n_kv_heads;
                    const int kvh = item % cfg_.n_kv_heads;
                    const int pos = start_pos + b;
                    const int t_start = (!is_global && cfg_.sliding_window > 0 && pos >= cfg_.sliding_window)
                                        ? (pos - cfg_.sliding_window + 1) : 0;
                    const int t_len = pos - t_start + 1;
                    const float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                    float* out_b = Xb.data() + static_cast<size_t>(b) * q_dim;
                    const int h_base = kvh * gqa_ratio;
                    if (static_cast<int>(att_scratch.size()) < t_len) att_scratch.resize(static_cast<size_t>(t_len));
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const int h = h_base + g;
                        const float* qh = qb + h * cfg_.head_dim;
                        for (int t = t_start; t <= pos; ++t) {
                            const BlockQ8_0_F32* kt = k_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                            att_scratch[static_cast<size_t>(t - t_start)] = dot_f32_q8_0_blocks(qh, kt, head_blocks) * attn_scale;
                        }
                        softmax_inplace(att_scratch.data(), t_len);
                        float* out_h = out_b + h * cfg_.head_dim;
                        std::memset(out_h, 0, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                        for (int t = t_start; t <= pos; ++t) {
                            const BlockQ8_0_F32* vt = v_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                            mad_f32_q8_0_blocks(out_h, att_scratch[static_cast<size_t>(t - t_start)], vt, head_blocks);
                        }
                    }
                }
            });
            if (!wo_gpu) {
                pool_->parallel_for(B, [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        float* out_b = Xb.data() + static_cast<size_t>(b) * q_dim;
                        if (wo_k) quantize_row_q8_k(out_b, Xq8k.data() + static_cast<size_t>(b) * q_q8k_stride, q_dim);
                        else      quantize_row_q8_0(out_b, Xq8.data()  + static_cast<size_t>(b) * q_q8_stride, q_dim);
                    }
                });
            }
        }

        batch_lin(*lw.wo, Xb.data(), wo_k ? nullptr : Xq8.data(), wo_k ? Xq8k.data() : nullptr, Xb2.data(), E, q_dim);
        }

        const bool is_moe_layer = (lw.ffn_gate_inp != nullptr);
        const bool ffn_gpu = !is_moe_layer && cl_.has_tensor(lw.w_gate) && cl_.has_tensor(lw.w_up);
        const bool ffn_need_k = !is_moe_layer && !ffn_gpu && (uses_q8k(lw.w_gate) || uses_q8k(lw.w_up));
        const bool ffn_need_0 = !is_moe_layer && !ffn_gpu && (!uses_q8k(lw.w_gate) || !uses_q8k(lw.w_up));
        pool_->parallel_for(B, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                float* xb2_b = Xb2.data() + static_cast<size_t>(b) * E;
                float* x_b   = X.data()   + static_cast<size_t>(b) * E;
                if (!lw.post_attn_norm.empty()) {
                    rms_norm(xb2_b, xb2_b, lw.post_attn_norm.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
                }
                add_inplace(x_b, xb2_b, E);
                float* xb_b = Xb.data() + static_cast<size_t>(b) * E;
                rms_norm(xb_b, x_b, lw.ffn_norm.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
                if (ffn_need_k) quantize_row_q8_k(xb_b, Xq8k.data() + static_cast<size_t>(b) * e_q8k_stride, E);
                if (ffn_need_0) quantize_row_q8_0(xb_b, Xq8.data()  + static_cast<size_t>(b) * e_q8_stride, E);
            }
        });

        if (is_moe_layer) {
            for (int b = 0; b < B; ++b) {
                run_moe_ffn(lw, Xb.data() + static_cast<size_t>(b) * E, Xb2.data() + static_cast<size_t>(b) * E);
            }
        } else {
            const BlockQ8_0_F32* pq8_ffn  = ffn_need_0 ? Xq8.data()  : nullptr;
            const BlockQ8_K*     pq8k_ffn = ffn_need_k ? Xq8k.data() : nullptr;
            batch_lin(*lw.w_gate, Xb.data(), pq8_ffn, pq8k_ffn, H1.data(), cfg_.n_ff, E);
            batch_lin(*lw.w_up,   Xb.data(), pq8_ffn, pq8k_ffn, H2.data(), cfg_.n_ff, E);

            const bool down_gpu = cl_.has_tensor(lw.w_down);
            const bool down_k = uses_q8k(lw.w_down);
            pool_->parallel_for(B, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    float* g_b = H1.data() + static_cast<size_t>(b) * cfg_.n_ff;
                    const float* u_b = H2.data() + static_cast<size_t>(b) * cfg_.n_ff;
                    if (cfg_.use_geglu) geglu_mul(g_b, u_b, cfg_.n_ff);
                    else silu_mul(g_b, u_b, cfg_.n_ff);
                    if (!down_gpu) {
                        if (down_k) quantize_row_q8_k(g_b, Xq8k.data() + static_cast<size_t>(b) * f_q8k_stride, cfg_.n_ff);
                        else        quantize_row_q8_0(g_b, Xq8.data()  + static_cast<size_t>(b) * f_q8_stride, cfg_.n_ff);
                    }
                }
            });
            batch_lin(*lw.w_down, H1.data(), down_k ? nullptr : Xq8.data(), down_k ? Xq8k.data() : nullptr, Xb2.data(), E, cfg_.n_ff);
        }
        pool_->parallel_for(B, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                float* xb2_b = Xb2.data() + static_cast<size_t>(b) * E;
                float* x_b   = X.data()   + static_cast<size_t>(b) * E;
                if (!lw.post_ffn_norm.empty()) {
                    rms_norm(xb2_b, xb2_b, lw.post_ffn_norm.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
                }
                add_inplace(x_b, xb2_b, E);
            }
        });
        maybe_trim_layer_cache(l);
        if (on_layer) on_layer(l + 1, cfg_.n_layers);
    }

    if (compute_last_logits) {
        const float* last_x = X.data() + static_cast<size_t>(B - 1) * E;
        rms_norm(xb_.data(), last_x, output_norm_.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
        if (!(cl_.has_tensor(output_weight_) && cl_.matvec(output_weight_, xb_.data(), logits_.data(), cfg_.vocab_size, E))) {
            const bool out_k = uses_q8k(output_weight_);
            if (out_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), E);
            else       quantize_row_q8_0(xb_.data(), q8_buf_.data(), E);
            matvec(*pool_, *output_weight_, xb_.data(),
                   out_k ? nullptr : q8_buf_.data(),
                   out_k ? q8k_buf_.data() : nullptr,
                   logits_.data(), cfg_.vocab_size, E);
        }
    }
}

void TransformerModel::forward_batch_logits(const int32_t* token_ids, int start_pos, int B, float* out_logits) {
    if (B <= 0) return;
    if (B == 1) {
        forward_token(token_ids[0], start_pos, true);
        std::memcpy(out_logits, logits_.data(), static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        return;
    }
    forward_batch(token_ids, start_pos, B, false);
    const int E = cfg_.n_embd;
    const bool out_gpu = cl_.has_tensor(output_weight_);
    const bool out_k = !out_gpu && uses_q8k(output_weight_);
    const int e_q8_stride  = E / 32;
    const int e_q8k_stride = E / 256;
    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            float* xb_b = b_xb_.data() + static_cast<size_t>(b) * E;
            rms_norm(xb_b, b_x_.data() + static_cast<size_t>(b) * E,
                     output_norm_.data(), E, cfg_.rms_eps, cfg_.rms_add_one);
            if (!out_gpu) {
                if (out_k) quantize_row_q8_k(xb_b, b_xq8k_.data() + static_cast<size_t>(b) * e_q8k_stride, E);
                else       quantize_row_q8_0(xb_b, b_xq8_.data()  + static_cast<size_t>(b) * e_q8_stride, E);
            }
        }
    });
    if (out_gpu && cl_.matmul_batch(output_weight_, b_xb_.data(), out_logits, B, cfg_.vocab_size, E)) {
        return;
    }
    if (out_gpu) {
        const bool fallback_k = uses_q8k(output_weight_);
        pool_->parallel_for(B, [&](int b0, int b1) {
            for (int b = b0; b < b1; ++b) {
                float* xb_b = b_xb_.data() + static_cast<size_t>(b) * E;
                if (fallback_k) quantize_row_q8_k(xb_b, b_xq8k_.data() + static_cast<size_t>(b) * e_q8k_stride, E);
                else            quantize_row_q8_0(xb_b, b_xq8_.data()  + static_cast<size_t>(b) * e_q8_stride, E);
            }
        });
        matmul_batch(*pool_, *output_weight_, b_xb_.data(),
                     fallback_k ? nullptr : b_xq8_.data(),
                     fallback_k ? b_xq8k_.data() : nullptr,
                     out_logits, B, cfg_.vocab_size, E);
        return;
    }
    matmul_batch(*pool_, *output_weight_, b_xb_.data(),
                 out_k ? nullptr : b_xq8_.data(),
                 out_k ? b_xq8k_.data() : nullptr,
                 out_logits, B, cfg_.vocab_size, E);
}

int32_t TransformerModel::sample_logits(const SamplerConfig& sc, size_t gen_start_pos) {
    const int V = cfg_.vocab_size;

    // Penalties over ONLY tokens generated in this turn (never prompt or
    // [Tool result] tokens, so the model can accurately quote filenames,
    // commands, and errors):
    //  - repeat_penalty: multiplicative, trailing 64-token window (as before)
    //  - frequency_penalty: subtract alpha * full-turn occurrence count
    //  - presence_penalty: subtract beta once per generated token type
    static thread_local std::vector<GeneratedTokenCount> gen_counts;
    static thread_local std::vector<std::pair<int32_t, float>> saved_pen;
    gen_counts.clear();
    saved_pen.clear();
    const bool any_penalty = sc.repeat_penalty > 1.001f ||
                             sc.frequency_penalty != 0.0f || sc.presence_penalty != 0.0f;
    if (any_penalty && cached_tokens_.size() > gen_start_pos) {
        const size_t total = cached_tokens_.size();
        const size_t gen_n = total - gen_start_pos;
        if (gen_counts.capacity() < gen_n) gen_counts.reserve(gen_n);
        const size_t uniq = count_generated_tokens(
            cached_tokens_.data() + gen_start_pos, gen_n, 64,
            gen_counts.data(), gen_counts.capacity());
        for (size_t k = 0; k < uniq; ++k) {
            const int32_t tid = gen_counts[k].id;
            if (tid < 4 || tid >= V || tokenizer_.is_eos(tid)) continue;
            const float orig = logits_[tid];
            const float adj = penalize_logit(orig, gen_counts[k],
                                             sc.frequency_penalty, sc.presence_penalty,
                                             sc.repeat_penalty);
            if (adj != orig) {
                saved_pen.emplace_back(tid, orig);
                logits_[tid] = adj;
            }
        }
    }
    auto restore_logits = [&]() {
        for (const auto& sp : saved_pen) logits_[sp.first] = sp.second;
    };

    if (sc.temperature <= 1e-4f) {
        const int32_t best = static_cast<int32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        restore_logits();
        return best;
    }

    // Bounded min-heap Top-K selection accelerated with 16-wide NEON threshold filtering
    const int k = std::clamp(sc.top_k, 1, std::min(V, 256));
    // Reuse the candidate buffer across tokens (was a fresh heap alloc per token)
    static thread_local std::vector<std::pair<float, int32_t>> cand_tls;
    cand_tls.clear();
    std::vector<std::pair<float, int32_t>>& cand = cand_tls;
    auto min_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first;
    };
    const float inv_t = 1.0f / sc.temperature;
#ifdef AGY_USE_NEON
    int i = 0;
    for (; i < V && static_cast<int>(cand.size()) < k; ++i) {
        const float v = logits_[i];
        if (!std::isfinite(v)) continue;
        cand.emplace_back(v * inv_t, i);
        if (static_cast<int>(cand.size()) == k) {
            std::make_heap(cand.begin(), cand.end(), min_cmp);
        }
    }
    if (static_cast<int>(cand.size()) == k) {
        float raw_thresh = cand.front().first * sc.temperature;
        float32x4_t vthresh = vdupq_n_f32(raw_thresh);
        const float* lp = logits_.data();
        for (; i + 16 <= V; i += 16) {
            uint32x4_t m0 = vcgtq_f32(vld1q_f32(lp + i),      vthresh);
            uint32x4_t m1 = vcgtq_f32(vld1q_f32(lp + i + 4),  vthresh);
            uint32x4_t m2 = vcgtq_f32(vld1q_f32(lp + i + 8),  vthresh);
            uint32x4_t m3 = vcgtq_f32(vld1q_f32(lp + i + 12), vthresh);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any) != 0) {
                for (int j = 0; j < 16; ++j) {
                    const float v = lp[i + j];
                    if (v > raw_thresh && std::isfinite(v)) {
                        std::pop_heap(cand.begin(), cand.end(), min_cmp);
                        cand.back() = {v * inv_t, i + j};
                        std::push_heap(cand.begin(), cand.end(), min_cmp);
                        raw_thresh = cand.front().first * sc.temperature;
                        vthresh = vdupq_n_f32(raw_thresh);
                    }
                }
            }
        }
        for (; i < V; ++i) {
            const float v = lp[i];
            if (v > raw_thresh && std::isfinite(v)) {
                std::pop_heap(cand.begin(), cand.end(), min_cmp);
                cand.back() = {v * inv_t, i};
                std::push_heap(cand.begin(), cand.end(), min_cmp);
                raw_thresh = cand.front().first * sc.temperature;
            }
        }
    }
#else
    for (int i = 0; i < V; ++i) {
        const float v = logits_[i];
        if (!std::isfinite(v)) continue;
        const float scaled = v * inv_t;
        if (static_cast<int>(cand.size()) < k) {
            cand.emplace_back(scaled, i);
            if (static_cast<int>(cand.size()) == k) {
                std::make_heap(cand.begin(), cand.end(), min_cmp);
            }
        } else if (scaled > cand.front().first) {
            std::pop_heap(cand.begin(), cand.end(), min_cmp);
            cand.back() = {scaled, i};
            std::push_heap(cand.begin(), cand.end(), min_cmp);
        }
    }
#endif
    if (cand.empty()) {
        restore_logits();
        return 0;
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = cand[0].first;
    double sum = 0.0;
    float probs[256];
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(cand[i].first - max_l);
        sum += probs[i];
    }
    for (size_t i = 0; i < cand.size(); ++i) probs[i] /= static_cast<float>(sum);
    double cum = 0.0;
    const float min_p = (sc.min_p < 0.0f) ? 0.0f : (sc.min_p > 1.0f ? 1.0f : sc.min_p);
    const size_t cutoff = sampler_cutoff(probs, cand.size(), sc.top_p, min_p, cum);

    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, static_cast<float>(cum));
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) {
            const int32_t picked = cand[i].second;
            restore_logits();
            return picked;
        }
    }
    const int32_t fallback = cand[0].second;
    restore_logits();
    return fallback;
}

int TransformerModel::generate(const std::vector<ChatMessage>& messages,
                               const SamplerConfig& sampler,
                               const std::function<bool(const std::string& piece)>& on_token,
                               const std::function<bool()>& should_abort,
                               const std::function<void(const std::string& status, const std::string& phase_json)>& on_progress,
                               const std::function<bool(const ToolCallEvent& ev)>& on_tool_call) {
    if (on_progress) on_progress("Tokenizing prompt…", "");
    // Message-level compaction FIRST: drop oldest non-system turns until the
    // prompt fits. The old token-level head/tail splice cut straight through
    // the system prompt (head kept only ~512 tokens, i.e. a fraction of the
    // harness's ~2k-token agentic system prompt) and produced turn-structure-
    // breaking hybrids — models quite literally could not see most of the
    // system prompt. System messages are pinned; token splice remains only
    // as a last resort for a single turn that overflows by itself.
    std::vector<ChatMessage> work_msgs = messages;
    std::vector<int32_t> prompt = tokenizer_.format_chat(work_msgs, cfg_.arch, sampler.assistant_prefill);
    if (prompt.empty()) return 0;
    {
        const int max_prompt_pre = std::max(1, cfg_.max_ctx - 64);
        size_t pinned = 0;
        while (pinned < work_msgs.size() && work_msgs[pinned].role == "system") ++pinned;
        const size_t droppable = (work_msgs.size() > pinned + 1) ? (work_msgs.size() - pinned - 1) : 0;
        if (static_cast<int>(prompt.size()) > max_prompt_pre && droppable > 0) {
            // Binary-search the smallest drop count whose formatted prompt
            // fits, instead of the old one-turn-at-a-time loop that
            // re-tokenized the entire prompt once per dropped turn
            // (O(dropped x prompt) formats on exactly the long agentic
            // histories that overflow). Prompt length is non-increasing in
            // the drop count for every template in format_chat: dropping a
            // turn removes its header/content, and Gemma/Mistral system
            // text merely relocates to the next turn. The sequential
            // fallback after the search guarantees termination at a fitting
            // prompt even if a future template breaks monotonicity.
            auto format_dropping = [&](size_t k) {
                std::vector<ChatMessage> sub;
                sub.reserve(work_msgs.size() - k);
                for (size_t i = 0; i < pinned; ++i) sub.push_back(work_msgs[i]);
                for (size_t i = pinned + k; i < work_msgs.size(); ++i) sub.push_back(work_msgs[i]);
                return tokenizer_.format_chat(sub, cfg_.arch, sampler.assistant_prefill);
            };
            size_t lo = 1, hi = droppable;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (static_cast<int>(format_dropping(mid).size()) <= max_prompt_pre) hi = mid;
                else lo = mid + 1;
            }
            work_msgs.erase(work_msgs.begin() + static_cast<long>(pinned),
                            work_msgs.begin() + static_cast<long>(pinned + lo));
            prompt = tokenizer_.format_chat(work_msgs, cfg_.arch, sampler.assistant_prefill);
            while (static_cast<int>(prompt.size()) > max_prompt_pre && work_msgs.size() > pinned + 1) {
                work_msgs.erase(work_msgs.begin() + static_cast<long>(pinned));
                prompt = tokenizer_.format_chat(work_msgs, cfg_.arch, sampler.assistant_prefill);
            }
        }
        if (static_cast<int>(prompt.size()) > max_prompt_pre && on_progress) {
            on_progress("Prompt too large: dropped " + std::to_string(messages.size() - work_msgs.size()) +
                        " oldest turn(s) to fit ctx (system prompt preserved)", "");
        }
    }

    struct GenBusyGuard {
        std::atomic<bool>& flag;
        explicit GenBusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~GenBusyGuard() { flag.store(false, std::memory_order_relaxed); }
    } busy_guard(in_flight_gen_);
    const int max_prompt = std::max(1, cfg_.max_ctx - 64);
    // Last-resort token splice (single-turn overflow only; normal multi-turn
    // overflow is handled by message dropping above). Keep a large head so
    // system/persona text survives even here.
    compact_prompt_preserving_head(prompt, max_prompt, std::max(sampler.pinned_head_tokens, max_prompt * 2 / 3));

    // Prefix KV-cache reuse: find longest matching prefix with cached_tokens_
    size_t common = 0;
    while (common < prompt.size() && common < cached_tokens_.size() &&
           prompt[common] == cached_tokens_[common]) {
        ++common;
    }
    // Always re-evaluate at least the last prompt token so logits_ are populated
    if (common == prompt.size() && common > 0) --common;

    cached_tokens_.resize(common);
    if (common == 0) {
        for (auto& st : deltanet_states_) st.reset();
    }
    const size_t n_prefill = prompt.size() - common;
    std::cerr << "[atmosphere-engine] Generate: msgs=" << messages.size()
              << " prompt_tok=" << prompt.size() << " cached=" << common
              << " to_prefill=" << n_prefill << "\n";

    auto fmt_tps = [](double tps) -> std::string {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", tps);
        return std::string(buf);
    };

    if (on_progress) {
        std::string st = (common == 0)
            ? ("First-turn prefill: 0 / " + std::to_string(n_prefill) + " tokens (0% · warming weights)…")
            : ("KV cache hit (" + std::to_string(common) + " cached) · prefilling 0 / " + std::to_string(n_prefill) + " new tokens…");
        on_progress(st, make_phase_json("prefill", "running", st));
    }

    auto tp0 = std::chrono::steady_clock::now();
    // Single-pass prefill up to kBatchChunk=128 tokens with per-6-layer progress updates (avoids redundant weight reads)
    constexpr size_t kChunk = static_cast<size_t>(kBatchChunk);
    size_t idx = common;
    while (idx < prompt.size()) {
        if (should_abort && should_abort()) return 0;
        const size_t rem = prompt.size() - idx;
        const size_t chunk = std::min(kChunk, rem);
        const bool is_last = (idx + chunk == prompt.size());
        auto on_layer_cb = [&](int done_l, int tot_l) {
            if (!on_progress || n_prefill == 0) return;
            if ((done_l % 6) != 0 && done_l < tot_l) return;
            const double done_eff = static_cast<double>(idx - common) +
                                    static_cast<double>(chunk) * (static_cast<double>(done_l) / std::max(1, tot_l));
            const int pct = std::min(99, static_cast<int>((done_eff * 100.0) / static_cast<double>(n_prefill)));
            std::string st = (common == 0)
                ? ("Prefilling prompt: layer " + std::to_string(done_l) + "/" + std::to_string(tot_l) +
                   " (" + std::to_string(pct) + "% · " + std::to_string(chunk) + "/" + std::to_string(n_prefill) + " tok)…")
                : ("KV cache hit (" + std::to_string(common) + " cached) · layer " + std::to_string(done_l) +
                   "/" + std::to_string(tot_l) + " (" + std::to_string(pct) + "%)…");
            on_progress(st, make_phase_json("prefill", "running", st));
        };
        forward_batch(prompt.data() + idx, static_cast<int>(idx), static_cast<int>(chunk), is_last, on_layer_cb);
        for (size_t k = 0; k < chunk; ++k) cached_tokens_.push_back(prompt[idx + k]);
        idx += chunk;
        if (on_progress && !is_last && n_prefill > 0) {
            const size_t done_prefill = idx - common;
            const int pct = static_cast<int>((done_prefill * 100ULL) / n_prefill);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            const double cur_tps = elapsed_ms > 1.0 ? (done_prefill * 1000.0 / elapsed_ms) : 0.0;
            std::string st = "Prefilling prompt: " + std::to_string(done_prefill) + " / " +
                             std::to_string(n_prefill) + " tokens (" + std::to_string(pct) + "% · " +
                             fmt_tps(cur_tps) + " tok/s)…";
            on_progress(st, make_phase_json("prefill", "running", st));
        }
    }
    auto tp1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    double prefill_tps = prefill_ms > 0.1 ? (n_prefill * 1000.0 / prefill_ms) : 0.0;
    std::cerr << "[atmosphere-engine] Prefill " << n_prefill << " tok in "
              << static_cast<int>(prefill_ms) << " ms (" << prefill_tps << " tok/s)\n";

    if (on_progress) {
        std::string plabel = (common > 0)
            ? ("Prefilled " + std::to_string(n_prefill) + " tokens (" + std::to_string(common) + " cached · " + fmt_tps(prefill_tps) + " tok/s)")
            : ("Prefilled " + std::to_string(n_prefill) + " prompt tokens (" + fmt_tps(prefill_tps) + " tok/s)");
        on_progress("Sampling first token…", make_phase_json("prefill", "done", plabel, static_cast<int64_t>(prefill_ms)));
        on_progress("Sampling first token…", make_phase_json("decode", "running", "Sampling first token…"));
    }

    const size_t prompt_len = prompt.size();
    int pos = static_cast<int>(prompt_len);
    int generated = 0;
    std::string gen_tail;
    gen_tail.reserve(256);
    if (!sampler.assistant_prefill.empty()) {
        if (!on_token(sampler.assistant_prefill)) return 0;
        gen_tail = sampler.assistant_prefill;
        if (gen_tail.size() > 256) {
            gen_tail.erase(0, gen_tail.size() - 256);
        }
    }
    auto t0 = std::chrono::steady_clock::now();

    ToolJsonFsm json_fsm;
    CodeTagGuard code_guard;
    // Native tool protocol: divert trained tool-call markup out of the content
    // stream into structured events (see ToolCallInterceptor in agentic_fsm.hpp).
    ToolCallInterceptor tool_ic(sampler.tool_names);
    if (sampler.grammar_mode == AgyGrammarMode::TOOL_JSON) {
        json_fsm.seed(sampler.assistant_prefill);
    } else if (sampler.grammar_mode == AgyGrammarMode::CODE_TAG) {
        code_guard.seed(sampler.assistant_prefill);
    }

    const size_t V = static_cast<size_t>(cfg_.vocab_size);
    auto emit_token = [&](int32_t tid) -> bool {
        std::string piece = tokenizer_.decode_token(tid);
        if (generated < 3) {
            std::cerr << "[atmosphere-engine] tok[" << generated << "] id=" << tid
                      << " eos=" << (tokenizer_.is_eos(tid) ? 1 : 0)
                      << " text=\"" << piece << "\"\n";
        }
        if (tokenizer_.is_eos(tid) ||
            piece == "<end_of_turn>" || piece == "<|im_end|>" || piece == "<|eot_id|>") {
            return false;
        }
        ++generated;
        if (on_progress) {
            if (generated == 1) {
                on_progress("Generating response · 1st token ready…",
                            make_phase_json("decode", "running", "Generating response · 1st token ready…"));
            } else if ((generated % 4) == 0) {
                const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const double gen_tps = gen_s > 0.01 ? (static_cast<double>(generated) / gen_s) : 0.0;
                std::string dl = "Generating response · " + std::to_string(generated) +
                                 " tokens (" + fmt_tps(gen_tps) + " tok/s)…";
                on_progress(dl, make_phase_json("decode", "running", dl));
            }
        }
        // Native tool protocol intercept (takes precedence over text grammars;
        // grammar modes are only used by the legacy compat prefill path).
        if (sampler.native_tools) {
            std::vector<ToolCallEvent> completed;
            std::string safe = tool_ic.feed(piece, completed);
            if (!safe.empty()) {
                if (!on_token(safe)) return false;
                gen_tail += safe;
                if (gen_tail.size() > 256) gen_tail.erase(0, gen_tail.size() - 256);
            }
            for (const auto& ev : completed) {
                if (on_tool_call && !on_tool_call(ev)) return false;
            }
            if (!completed.empty()) return false; // stop after tool call(s), like finish_reason=tool_calls
            return true;
        }
        bool fsm_stop = false;
        if (!piece.empty()) {
            if (sampler.grammar_mode == AgyGrammarMode::TOOL_JSON) {
                piece = json_fsm.feed(piece, fsm_stop);
            } else if (sampler.grammar_mode == AgyGrammarMode::CODE_TAG) {
                piece = code_guard.feed(piece);
            }
        }
        if (!piece.empty()) {
            if (!on_token(piece)) return false;
            gen_tail += piece;
            if (gen_tail.size() > 256) {
                gen_tail.erase(0, gen_tail.size() - 256);
            }
            if (fsm_stop) return false;
            if (sampler.grammar_mode == AgyGrammarMode::PLAN &&
                gen_tail.find("</plan>") != std::string::npos) {
                return false;
            }
            for (const auto& s : sampler.stop) {
                if (!s.empty() && gen_tail.find(s) != std::string::npos) {
                    return false;
                }
            }
        } else if (fsm_stop) {
            return false;
        }
        return true;
    };

    bool have_logits = true;
    int32_t tok_to_forward = -1;
    int spec_drafted = 0;
    int spec_accepted = 0;

    while (generated < sampler.max_tokens && pos < cfg_.max_ctx) {
        if (should_abort && should_abort()) break;

        int32_t cur_tok;
        if (have_logits) {
            cur_tok = sample_logits(sampler, prompt_len);
            if (!emit_token(cur_tok)) break;
        } else {
            cur_tok = tok_to_forward;
        }

        if (generated >= sampler.max_tokens || pos + 1 >= cfg_.max_ctx) {
            forward_token(cur_tok, pos, false);
            cached_tokens_.push_back(cur_tok);
            ++pos;
            break;
        }

        // Adaptive speculation: only pay for a multi-token verification
        // batch when recent n-gram drafts are actually being accepted.
        // A wasted batch costs ~2x a single decode step to produce 1 token;
        // on prose-heavy turns acceptance collapses and always-on drafting
        // made decode *slower*. The EMA (persisted across turns) shrinks the
        // draft to 2/1/0 as acceptance falls, with a periodic full probe.
        const int want_draft = spec_draft_len(
            spec_accept_ema_.load(std::memory_order_relaxed), spec_skip_streak_);
        int32_t draft[3] = {-1, -1, -1};
        const bool ngram_found =
            (pos + 2 <= cfg_.max_ctx) &&
            (generated + 1 < sampler.max_tokens) &&
            find_ngram_draft(cached_tokens_, cur_tok, draft);
        auto draft_ok = [&](int n) {
            if (n <= 0) return false;
            for (int i = 0; i < n; ++i) {
                if (draft[i] < 0 || draft[i] >= cfg_.vocab_size || tokenizer_.is_eos(draft[i])) return false;
            }
            return true;
        };
        const bool have_draft =
            ngram_found && want_draft > 0 &&
            (pos + want_draft + 1 <= cfg_.max_ctx) &&
            (generated + want_draft < sampler.max_tokens) &&
            draft_ok(want_draft);

        if (!have_draft) {
            if (ngram_found && want_draft == 0 && draft_ok(1)) ++spec_skip_streak_;
            forward_token(cur_tok, pos, true);
            cached_tokens_.push_back(cur_tok);
            ++pos;
            have_logits = true;
            continue;
        }
        const int draft_len = want_draft;
        const int accepted_before = spec_accepted;
        const int drafted_before = spec_drafted;

        if (spec_logits_.size() < V * 4) {
            spec_logits_.resize(V * 4);
        }
        int32_t batch_toks[4] = { cur_tok, draft[0], draft[1], draft[2] };
        forward_batch_logits(batch_toks, pos, draft_len + 1, spec_logits_.data());
        cached_tokens_.push_back(cur_tok);
        ++pos;

        bool stop_loop = false;
        bool mismatched = false;
        for (int d = 0; d < draft_len; ++d) {
            ++spec_drafted;
            std::memcpy(logits_.data(), spec_logits_.data() + static_cast<size_t>(d) * V, V * sizeof(float));
            int32_t actual = sample_logits(sampler, prompt_len);
            if (actual == draft[d]) {
                ++spec_accepted;
                if (!emit_token(draft[d])) {
                    stop_loop = true;
                    break;
                }
                cached_tokens_.push_back(draft[d]);
                ++pos;
                if (generated >= sampler.max_tokens || pos >= cfg_.max_ctx) {
                    stop_loop = true;
                    break;
                }
            } else {
                if (!emit_token(actual)) {
                    stop_loop = true;
                    break;
                }
                tok_to_forward = actual;
                have_logits = false;
                mismatched = true;
                break;
            }
        }
        {
            const int round_drafted = spec_drafted - drafted_before;
            const int round_accepted = spec_accepted - accepted_before;
            if (round_drafted > 0) {
                const double obs = static_cast<double>(round_accepted) / static_cast<double>(round_drafted);
                const double ema = spec_accept_ema_.load(std::memory_order_relaxed);
                spec_accept_ema_.store(0.8 * ema + 0.2 * obs, std::memory_order_relaxed);
                spec_skip_streak_ = 0;  // we probed/speculated this round
            }
        }
        if (stop_loop) break;
        if (mismatched) continue;

        std::memcpy(logits_.data(), spec_logits_.data() + static_cast<size_t>(draft_len) * V, V * sizeof(float));
        have_logits = true;
    }

    if (sampler.native_tools) {
        std::vector<ToolCallEvent> completed;
        std::string rest = tool_ic.flush();
        // A just-completed call may only surface at flush if generation ended
        // exactly on the closing markup; normally feed() reports it inline.
        if (!rest.empty()) on_token(rest);
        (void)completed;
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    if (generated > 0 && secs > 1e-4) {
        last_tok_per_sec_.store(static_cast<double>(generated) / secs, std::memory_order_relaxed);
    }
    if (spec_drafted > 0) {
        std::cerr << "[atmosphere-engine] Speculative N-gram: accepted " << spec_accepted
                  << "/" << spec_drafted << " (" << (100 * spec_accepted / spec_drafted) << "%)\n";
    }
    if (on_progress) {
        const double done_tps = (generated > 0 && secs > 1e-4) ? (static_cast<double>(generated) / secs) : 0.0;
        std::string dlabel = "Generated " + std::to_string(generated) + " tokens (" + fmt_tps(done_tps) + " tok/s)";
        on_progress(dlabel, make_phase_json("decode", "done", dlabel, static_cast<int64_t>(secs * 1000.0)));
    }
    return generated;
}

namespace {
struct KvSnapshotHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t model_sig;
    uint32_t n_layers;
    uint32_t kv_blocks_per_pos;
    uint32_t n_tokens;
    uint32_t reserved;
};

bool write_kv_snapshot_file(const std::string& path, const KvSnapshotHeader& hdr,
                            const std::vector<int32_t>& toks,
                            const std::vector<std::vector<BlockQ8_0_F32>>& k_layers,
                            const std::vector<std::vector<BlockQ8_0_F32>>& v_layers) {
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(toks.data()),
              static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
    const std::streamsize layer_bytes =
        static_cast<std::streamsize>(toks.size() * static_cast<size_t>(hdr.kv_blocks_per_pos) * sizeof(BlockQ8_0_F32));
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        ofs.write(reinterpret_cast<const char*>(k_layers[l].data()), layer_bytes);
        ofs.write(reinterpret_cast<const char*>(v_layers[l].data()), layer_bytes);
    }
    ofs.close();
    if (!ofs.good()) return false;
    std::rename(tmp.c_str(), path.c_str());
    return true;
}
} // namespace

bool TransformerModel::save_kv_snapshot(const std::string& path) const {
    if (cached_tokens_.empty()) return false;
    KvSnapshotHeader hdr{0x564B4741u, 1u, model_sig_, static_cast<uint32_t>(cfg_.n_layers),
                         static_cast<uint32_t>(kv_blocks_per_pos_),
                         static_cast<uint32_t>(cached_tokens_.size()), 0u};
    return write_kv_snapshot_file(path, hdr, cached_tokens_, k_cache_, v_cache_);
}

void TransformerModel::save_kv_snapshot_async(const std::string& path) {
    if (cached_tokens_.empty()) return;
    KvSnapshotHeader hdr{0x564B4741u, 1u, model_sig_, static_cast<uint32_t>(cfg_.n_layers),
                         static_cast<uint32_t>(kv_blocks_per_pos_),
                         static_cast<uint32_t>(cached_tokens_.size()), 0u};
    std::vector<int32_t> toks = cached_tokens_;
    std::vector<std::vector<BlockQ8_0_F32>> k_copy;
    std::vector<std::vector<BlockQ8_0_F32>> v_copy;
    const size_t layer_elems = static_cast<size_t>(cached_tokens_.size()) * static_cast<size_t>(kv_blocks_per_pos_);
    k_copy.reserve(k_cache_.size());
    v_copy.reserve(v_cache_.size());
    for (size_t l = 0; l < k_cache_.size(); ++l) {
        const auto& kc = k_cache_[l];
        const auto& vc = v_cache_[l];
        k_copy.emplace_back(kc.begin(), kc.begin() + static_cast<long>(std::min(layer_elems, kc.size())));
        v_copy.emplace_back(vc.begin(), vc.begin() + static_cast<long>(std::min(layer_elems, vc.size())));
    }
    try {
        std::thread([path, hdr, toks = std::move(toks), k_copy = std::move(k_copy), v_copy = std::move(v_copy)]() mutable {
            // Background writer must not compete with the next turn's
            // weight page-faults for UFS bandwidth at default priority.
            ::setpriority(PRIO_PROCESS, 0, 10);
            write_kv_snapshot_file(path, hdr, toks, k_copy, v_copy);
        }).detach();
    } catch (...) {
        write_kv_snapshot_file(path, hdr, toks, k_copy, v_copy);
    }
}

int TransformerModel::load_kv_snapshot(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return 0;
    struct Header {
        uint32_t magic;
        uint32_t version;
        uint64_t model_sig;
        uint32_t n_layers;
        uint32_t kv_blocks_per_pos;
        uint32_t n_tokens;
        uint32_t reserved;
    } hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good() || hdr.magic != 0x564B4741u || hdr.version != 1u ||
        hdr.model_sig != model_sig_ ||
        hdr.n_layers != static_cast<uint32_t>(cfg_.n_layers) ||
        hdr.kv_blocks_per_pos != static_cast<uint32_t>(kv_blocks_per_pos_) ||
        hdr.n_tokens == 0 || hdr.n_tokens > static_cast<uint32_t>(cfg_.max_ctx)) {
        return 0;
    }
    ensure_kv_capacity(static_cast<int>(hdr.n_tokens));
    std::vector<int32_t> toks(hdr.n_tokens);
    ifs.read(reinterpret_cast<char*>(toks.data()),
             static_cast<std::streamsize>(toks.size() * sizeof(int32_t)));
    const std::streamsize layer_bytes =
        static_cast<std::streamsize>(static_cast<size_t>(hdr.n_tokens) * static_cast<size_t>(kv_blocks_per_pos_) * sizeof(BlockQ8_0_F32));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        ifs.read(reinterpret_cast<char*>(k_cache_[l].data()), layer_bytes);
        ifs.read(reinterpret_cast<char*>(v_cache_[l].data()), layer_bytes);
    }
    if (!ifs.good()) return 0;
    cached_tokens_ = std::move(toks);
    std::cerr << "[atmosphere-engine] Restored flash KV snapshot (" << cached_tokens_.size() << " tokens) from " << path << "\n";
    return static_cast<int>(cached_tokens_.size());
}

} // namespace agy
