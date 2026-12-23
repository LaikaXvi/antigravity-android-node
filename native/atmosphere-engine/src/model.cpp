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
    return tv && (tv->type == GgmlType::Q4_K || tv->type == GgmlType::Q6_K ||
                  tv->type == GgmlType::TQ9_128 || tv->type == GgmlType::TQ27_128 || tv->type == GgmlType::TQ81_128);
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

bool load_tensor_f32(const GgufFile& gguf, const std::string& name, std::vector<float>& out) {
    const auto* tv = gguf.find_tensor(name);
    if (!tv) return false;
    const uint64_t row_cols = tv->ne(0);
    const uint64_t total = tv->numel();
    if (row_cols == 0 || total == 0) return false;
    const uint64_t n_rows = total / row_cols;
    out.resize(static_cast<size_t>(total));
    for (uint64_t r = 0; r < n_rows; ++r) {
        dequantize_row(*tv, static_cast<int>(r), out.data() + static_cast<size_t>(r * row_cols), static_cast<int>(row_cols));
    }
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
    moe_io_.stop();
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
        if (l < static_cast<int>(layers_.size()) && layers_[l].is_deltanet) continue;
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
    cfg_.is_qwen4  = cfg_.arch.find("qwen4") != std::string::npos;
    // GGUF Gemma-3 norm weights already have +1 baked in by llama.cpp convert_hf_to_gguf.py;
    // only raw HF weights need +1, so keep rms_add_one = false for standard GGUF files.
    cfg_.rms_add_one = false;
    cfg_.use_geglu = cfg_.is_gemma;

    auto k = [&](const std::string& suffix) { return cfg_.arch + "." + suffix; };
    auto get_int_or_max = [&](const std::string& key, int def) -> int {
        int v = static_cast<int>(gguf_.get_int(key, -1));
        if (v >= 0) return v;
        if (const auto* arr = gguf_.get_int_array(key)) {
            int best = 0;
            for (int32_t x : *arr) {
                if (x > best) best = x;
            }
            if (best > 0) return best;
        }
        return def;
    };

    cfg_.n_embd = static_cast<int>(gguf_.get_int(k("embedding_length"), 0));
    const int n_layers_all = static_cast<int>(gguf_.get_int(k("block_count"), 0));
    const int n_layers_nextn = static_cast<int>(gguf_.get_int(k("nextn_predict_layers"), 0));
    cfg_.n_layers = (n_layers_nextn > 0 && n_layers_nextn < n_layers_all)
                        ? (n_layers_all - n_layers_nextn)
                        : n_layers_all;
    cfg_.n_expert = static_cast<int>(gguf_.get_int(k("expert_count"), 0));
    cfg_.n_expert_used = static_cast<int>(gguf_.get_int(k("expert_used_count"), 0));
    cfg_.n_ff_exp = get_int_or_max(k("expert_feed_forward_length"), 0);
    cfg_.n_ff_shexp = static_cast<int>(gguf_.get_int(k("expert_shared_feed_forward_length"), 0));
    cfg_.expert_weights_scale = static_cast<float>(gguf_.get_float(k("expert_weights_scale"), 1.0));
    cfg_.n_heads = get_int_or_max(k("attention.head_count"), 0);
    cfg_.n_kv_heads = get_int_or_max(k("attention.head_count_kv"), cfg_.n_heads);
    cfg_.head_dim = static_cast<int>(gguf_.get_int(k("attention.key_length"),
                                                   cfg_.n_heads > 0 ? cfg_.n_embd / cfg_.n_heads : 0));
    cfg_.n_rot = static_cast<int>(gguf_.get_int(k("rope.dimension_count"), cfg_.head_dim));
    if (cfg_.n_rot <= 0 || cfg_.n_rot > cfg_.head_dim) cfg_.n_rot = cfg_.head_dim;
    cfg_.n_ff = get_int_or_max(k("feed_forward_length"), 0);
    if (cfg_.n_ff <= 0 && cfg_.n_ff_exp > 0) cfg_.n_ff = cfg_.n_ff_exp;
    cfg_.rms_eps = static_cast<float>(gguf_.get_float(k("attention.layer_norm_rms_epsilon"), 1e-6));
    cfg_.rope_freq_base = static_cast<float>(gguf_.get_float(k("rope.freq_base"), 1000000.0));
    cfg_.rope_local_freq_base = static_cast<float>(gguf_.get_float(k("rope.local_freq_base"), 10000.0));
    cfg_.rope_global_scale = static_cast<float>(gguf_.get_float(k("rope.scaling.factor"), cfg_.is_gemma3 ? 8.0 : 1.0));
    cfg_.sliding_window = static_cast<int>(gguf_.get_int(k("attention.sliding_window"), cfg_.is_gemma3 ? 1024 : 0));
    cfg_.max_ctx = std::max(256, max_ctx);
    cfg_.embd_scale = cfg_.is_gemma ? std::sqrt(static_cast<float>(cfg_.n_embd)) : 1.0f;

    // Qwen4 Hyper-Connections, Gated DeltaNet, and PLE metadata
    cfg_.hc_mult = std::max(1, static_cast<int>(gguf_.get_int(k("hyper_connection.count"), 1)));
    cfg_.hc_low_rank = static_cast<int>(gguf_.get_int(k("hyper_connection.low_rank"), 0));
    cfg_.ssm_conv_kernel = static_cast<int>(gguf_.get_int(k("ssm.conv_kernel"), 4));
    cfg_.ssm_d_inner = static_cast<int>(gguf_.get_int(k("ssm.inner_size"), 0));
    cfg_.ssm_d_state = static_cast<int>(gguf_.get_int(k("ssm.state_size"), 0));
    cfg_.ssm_dt_rank = static_cast<int>(gguf_.get_int(k("ssm.time_step_rank"), 0));
    cfg_.ssm_n_group = static_cast<int>(gguf_.get_int(k("ssm.group_count"), 0));

    cfg_.ple_layer = -1;
    cfg_.ple_n_heads = 0;
    if (const auto* ple_layers = gguf_.get_int_array(k("ple.layers")); ple_layers && !ple_layers->empty()) {
        cfg_.ple_layer = (*ple_layers)[0];
        cfg_.ple_ngram_size = static_cast<int>(gguf_.get_int(k("ple.ngram_size"), 0));
        cfg_.ple_heads_per_ngram = static_cast<int>(gguf_.get_int(k("ple.heads_per_ngram"), 0));
        cfg_.ple_conv_kernel = static_cast<int>(gguf_.get_int(k("ple.conv_kernel"), 0));
        cfg_.ple_eos_token_id = static_cast<int>(gguf_.get_int(k("ple.eos_token_id"), 0));
        cfg_.ple_n_embd = static_cast<int>(gguf_.get_int(k("embedding_length_per_layer_input"), 0));
        if (cfg_.ple_n_embd <= 0) {
            cfg_.ple_n_embd = static_cast<int>(gguf_.get_int(k("embedding_length_per_layer"), 0));
        }
        if (cfg_.ple_ngram_size >= 2 && cfg_.ple_heads_per_ngram > 0) {
            cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
        }
        auto load_u64_meta = [&](const std::string& mkey, std::vector<uint64_t>& dst) {
            dst.clear();
            if (const auto* u = gguf_.get_uint64_array(mkey)) {
                dst = *u;
            } else if (const auto* i32 = gguf_.get_int_array(mkey)) {
                dst.reserve(i32->size());
                for (int32_t v : *i32) dst.push_back(static_cast<uint64_t>(static_cast<uint32_t>(v)));
            }
        };
        load_u64_meta(k("ple.layer_multipliers"), cfg_.ple_multipliers);
        load_u64_meta(k("ple.head_offsets"), cfg_.ple_head_offsets);
        load_u64_meta(k("ple.head_vocab_sizes"), cfg_.ple_head_vocab_sizes);
    }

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

    hc_head_norm_.clear();
    hc_head_down_ = nullptr;
    hc_head_up_ = nullptr;
    if (cfg_.is_qwen4 && cfg_.hc_mult > 1) {
        if (!load_tensor_f32(gguf_, "output_hc_norm.weight", hc_head_norm_)) {
            err = "Missing output_hc_norm.weight for qwen4exp";
            return false;
        }
        hc_head_down_ = gguf_.require_tensor("output_hc_down.weight", err);
        hc_head_up_   = gguf_.require_tensor("output_hc_up.weight", err);
        if (!hc_head_down_ || !hc_head_up_) return false;
    } else if (!load_norm_vec(gguf_, "output_norm.weight", cfg_.n_embd, output_norm_) &&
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
        if (cfg_.is_qwen4 && cfg_.hc_mult > 1) {
            if (!load_tensor_f32(gguf_, p + "hc_attn_norm.weight", lw.hc_attn_norm)) {
                err = "Missing " + p + "hc_attn_norm.weight";
                return false;
            }
            lw.hc_attn_up = gguf_.require_tensor(p + "hc_attn_up.weight", err);
            if (!lw.hc_attn_up) return false;
            lw.hc_attn_down_inject = gguf_.find_tensor(p + "hc_attn_down_inject.weight");
            if (!lw.hc_attn_down_inject) {
                lw.hc_attn_down   = gguf_.require_tensor(p + "hc_attn_down.weight", err);
                lw.hc_attn_inject = gguf_.require_tensor(p + "hc_attn_inject.weight", err);
                if (!lw.hc_attn_down || !lw.hc_attn_inject) return false;
            }
            if (!load_tensor_f32(gguf_, p + "hc_ffn_norm.weight", lw.hc_ffn_norm)) {
                err = "Missing " + p + "hc_ffn_norm.weight";
                return false;
            }
            lw.hc_ffn_up = gguf_.require_tensor(p + "hc_ffn_up.weight", err);
            if (!lw.hc_ffn_up) return false;
            lw.hc_ffn_down_inject = gguf_.find_tensor(p + "hc_ffn_down_inject.weight");
            if (!lw.hc_ffn_down_inject) {
                lw.hc_ffn_down   = gguf_.require_tensor(p + "hc_ffn_down.weight", err);
                lw.hc_ffn_inject = gguf_.require_tensor(p + "hc_ffn_inject.weight", err);
                if (!lw.hc_ffn_down || !lw.hc_ffn_inject) return false;
            }
        } else {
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
        }
        load_norm_vec(gguf_, p + "attn_q_norm.weight", cfg_.head_dim, lw.q_norm);
        load_norm_vec(gguf_, p + "attn_k_norm.weight", cfg_.head_dim, lw.k_norm);

        // Detect Gated DeltaNet linear-attention layers first (Qwen3.5/3.6/4 hybrid layers)
        lw.ssm_in         = gguf_.find_tensor(p + "ssm_in.weight");
        lw.wqkv_z         = gguf_.find_tensor(p + "attn_qkv_gate.weight");
        lw.wqkv           = gguf_.find_tensor(p + "attn_qkv.weight");
        lw.wqkv_gate      = gguf_.find_tensor(p + "attn_gate.weight");
        lw.ssm_beta_alpha = gguf_.find_tensor(p + "ssm_beta_alpha.weight");
        lw.ssm_beta       = gguf_.find_tensor(p + "ssm_beta.weight");
        lw.ssm_alpha      = gguf_.find_tensor(p + "ssm_alpha.weight");
        lw.ssm_out        = gguf_.find_tensor(p + "ssm_out.weight");
        lw.ssm_a          = gguf_.find_tensor(p + "ssm_a");
        lw.ssm_dt         = gguf_.find_tensor(p + "ssm_dt.bias");
        lw.ssm_conv1d     = gguf_.find_tensor(p + "ssm_conv1d.weight");
        lw.is_deltanet    = (lw.ssm_out != nullptr && (lw.ssm_in != nullptr || lw.wqkv_z != nullptr || lw.wqkv != nullptr));

        if (lw.is_deltanet) {
            load_tensor_f32(gguf_, p + "ssm_a", lw.ssm_a_vec);
            load_tensor_f32(gguf_, p + "ssm_dt.bias", lw.ssm_dt_vec);
            load_tensor_f32(gguf_, p + "ssm_norm.weight", lw.ssm_norm_vec);
            load_tensor_f32(gguf_, p + "ssm_conv1d.weight", lw.ssm_conv1d_vec);
        } else {
            lw.wq = gguf_.require_tensor(p + "attn_q.weight", err);
            lw.wk = gguf_.require_tensor(p + "attn_k.weight", err);
            lw.wv = gguf_.require_tensor(p + "attn_v.weight", err);
            lw.wo = gguf_.require_tensor(p + "attn_output.weight", err);
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo) {
                return false;
            }
            lw.has_gated_q = (lw.wq->ne(1) == static_cast<uint64_t>(2 * cfg_.n_heads * cfg_.head_dim));
        }

        // Optional Qwen4 PLE tensors on the designated PLE layer
        if (cfg_.is_qwen4 && l == cfg_.ple_layer) {
            lw.ple_key   = gguf_.find_tensor(p + "ple_key.weight");
            lw.ple_value = gguf_.find_tensor(p + "ple_value.weight");
            load_tensor_f32(gguf_, p + "ple_norm_key.weight", lw.ple_norm_key);
            load_tensor_f32(gguf_, p + "ple_norm_query.weight", lw.ple_norm_query);
            load_tensor_f32(gguf_, p + "ple_norm_conv.weight", lw.ple_norm_conv);
            load_tensor_f32(gguf_, p + "ple_conv1d.weight", lw.ple_conv1d);
        }

        if (cfg_.n_expert > 0) {
            lw.ffn_gate_inp       = gguf_.find_tensor(p + "ffn_gate_inp.weight");
            lw.ffn_gate_exps      = gguf_.find_tensor(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps        = gguf_.find_tensor(p + "ffn_up_exps.weight");
            lw.ffn_gate_up_exps   = gguf_.find_tensor(p + "ffn_gate_up_exps.weight");
            lw.ffn_down_exps      = gguf_.find_tensor(p + "ffn_down_exps.weight");
            lw.ffn_gate_inp_shexp = gguf_.find_tensor(p + "ffn_gate_inp_shexp.weight");
            lw.ffn_gate_shexp     = gguf_.find_tensor(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp       = gguf_.find_tensor(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp     = gguf_.find_tensor(p + "ffn_down_shexp.weight");
            const bool has_routed = lw.ffn_gate_inp && lw.ffn_down_exps &&
                                    (lw.ffn_gate_up_exps || (lw.ffn_gate_exps && lw.ffn_up_exps));
            if (!has_routed) {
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

    // Optional Qwen4 on-disk N-Gram / PLE embedding table (mmap zero-copy row lookup) & MTP head
    ngram_embd_ = gguf_.find_tensor("per_layer_token_embd.weight");
    if (!ngram_embd_) ngram_embd_ = gguf_.find_tensor("ngram_embd.weight");
    if (cfg_.is_qwen4 && cfg_.ple_n_embd <= 0 && ngram_embd_ && ngram_embd_->ne(0) > 0) {
        cfg_.ple_n_embd = static_cast<int>(ngram_embd_->ne(0));
    }
    per_layer_embd_scale_ = 1.0f;
    {
        std::vector<float> svec;
        if (load_tensor_f32(gguf_, "per_layer_token_embd.scale", svec) && !svec.empty()) {
            per_layer_embd_scale_ = svec[0];
        }
    }
    mtp_norm_    = gguf_.find_tensor("mtp.norm.weight");
    mtp_fc_      = gguf_.find_tensor("mtp.fc.weight");
    mtp_lm_head_ = gguf_.find_tensor("mtp.lm_head.weight");
    if (!mtp_lm_head_) mtp_lm_head_ = output_weight_;

    deltanet_states_.resize(static_cast<size_t>(cfg_.n_layers));
    int n_deltanet_layers = 0;
    for (int l = 0; l < cfg_.n_layers; ++l) {
        if (layers_[l].is_deltanet) {
            ++n_deltanet_layers;
            const int v_heads = (cfg_.ssm_dt_rank > 0) ? cfg_.ssm_dt_rank : cfg_.n_heads;
            const int k_heads = (cfg_.ssm_n_group > 0) ? cfg_.ssm_n_group : v_heads;
            const int s_dim   = (cfg_.ssm_d_state > 0) ? cfg_.ssm_d_state : cfg_.head_dim;
            const int conv_ch = 2 * k_heads * s_dim + v_heads * s_dim;
            deltanet_states_[l].init(v_heads, s_dim, k_heads, cfg_.ssm_conv_kernel, conv_ch);
        }
    }
    if (cfg_.is_qwen4 && cfg_.ple_layer >= 0 && cfg_.ple_conv_kernel > 0 && cfg_.ple_ngram_size > 0) {
        const int ple_hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;
        ple_state_.init(ple_hist, cfg_.hc_mult * cfg_.n_embd);
    } else {
        ple_state_.init(0, 0);
    }
    qwen4_mtp_.clear();
    if (cfg_.is_qwen4 && cfg_.hc_mult > 1 && n_layers_nextn > 0) {
        const int ml = cfg_.n_layers;
        const std::string mp = "blk." + std::to_string(ml) + ".";
        qwen4_mtp_.layer_idx = ml;
        qwen4_mtp_.eh_proj = gguf_.find_tensor(mp + "nextn.eh_proj.weight");
        qwen4_mtp_.hc_head_down = gguf_.find_tensor(mp + "nextn.hc_head_down.weight");
        qwen4_mtp_.hc_head_up   = gguf_.find_tensor(mp + "nextn.hc_head_up.weight");
        const bool ok_norms =
            load_tensor_f32(gguf_, mp + "nextn.enorm.weight", qwen4_mtp_.enorm) &&
            load_tensor_f32(gguf_, mp + "nextn.hnorm.weight", qwen4_mtp_.hnorm) &&
            load_tensor_f32(gguf_, mp + "nextn.hc_head_norm.weight", qwen4_mtp_.hc_head_norm);
        auto& mlw = qwen4_mtp_.layer;
        const bool ok_hc =
            load_tensor_f32(gguf_, mp + "hc_attn_norm.weight", mlw.hc_attn_norm) &&
            load_tensor_f32(gguf_, mp + "hc_ffn_norm.weight", mlw.hc_ffn_norm);
        mlw.hc_attn_up = gguf_.find_tensor(mp + "hc_attn_up.weight");
        mlw.hc_attn_down_inject = gguf_.find_tensor(mp + "hc_attn_down_inject.weight");
        mlw.hc_attn_down = gguf_.find_tensor(mp + "hc_attn_down.weight");
        mlw.hc_attn_inject = gguf_.find_tensor(mp + "hc_attn_inject.weight");
        mlw.hc_ffn_up = gguf_.find_tensor(mp + "hc_ffn_up.weight");
        mlw.hc_ffn_down_inject = gguf_.find_tensor(mp + "hc_ffn_down_inject.weight");
        mlw.hc_ffn_down = gguf_.find_tensor(mp + "hc_ffn_down.weight");
        mlw.hc_ffn_inject = gguf_.find_tensor(mp + "hc_ffn_inject.weight");
        load_norm_vec(gguf_, mp + "attn_q_norm.weight", cfg_.head_dim, mlw.q_norm);
        load_norm_vec(gguf_, mp + "attn_k_norm.weight", cfg_.head_dim, mlw.k_norm);
        mlw.wq = gguf_.find_tensor(mp + "attn_q.weight");
        mlw.wk = gguf_.find_tensor(mp + "attn_k.weight");
        mlw.wv = gguf_.find_tensor(mp + "attn_v.weight");
        mlw.wo = gguf_.find_tensor(mp + "attn_output.weight");
        if (mlw.wq) mlw.has_gated_q = (mlw.wq->ne(1) == static_cast<uint64_t>(2 * cfg_.n_heads * cfg_.head_dim));
        mlw.ffn_gate_inp       = gguf_.find_tensor(mp + "ffn_gate_inp.weight");
        mlw.ffn_gate_exps      = gguf_.find_tensor(mp + "ffn_gate_exps.weight");
        mlw.ffn_up_exps        = gguf_.find_tensor(mp + "ffn_up_exps.weight");
        mlw.ffn_gate_up_exps   = gguf_.find_tensor(mp + "ffn_gate_up_exps.weight");
        mlw.ffn_down_exps      = gguf_.find_tensor(mp + "ffn_down_exps.weight");
        mlw.ffn_gate_inp_shexp = gguf_.find_tensor(mp + "ffn_gate_inp_shexp.weight");
        mlw.ffn_gate_shexp     = gguf_.find_tensor(mp + "ffn_gate_shexp.weight");
        mlw.ffn_up_shexp       = gguf_.find_tensor(mp + "ffn_up_shexp.weight");
        mlw.ffn_down_shexp     = gguf_.find_tensor(mp + "ffn_down_shexp.weight");
        const bool has_hc_attn = mlw.hc_attn_up && (mlw.hc_attn_down_inject || (mlw.hc_attn_down && mlw.hc_attn_inject));
        const bool has_hc_ffn  = mlw.hc_ffn_up  && (mlw.hc_ffn_down_inject  || (mlw.hc_ffn_down  && mlw.hc_ffn_inject));
        const bool has_moe     = mlw.ffn_gate_inp && mlw.ffn_down_exps &&
                                 (mlw.ffn_gate_up_exps || (mlw.ffn_gate_exps && mlw.ffn_up_exps));
        if (qwen4_mtp_.eh_proj && qwen4_mtp_.hc_head_down && qwen4_mtp_.hc_head_up &&
            ok_norms && ok_hc && has_hc_attn && has_hc_ffn &&
            mlw.wq && mlw.wk && mlw.wv && mlw.wo && has_moe) {
            qwen4_mtp_.loaded = true;
        } else {
            qwen4_mtp_.clear();
        }
    }
    if (const char* env_tk = std::getenv("AGY_MOE_TOP_K")) {
        const int v = std::atoi(env_tk);
        if (v > 0) cfg_.moe_top_k_cap = v;
    }
    if (cfg_.is_qwen4) {
        std::cerr << "[atmosphere-engine] Qwen4Exp native mode: layers=" << cfg_.n_layers
                  << " (nextn=" << n_layers_nextn << (qwen4_mtp_.loaded ? " MTP-draft-ready" : " skipped") << ")"
                  << " deltanet=" << n_deltanet_layers << " hc=" << cfg_.hc_mult
                  << " experts=" << cfg_.n_expert << "x" << cfg_.active_moe_top_k()
                  << " ple_layer=" << cfg_.ple_layer << " ple_embd=" << cfg_.ple_n_embd << "\n";
    }

    // Allocate Q8_0 KV cache lazily in 256-token chunks (~20 MB initial vs 160 MB upfront -> keeps GGUF hot!)
    kv_dim_ = cfg_.n_kv_heads * cfg_.head_dim;
    kv_blocks_per_pos_ = kv_dim_ / 32;
    kv_cap_ = 0;
    k_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    v_cache_.assign(static_cast<size_t>(cfg_.n_layers), {});
    ensure_kv_capacity(256);
    cached_tokens_.clear();
    recr_ckpt_.clear();
    prefix_ckpt_.clear();

    // Compute lightweight model signature so KV snapshots are only loaded for matching model+dims
    model_sig_ = static_cast<uint64_t>(gguf_.file_size()) ^
                 (static_cast<uint64_t>(cfg_.n_layers) << 40) ^
                 (static_cast<uint64_t>(cfg_.n_embd) << 24) ^
                 (static_cast<uint64_t>(cfg_.vocab_size) << 4) ^
                 static_cast<uint64_t>(kv_dim_);

    // Allocate reusable scratch buffers once
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int hc_dim = cfg_.hc_mult * cfg_.n_embd;
    const int max_act = std::max({cfg_.n_embd, q_dim, cfg_.n_ff, hc_dim});
    x_.resize(static_cast<size_t>(cfg_.n_embd));
    x_hc_.resize(static_cast<size_t>(hc_dim));
    xb_.resize(static_cast<size_t>(std::max(cfg_.n_embd, q_dim)));
    xb2_.resize(static_cast<size_t>(cfg_.n_embd));
    q_.resize(static_cast<size_t>(q_dim));
    q_gate_.resize(static_cast<size_t>(q_dim));
    k_.resize(static_cast<size_t>(kv_dim_));
    v_.resize(static_cast<size_t>(kv_dim_));
    att_.resize(static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.max_ctx));
    h1_.resize(static_cast<size_t>(std::max(1, cfg_.n_ff)));
    h2_.resize(static_cast<size_t>(std::max(1, cfg_.n_ff)));
    logits_.resize(static_cast<size_t>(cfg_.vocab_size));
    q8_buf_.resize(static_cast<size_t>(max_act / 32 + 2));
    q8k_buf_.resize(static_cast<size_t>(max_act / 256 + 2));

    const int half_rot = cfg_.n_rot / 2;
    rope_inv_global_.resize(static_cast<size_t>(half_rot));
    rope_inv_local_.resize(static_cast<size_t>(half_rot));
    rope_cos_.resize(static_cast<size_t>(half_rot));
    rope_sin_.resize(static_cast<size_t>(half_rot));
    for (int i = 0; i < half_rot; ++i) {
        const float exp_f = static_cast<float>(2 * i) / static_cast<float>(cfg_.n_rot);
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
            if (cfg_.is_qwen4 && output_weight_) {
                const size_t avail_mb = avail_ram_mb();
                const size_t out_mb = output_weight_->nbytes >> 20;
                const size_t budget_mb = gpu_budget_mb > 0
                    ? static_cast<size_t>(gpu_budget_mb)
                    : (avail_mb > 1800 ? std::min<size_t>(900, ((avail_mb - 1200) * 60) / 100) : 0);
                if (out_mb > 0 && out_mb <= budget_mb && cl_.upload_tensor(output_weight_)) {
                    const int E = cfg_.n_embd;
                    const int V = cfg_.vocab_size;
                    std::vector<float> tx(static_cast<size_t>(E));
                    for (int i = 0; i < E; ++i) tx[i] = static_cast<float>((i % 17) - 8) * 0.125f;
                    std::vector<float> yg(static_cast<size_t>(V), 0.0f);
                    std::vector<float> yc(static_cast<size_t>(V), 0.0f);
                    cl_.matvec(output_weight_, tx.data(), yg.data(), V, E); // JIT warmup
                    auto tg0 = std::chrono::steady_clock::now();
                    const bool ok_g = cl_.matvec(output_weight_, tx.data(), yg.data(), V, E);
                    double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

                    std::vector<BlockQ8_0_F32> tx_q8(static_cast<size_t>(E / 32));
                    std::vector<BlockQ8_K> tx_q8k(static_cast<size_t>(std::max(1, E / 256)));
                    const bool out_k = uses_q8k(output_weight_) && (E % 256 == 0);
                    if (out_k) quantize_row_q8_k(tx.data(), tx_q8k.data(), E);
                    else quantize_row_q8_0(tx.data(), tx_q8.data(), E);
                    auto tc0 = std::chrono::steady_clock::now();
                    matvec(*pool_, *output_weight_, tx.data(), out_k ? nullptr : tx_q8.data(), out_k ? tx_q8k.data() : nullptr, yc.data(), V, E);
                    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

                    std::vector<float> row0(static_cast<size_t>(E), 0.0f);
                    dequantize_row(*output_weight_, 0, row0.data(), E);
                    double ref0 = 0.0;
                    for (int i = 0; i < E; ++i) ref0 += static_cast<double>(row0[i]) * static_cast<double>(tx[i]);
                    const double rel = std::fabs(yg[0] - static_cast<float>(ref0)) / std::max(1.0, std::fabs(ref0));
                    std::cerr << "[atmosphere-engine] Qwen4 OpenCL lm_head probe (" << cl_info << "): gpu_ms="
                              << static_cast<int>(gpu_ms) << " cpu_ms=" << static_cast<int>(cpu_ms)
                              << " rel_err=" << rel << "\n";
                    if (ok_g && rel <= 0.02 && gpu_ms < cpu_ms * 0.95) {
                        gguf_.release_pages(output_weight_);
                        std::cerr << "[atmosphere-engine] Qwen4 OpenCL active on lm_head (" << out_mb << " MB)\n";
                    } else {
                        cl_.shutdown();
                    }
                } else {
                    cl_.shutdown();
                }
            } else {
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
            }
        } else {
            std::cerr << "[atmosphere-engine] OpenCL unavailable (" << cl_info << "); using zero-copy NEON CPU\n";
        }
    }
    {
        auto is_supported_quant = [](GgmlType t) -> bool {
            switch (t) {
                case GgmlType::F32:
                case GgmlType::F16:
                case GgmlType::BF16:
                case GgmlType::Q4_0:
                case GgmlType::Q4_1:
                case GgmlType::Q5_0:
                case GgmlType::Q5_1:
                case GgmlType::Q8_0:
                case GgmlType::Q2_K:
                case GgmlType::Q3_K:
                case GgmlType::Q4_K:
                case GgmlType::Q5_K:
                case GgmlType::Q6_K:
                case GgmlType::IQ4_NL:
                case GgmlType::IQ4_XS:
                case GgmlType::TQ1_0:
                case GgmlType::TQ2_0:
                case GgmlType::TQ9_128:
                case GgmlType::TQ27_128:
                case GgmlType::TQ81_128:
                case GgmlType::PTQ1_0:
                    return true;
                default:
                    return false;
            }
        };
        int unsup_count = 0;
        for (const auto& kv : gguf_.tensors()) {
            if (!is_supported_quant(kv.second.type)) {
                if (unsup_count < 8) {
                    std::cerr << "[atmosphere-engine] WARNING: unsupported quant type="
                              << static_cast<uint32_t>(kv.second.type)
                              << " on tensor '" << kv.first << "' (will evaluate as zeros!)\n";
                }
                ++unsup_count;
            }
        }
        if (unsup_count > 0) {
            std::cerr << "[atmosphere-engine] WARNING: " << unsup_count
                      << " tensor(s) have unsupported quant types!\n";
        }
    }
    const size_t init_avail = avail_ram_mb();
    bool prefer_resident = true;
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
        prefer_resident = init_avail == 0 ||
            weight_bytes <= (init_avail * 1024ULL * 1024ULL * 6ULL) / 5ULL;
        streaming_moe_ = (!prefer_resident && cfg_.n_expert > 0);
        // For sparse MoE models larger than RAM, use MADV_NORMAL (128KB batched UFS readahead
        // + standard LRU cache retention for hot shared weights/experts). MADV_RANDOM forces
        // 4KB page-at-a-time UFS faults (3x slower!), and MADV_SEQUENTIAL drop-behind evicts hot weights.
        gguf_.set_normal_access(prefer_resident || streaming_moe_);
        std::cerr << "[atmosphere-engine] Weight access: "
                  << (prefer_resident ? "resident (MADV_NORMAL)"
                                      : (streaming_moe_ ? "sparse-moe (MADV_NORMAL + targeted WILLNEED)"
                                                        : "streaming (MADV_SEQUENTIAL)"))
                  << " file=" << (weight_bytes >> 20) << "MB MemAvailable=" << init_avail << "MB\n";
        if (init_avail > 0) {
            std::cerr << "[atmosphere-engine] mmap active; MemAvailable=" << init_avail
                      << " MB (RAM floor=750 MB)\n";
        }
        expert_cache_.clear();
        moe_io_.stop();
        if (streaming_moe_ && cfg_.n_expert > 0) {
            size_t max_exp_bytes = 0;
            size_t dense_bytes = 0;
            if (tok_embd_) dense_bytes += tok_embd_->nbytes;
            if (output_weight_ && output_weight_ != tok_embd_) dense_bytes += output_weight_->nbytes;
            if (hc_head_down_) dense_bytes += hc_head_down_->nbytes;
            if (hc_head_up_)   dense_bytes += hc_head_up_->nbytes;
            for (const auto& lw : layers_) {
                auto add_dense = [&](const TensorView* tv) { if (tv) dense_bytes += tv->nbytes; };
                add_dense(lw.hc_attn_down_inject); add_dense(lw.hc_attn_down); add_dense(lw.hc_attn_inject); add_dense(lw.hc_attn_up);
                add_dense(lw.hc_ffn_down_inject);  add_dense(lw.hc_ffn_down);  add_dense(lw.hc_ffn_inject);  add_dense(lw.hc_ffn_up);
                add_dense(lw.wqkv_z); add_dense(lw.wqkv); add_dense(lw.wqkv_gate);
                add_dense(lw.ssm_beta_alpha); add_dense(lw.ssm_beta); add_dense(lw.ssm_alpha); add_dense(lw.ssm_out);
                add_dense(lw.wq); add_dense(lw.wk); add_dense(lw.wv); add_dense(lw.wo);
                add_dense(lw.ffn_gate_inp); add_dense(lw.ffn_gate_inp_shexp);
                add_dense(lw.ffn_gate_shexp); add_dense(lw.ffn_up_shexp); add_dense(lw.ffn_down_shexp);
                add_dense(lw.w_gate); add_dense(lw.w_up); add_dense(lw.w_down);
                if (!lw.ffn_gate_inp) continue;
                size_t b = 0;
                if (lw.ffn_gate_up_exps) b += lw.ffn_gate_up_exps->nbytes / static_cast<size_t>(cfg_.n_expert);
                else {
                    if (lw.ffn_gate_exps) b += lw.ffn_gate_exps->nbytes / static_cast<size_t>(cfg_.n_expert);
                    if (lw.ffn_up_exps)   b += lw.ffn_up_exps->nbytes / static_cast<size_t>(cfg_.n_expert);
                }
                if (lw.ffn_down_exps) b += lw.ffn_down_exps->nbytes / static_cast<size_t>(cfg_.n_expert);
                if (b > max_exp_bytes) max_exp_bytes = b;
            }
            const size_t dense_mb = dense_bytes >> 20;
            size_t budget_mb = 0;
            if (const char* env_mb = std::getenv("AGY_EXPERT_CACHE_MB")) {
                const long v = std::atol(env_mb);
                if (v > 0) budget_mb = static_cast<size_t>(v);
            }
            if (budget_mb > 0 && max_exp_bytes > 0) {
                expert_cache_.init(budget_mb * 1024ULL * 1024ULL, max_exp_bytes);
                if (expert_cache_.enabled()) {
                    moe_io_.start(4);
                    std::cerr << "[atmosphere-engine] MoE LFU-LRU expert cache enabled: "
                              << expert_cache_.max_slots << " slots ("
                              << (expert_cache_.budget_bytes >> 20) << " MB, "
                              << (max_exp_bytes >> 10) << " KB/expert, dense=" << dense_mb
                              << " MB, io_threads=4)\n";
                }
            } else {
                moe_io_.start(4);
                std::cerr << "[atmosphere-engine] MoE zero-copy mmap + cold-budget(max_cold=2) + async QD=4 active (dense="
                          << dense_mb << " MB, expert=" << (max_exp_bytes >> 10) << " KB)\n";
            }
        }
    }
    stop_warmup_.store(false, std::memory_order_release);
    if (warmup_thread_.joinable()) {
        stop_warmup_.store(true, std::memory_order_release);
        warmup_thread_.join();
        stop_warmup_.store(false, std::memory_order_release);
    }
    if (prefer_resident && init_avail > 1400 && gguf_.file_size() > 0) {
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
                                           float* out, ThreadPool* pool) {
    // Gated DeltaNet recurrent delta-rule update per head:
    //   S_t = decay_h * S_{t-1} + beta_h * (v_t - S_{t-1}^T k_t) k_t^T
    //   o_t = S_t^T q_t
    const int H = state.n_heads;
    const int D = state.head_dim;
    if (H <= 0 || D <= 0) return;

    auto run_heads = [&](int h0, int h1) {
        thread_local std::vector<float> v_hat_buf;
        thread_local std::vector<float> delta_buf;
        if (static_cast<int>(v_hat_buf.size()) < D) {
            v_hat_buf.resize(static_cast<size_t>(D));
            delta_buf.resize(static_cast<size_t>(D));
        }
        float* v_hat = v_hat_buf.data();
        float* delta = delta_buf.data();
        for (int h = h0; h < h1; ++h) {
            float* S = state.s.data() + static_cast<size_t>(h) * D * D;
            const float* qh = q + static_cast<size_t>(h) * D;
            const float* kh = k + static_cast<size_t>(h) * D;
            const float* vh = v + static_cast<size_t>(h) * D;
            float* oh = out + static_cast<size_t>(h) * D;
            const float g = decay ? decay[h] : 0.99f;
            const float b = beta ? beta[h] : 1.0f;

            // 1. Decay S and retrieve v_hat = S^T @ k
            std::memset(v_hat, 0, static_cast<size_t>(D) * sizeof(float));
            for (int r = 0; r < D; ++r) {
                float* sr = S + static_cast<size_t>(r) * D;
                const float kr = kh[r];
                int c = 0;
#ifdef AGY_USE_NEON
                const float32x4_t vg = vdupq_n_f32(g);
                const float32x4_t vkr = vdupq_n_f32(kr);
                for (; c + 3 < D; c += 4) {
                    float32x4_t vs = vmulq_f32(vld1q_f32(sr + c), vg);
                    vst1q_f32(sr + c, vs);
                    float32x4_t vv = vld1q_f32(v_hat + c);
                    vst1q_f32(v_hat + c, vfmaq_f32(vv, vs, vkr));
                }
#endif
                for (; c < D; ++c) {
                    sr[c] *= g;
                    v_hat[c] += sr[c] * kr;
                }
            }
            for (int c = 0; c < D; ++c) {
                delta[c] = (vh[c] - v_hat[c]) * b;
            }
            // 2. Delta update: S += k * delta^T, and readout o = S^T @ q
            std::memset(oh, 0, static_cast<size_t>(D) * sizeof(float));
            for (int r = 0; r < D; ++r) {
                float* sr = S + static_cast<size_t>(r) * D;
                const float kr = kh[r];
                const float qr = qh[r];
                int c = 0;
#ifdef AGY_USE_NEON
                const float32x4_t vkr = vdupq_n_f32(kr);
                const float32x4_t vqr = vdupq_n_f32(qr);
                for (; c + 3 < D; c += 4) {
                    float32x4_t vs = vfmaq_f32(vld1q_f32(sr + c), vld1q_f32(delta + c), vkr);
                    vst1q_f32(sr + c, vs);
                    float32x4_t vo = vld1q_f32(oh + c);
                    vst1q_f32(oh + c, vfmaq_f32(vo, vs, vqr));
                }
#endif
                for (; c < D; ++c) {
                    const float updated = sr[c] + kr * delta[c];
                    sr[c] = updated;
                    oh[c] += updated * qr;
                }
            }
        }
    };

    if (pool && H >= 4) {
        pool->parallel_for(H, run_heads);
    } else {
        run_heads(0, H);
    }
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void TransformerModel::run_hc_mix(const float* x_hc, const std::vector<float>& w_norm,
                                  const TensorView* w_down, const TensorView* w_up,
                                  const TensorView* w_inject, const TensorView* w_down_inject,
                                  float* out_mixed, float* out_inject) {
    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const int hc_dim = hc * E;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    std::vector<float> xn(static_cast<size_t>(hc_dim));
    for (int c = 0; c < hc; ++c) {
        const float* src = x_hc + static_cast<size_t>(c) * E;
        const float* wn = (w_norm.size() >= static_cast<size_t>(hc_dim))
                              ? (w_norm.data() + static_cast<size_t>(c) * E)
                              : w_norm.data();
        rms_norm(xn.data() + static_cast<size_t>(c) * E, src, wn, E, cfg_.rms_eps, false);
    }

    const bool need_k = ((w_down_inject && uses_q8k(w_down_inject)) ||
                         (w_down && uses_q8k(w_down)) ||
                         (w_inject && uses_q8k(w_inject))) && (hc_dim % 256 == 0);
    if (need_k) quantize_row_q8_k(xn.data(), q8k_buf_.data(), hc_dim);
    quantize_row_q8_0(xn.data(), q8_buf_.data(), hc_dim);
    const BlockQ8_K* pq8k = need_k ? q8k_buf_.data() : nullptr;

    std::vector<float> lo;
    if (w_down_inject) {
        const int total_rows = static_cast<int>(w_down_inject->ne(1));
        const int n_lo = std::max(1, total_rows - hc);
        std::vector<float> lo_inj(static_cast<size_t>(total_rows), 0.0f);
        matvec(*pool_, *w_down_inject, xn.data(), q8_buf_.data(), pq8k, lo_inj.data(), total_rows, hc_dim);
        for (float& v : lo_inj) v *= inv_hc;
        lo.assign(lo_inj.begin(), lo_inj.begin() + n_lo);
        if (out_inject) {
            for (int c = 0; c < hc && (n_lo + c) < total_rows; ++c) {
                out_inject[c] = lo_inj[static_cast<size_t>(n_lo + c)];
            }
        }
    } else if (w_down) {
        const int n_lo = static_cast<int>(w_down->ne(1));
        lo.assign(static_cast<size_t>(n_lo), 0.0f);
        matvec(*pool_, *w_down, xn.data(), q8_buf_.data(), pq8k, lo.data(), n_lo, hc_dim);
        for (float& v : lo) v *= inv_hc;
        if (w_inject && out_inject) {
            matvec(*pool_, *w_inject, xn.data(), q8_buf_.data(), pq8k, out_inject, hc, hc_dim);
            for (int c = 0; c < hc; ++c) out_inject[c] *= inv_hc;
        }
    }
    for (float& v : lo) v = silu_f32(v);

    std::vector<float> gate(static_cast<size_t>(hc_dim), 0.0f);
    if (w_up && !lo.empty()) {
        const int n_lo = static_cast<int>(lo.size());
        std::vector<BlockQ8_0_F32> lq8(static_cast<size_t>((n_lo + 31) / 32));
        std::vector<BlockQ8_K> lq8k(static_cast<size_t>((n_lo + 255) / 256));
        quantize_row_q8_0(lo.data(), lq8.data(), n_lo);
        const bool up_k = uses_q8k(w_up) && (n_lo % 256 == 0);
        if (up_k) quantize_row_q8_k(lo.data(), lq8k.data(), n_lo);
        matvec(*pool_, *w_up, lo.data(), lq8.data(), up_k ? lq8k.data() : nullptr, gate.data(), hc_dim, n_lo);
    }

    std::fill(out_mixed, out_mixed + E, 0.0f);
    for (int c = 0; c < hc; ++c) {
        const float* xnc = xn.data() + static_cast<size_t>(c) * E;
        const float* gc  = gate.data() + static_cast<size_t>(c) * E;
        for (int i = 0; i < E; ++i) {
            out_mixed[i] += xnc[i] * sigmoid_f32(gc[i]);
        }
    }
    for (int i = 0; i < E; ++i) out_mixed[i] *= inv_hc;
}

void TransformerModel::run_hc_combine(float* x_hc, const float* block_out, const float* inject) {
    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoid_f32(inject[c]);
        float* dst = x_hc + static_cast<size_t>(c) * E;
        for (int i = 0; i < E; ++i) {
            dst[i] += block_out[i] * w;
        }
    }
}

void TransformerModel::run_ple_layer(int layer_idx, int32_t token_id, float* x_hc) {
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    if (!ngram_embd_ || !lw.ple_key || !lw.ple_value || cfg_.ple_n_heads <= 0 || cfg_.ple_n_embd <= 0) return;

    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const int hc_dim = hc * E;
    const int n_gram = cfg_.ple_ngram_size;
    const int per_gram = cfg_.ple_heads_per_ngram;
    const int n_heads = cfg_.ple_n_heads;
    const int emb_dim = cfg_.ple_n_embd;
    const int32_t eos = cfg_.ple_eos_token_id;

    // 1. Update token history & compute per-head n-gram hash row indices (1:1 with llama.cpp qwen4exp)
    ple_state_.tok_hist.push_back(token_id);
    std::vector<int64_t> ctx(static_cast<size_t>(n_gram), eos);
    ctx[0] = token_id;
    bool cut = false;
    const int hist_len = static_cast<int>(ple_state_.tok_hist.size());
    for (int s = 1; s < n_gram; ++s) {
        const int idx_prev = hist_len - 1 - s;
        const int32_t t = (cut || idx_prev < 0) ? -1 : ple_state_.tok_hist[static_cast<size_t>(idx_prev)];
        cut = cut || t < 0 || t == eos;
        ctx[static_cast<size_t>(s)] = cut ? eos : t;
    }

    const int ple_in_dim = n_heads * emb_dim;
    std::vector<float> ple_emb(static_cast<size_t>(ple_in_dim), 0.0f);
    const uint64_t max_rows = ngram_embd_->ne(1);
    for (int n = 2; n <= n_gram; ++n) {
        if (cfg_.ple_multipliers.size() < static_cast<size_t>(n)) break;
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * cfg_.ple_multipliers[static_cast<size_t>(j)];
        }
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h_i = base + g;
            if (static_cast<size_t>(h_i) >= cfg_.ple_head_vocab_sizes.size() ||
                static_cast<size_t>(h_i) >= cfg_.ple_head_offsets.size()) break;
            const uint64_t vsz = std::max<uint64_t>(1, cfg_.ple_head_vocab_sizes[static_cast<size_t>(h_i)]);
            const uint64_t row = (mixed % vsz) + cfg_.ple_head_offsets[static_cast<size_t>(h_i)];
            if (row < max_rows) {
                float* dst = ple_emb.data() + static_cast<size_t>(h_i) * emb_dim;
                dequantize_row(*ngram_embd_, static_cast<int>(row), dst, emb_dim);
                if (per_layer_embd_scale_ != 1.0f) {
                    for (int j = 0; j < emb_dim; ++j) dst[j] *= per_layer_embd_scale_;
                }
            }
        }
    }

    // 2. Project key [hc_dim] and value [E]
    std::vector<BlockQ8_0_F32> pq8(static_cast<size_t>((ple_in_dim + 31) / 32));
    std::vector<BlockQ8_K> pq8k(static_cast<size_t>((ple_in_dim + 255) / 256));
    quantize_row_q8_0(ple_emb.data(), pq8.data(), ple_in_dim);
    const bool use_k = (ple_in_dim % 256 == 0);
    if (use_k) quantize_row_q8_k(ple_emb.data(), pq8k.data(), ple_in_dim);

    std::vector<float> key(static_cast<size_t>(hc_dim), 0.0f);
    std::vector<float> val(static_cast<size_t>(E), 0.0f);
    matvec(*pool_, *lw.ple_key,   ple_emb.data(), pq8.data(), use_k ? pq8k.data() : nullptr, key.data(), hc_dim, ple_in_dim);
    matvec(*pool_, *lw.ple_value, ple_emb.data(), pq8.data(), use_k ? pq8k.data() : nullptr, val.data(), E, ple_in_dim);

    // 3. Grouped RMSNorm + signed-sqrt gate per hc stream
    std::vector<float> gated(static_cast<size_t>(hc_dim), 0.0f);
    std::vector<float> q_normed(static_cast<size_t>(E));
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    for (int c = 0; c < hc; ++c) {
        float* kc = key.data() + static_cast<size_t>(c) * E;
        const float* wk = (lw.ple_norm_key.size() >= static_cast<size_t>(hc_dim))
                              ? (lw.ple_norm_key.data() + static_cast<size_t>(c) * E) : lw.ple_norm_key.data();
        const float* wq = (lw.ple_norm_query.size() >= static_cast<size_t>(hc_dim))
                              ? (lw.ple_norm_query.data() + static_cast<size_t>(c) * E) : lw.ple_norm_query.data();
        rms_norm(kc, kc, wk, E, cfg_.rms_eps, false);
        rms_norm(q_normed.data(), x_hc + static_cast<size_t>(c) * E, wq, E, cfg_.rms_eps, false);
        float s = 0.0f;
        for (int i = 0; i < E; ++i) s += kc[i] * q_normed[i];
        s *= inv_sqrt_e;
        const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
        const float gate_c = sigmoid_f32((s >= 0.0f ? 1.0f : -1.0f) * mag);
        float* gc = gated.data() + static_cast<size_t>(c) * E;
        for (int i = 0; i < E; ++i) gc[i] = val[i] * gate_c;
    }

    // 4. Grouped RMSNorm -> dilated causal depthwise 1D conv -> SiLU -> residual add
    std::vector<float> normed(static_cast<size_t>(hc_dim));
    for (int c = 0; c < hc; ++c) {
        const float* wc = (lw.ple_norm_conv.size() >= static_cast<size_t>(hc_dim))
                              ? (lw.ple_norm_conv.data() + static_cast<size_t>(c) * E) : lw.ple_norm_conv.data();
        rms_norm(normed.data() + static_cast<size_t>(c) * E,
                 gated.data() + static_cast<size_t>(c) * E, wc, E, cfg_.rms_eps, false);
    }

    const int kern = cfg_.ple_conv_kernel;
    const int dil = cfg_.ple_ngram_size;
    const int hist = ple_state_.hist;
    std::vector<float> conv_out(static_cast<size_t>(hc_dim), 0.0f);
    if (kern > 0 && static_cast<int>(lw.ple_conv1d.size()) >= kern * hc_dim) {
        for (int ch = 0; ch < hc_dim; ++ch) {
            const float* w_ch = lw.ple_conv1d.data() + static_cast<size_t>(ch) * kern;
            float acc = w_ch[kern - 1] * normed[static_cast<size_t>(ch)];
            for (int k_i = 0; k_i < kern - 1; ++k_i) {
                const int lag = (kern - 1 - k_i) * dil;
                const int slot = hist - lag;
                if (slot >= 0 && slot < hist) {
                    acc += w_ch[k_i] * ple_state_.buf[static_cast<size_t>(slot) * hc_dim + static_cast<size_t>(ch)];
                }
            }
            conv_out[static_cast<size_t>(ch)] = silu_f32(acc);
        }
    }
    // Shift PLE conv history ring buffer by 1 step
    if (hist > 0) {
        if (hist > 1) {
            std::memmove(ple_state_.buf.data(),
                         ple_state_.buf.data() + static_cast<size_t>(hc_dim),
                         static_cast<size_t>(hist - 1) * static_cast<size_t>(hc_dim) * sizeof(float));
        }
        std::memcpy(ple_state_.buf.data() + static_cast<size_t>(hist - 1) * hc_dim,
                    normed.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    }

    for (int ch = 0; ch < hc_dim; ++ch) {
        x_hc[ch] += gated[static_cast<size_t>(ch)] + conv_out[static_cast<size_t>(ch)];
    }
}

void TransformerModel::run_deltanet_layer(int layer_idx, const LayerWeights& lw, const float* x_norm, float* out) {
    const int E = cfg_.n_embd;
    std::fill(out, out + E, 0.0f);
    if (!lw.ssm_out || layer_idx < 0 || layer_idx >= static_cast<int>(deltanet_states_.size())) return;

    auto& state = deltanet_states_[static_cast<size_t>(layer_idx)];
    const int out_cols = static_cast<int>(lw.ssm_out->ne(0));
    if (out_cols <= 0) return;

    quantize_row_q8_0(x_norm, q8_buf_.data(), E);
    const bool e_q8k = (E % 256 == 0);
    if (e_q8k) quantize_row_q8_k(x_norm, q8k_buf_.data(), E);
    const BlockQ8_K* pq8k = e_q8k ? q8k_buf_.data() : nullptr;

    // Qwen4Exp Gated DeltaNet path (fused attn_qkv_gate or split attn_qkv + attn_gate)
    if (lw.wqkv_z || lw.wqkv) {
        const int num_v_heads = state.n_heads;
        const int num_k_heads = state.num_k_heads;
        const int D = state.head_dim;
        const int key_dim = num_k_heads * D;
        const int val_dim = num_v_heads * D;
        const int conv_ch = 2 * key_dim + val_dim;

        std::vector<float> qkv_mixed(static_cast<size_t>(conv_ch), 0.0f);
        std::vector<float> z_vec(static_cast<size_t>(val_dim), 0.0f);

        if (lw.wqkv_z) {
            const int total_rows = static_cast<int>(lw.wqkv_z->ne(1));
            std::vector<float> qkvz(static_cast<size_t>(total_rows), 0.0f);
            matvec(*pool_, *lw.wqkv_z, x_norm, q8_buf_.data(), pq8k, qkvz.data(), total_rows, E);
            const int n_qkv = std::min(conv_ch, total_rows - val_dim);
            if (n_qkv > 0) std::memcpy(qkv_mixed.data(), qkvz.data(), static_cast<size_t>(n_qkv) * sizeof(float));
            if (total_rows >= n_qkv + val_dim) {
                std::memcpy(z_vec.data(), qkvz.data() + n_qkv, static_cast<size_t>(val_dim) * sizeof(float));
            }
        } else {
            const int n_qkv = std::min(conv_ch, static_cast<int>(lw.wqkv->ne(1)));
            matvec(*pool_, *lw.wqkv, x_norm, q8_buf_.data(), pq8k, qkv_mixed.data(), n_qkv, E);
            if (lw.wqkv_gate) {
                matvec(*pool_, *lw.wqkv_gate, x_norm, q8_buf_.data(), pq8k, z_vec.data(), val_dim, E);
            }
        }

        // Beta & Alpha projections -> beta = sigmoid(beta), decay = exp(softplus(alpha + dt) * ssm_a)
        std::vector<float> beta(static_cast<size_t>(num_v_heads), 1.0f);
        std::vector<float> alpha(static_cast<size_t>(num_v_heads), 0.0f);
        if (lw.ssm_beta_alpha) {
            const int ba_rows = static_cast<int>(lw.ssm_beta_alpha->ne(1));
            std::vector<float> ba(static_cast<size_t>(ba_rows), 0.0f);
            matvec(*pool_, *lw.ssm_beta_alpha, x_norm, q8_buf_.data(), pq8k, ba.data(), ba_rows, E);
            for (int h = 0; h < num_v_heads && h < ba_rows; ++h) beta[static_cast<size_t>(h)] = ba[static_cast<size_t>(h)];
            for (int h = 0; h < num_v_heads && (num_v_heads + h) < ba_rows; ++h) alpha[static_cast<size_t>(h)] = ba[static_cast<size_t>(num_v_heads + h)];
        } else {
            if (lw.ssm_beta)  matvec(*pool_, *lw.ssm_beta,  x_norm, q8_buf_.data(), pq8k, beta.data(),  num_v_heads, E);
            if (lw.ssm_alpha) matvec(*pool_, *lw.ssm_alpha, x_norm, q8_buf_.data(), pq8k, alpha.data(), num_v_heads, E);
        }

        std::vector<float> decay(static_cast<size_t>(num_v_heads), 0.99f);
        for (int h = 0; h < num_v_heads; ++h) {
            beta[static_cast<size_t>(h)] = sigmoid_f32(beta[static_cast<size_t>(h)]);
            const float dt_b = (h < static_cast<int>(lw.ssm_dt_vec.size())) ? lw.ssm_dt_vec[static_cast<size_t>(h)] : 0.0f;
            const float a_val = (h < static_cast<int>(lw.ssm_a_vec.size())) ? lw.ssm_a_vec[static_cast<size_t>(h)] : -0.01f;
            const float g_log = softplus_f32(alpha[static_cast<size_t>(h)] + dt_b) * a_val;
            decay[static_cast<size_t>(h)] = std::exp(g_log);
        }

        // Causal depthwise 1D conv + SiLU
        const int ck = state.conv_kernel;
        std::vector<float> conv_out(static_cast<size_t>(conv_ch), 0.0f);
        if (ck > 1 && static_cast<int>(lw.ssm_conv1d_vec.size()) >= ck * conv_ch &&
            static_cast<int>(state.conv_state.size()) >= (ck - 1) * conv_ch) {
            const int hist_len = ck - 1;
            for (int ch = 0; ch < conv_ch; ++ch) {
                const float* w_ch = lw.ssm_conv1d_vec.data() + static_cast<size_t>(ch) * ck;
                float acc = w_ch[ck - 1] * qkv_mixed[static_cast<size_t>(ch)];
                for (int t = 0; t < hist_len; ++t) {
                    acc += w_ch[t] * state.conv_state[static_cast<size_t>(t) * conv_ch + static_cast<size_t>(ch)];
                }
                conv_out[static_cast<size_t>(ch)] = silu_f32(acc);
            }
            // Shift conv_state history
            if (hist_len > 1) {
                std::memmove(state.conv_state.data(),
                             state.conv_state.data() + static_cast<size_t>(conv_ch),
                             static_cast<size_t>(hist_len - 1) * static_cast<size_t>(conv_ch) * sizeof(float));
            }
            std::memcpy(state.conv_state.data() + static_cast<size_t>(hist_len - 1) * conv_ch,
                        qkv_mixed.data(), static_cast<size_t>(conv_ch) * sizeof(float));
        } else {
            for (int ch = 0; ch < conv_ch; ++ch) conv_out[static_cast<size_t>(ch)] = silu_f32(qkv_mixed[static_cast<size_t>(ch)]);
        }

        // L2-normalize Q and K per head, scale Q by 1/sqrt(D), and map vh -> kh = vh % num_k_heads (1:1 with ggml_gated_delta_net)
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> q_normed(static_cast<size_t>(key_dim));
        std::vector<float> k_normed(static_cast<size_t>(key_dim));
        const float* q_raw = conv_out.data();
        const float* k_raw = conv_out.data() + key_dim;
        const float* v_raw = conv_out.data() + 2 * key_dim;

        for (int kh = 0; kh < num_k_heads; ++kh) {
            const float* qh = q_raw + static_cast<size_t>(kh) * D;
            const float* khp = k_raw + static_cast<size_t>(kh) * D;
            float q_ss = 0.0f, k_ss = 0.0f;
            for (int i = 0; i < D; ++i) {
                q_ss += qh[i] * qh[i];
                k_ss += khp[i] * khp[i];
            }
            const float q_inv = q_scale / std::sqrt(q_ss + cfg_.rms_eps);
            const float k_inv = 1.0f / std::sqrt(k_ss + cfg_.rms_eps);
            float* qd = q_normed.data() + static_cast<size_t>(kh) * D;
            float* kd = k_normed.data() + static_cast<size_t>(kh) * D;
            for (int i = 0; i < D; ++i) {
                qd[i] = qh[i] * q_inv;
                kd[i] = khp[i] * k_inv;
            }
        }
        std::vector<float> q_exp(static_cast<size_t>(val_dim));
        std::vector<float> k_exp(static_cast<size_t>(val_dim));
        for (int vh = 0; vh < num_v_heads; ++vh) {
            const int kh = vh % std::max(1, num_k_heads);
            std::memcpy(q_exp.data() + static_cast<size_t>(vh) * D, q_normed.data() + static_cast<size_t>(kh) * D, static_cast<size_t>(D) * sizeof(float));
            std::memcpy(k_exp.data() + static_cast<size_t>(vh) * D, k_normed.data() + static_cast<size_t>(kh) * D, static_cast<size_t>(D) * sizeof(float));
        }

        // Recurrent DeltaNet update
        std::vector<float> ssm_y(static_cast<size_t>(std::max(val_dim, out_cols)), 0.0f);
        gated_deltanet_step(state, q_exp.data(), k_exp.data(), v_raw, decay.data(), beta.data(), ssm_y.data(), pool_.get());

        // Gated RMSNorm per head: rms_norm(y_h, ssm_norm) * sigmoid(z_h)
        for (int vh = 0; vh < num_v_heads; ++vh) {
            float* yh = ssm_y.data() + static_cast<size_t>(vh) * D;
            const float* zh = z_vec.data() + static_cast<size_t>(vh) * D;
            if (static_cast<int>(lw.ssm_norm_vec.size()) >= D) {
                rms_norm(yh, yh, lw.ssm_norm_vec.data(), D, cfg_.rms_eps, false);
            }
            for (int i = 0; i < D; ++i) {
                yh[i] *= sigmoid_f32(zh[i]);
            }
        }

        std::vector<BlockQ8_0_F32> sq8(static_cast<size_t>((out_cols + 31) / 32));
        std::vector<BlockQ8_K> sq8k(static_cast<size_t>((out_cols + 255) / 256));
        quantize_row_q8_0(ssm_y.data(), sq8.data(), out_cols);
        if ((out_cols % 256) == 0) quantize_row_q8_k(ssm_y.data(), sq8k.data(), out_cols);
        matvec(*pool_, *lw.ssm_out, ssm_y.data(), sq8.data(),
               (out_cols % 256) == 0 ? sq8k.data() : nullptr, out, E, out_cols);
        return;
    }

    // Fallback generic ssm_in -> ssm_out path
    if (!lw.ssm_in) return;
    const int in_rows = static_cast<int>(lw.ssm_in->ne(1));
    if (in_rows <= 0) return;

    std::vector<float> proj(static_cast<size_t>(in_rows), 0.0f);
    matvec(*pool_, *lw.ssm_in, x_norm, q8_buf_.data(), pq8k, proj.data(), in_rows, E);

    const int qkv_dim = state.n_heads * state.head_dim;
    const float* q_ptr = proj.data();
    const float* k_ptr = (in_rows >= 2 * qkv_dim) ? (proj.data() + qkv_dim) : q_ptr;
    const float* v_ptr = (in_rows >= 3 * qkv_dim) ? (proj.data() + 2 * qkv_dim) : k_ptr;

    std::vector<float> ssm_y(static_cast<size_t>(std::max(qkv_dim, out_cols)), 0.0f);
    gated_deltanet_step(state, q_ptr, k_ptr, v_ptr, nullptr, nullptr, ssm_y.data(), pool_.get());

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

int32_t TransformerModel::predict_qwen4_mtp_token(const float* h_hc_in, int32_t tok_id, int pos, float* h_hc_out) {
    if (!qwen4_mtp_.loaded || !tok_embd_ || !output_weight_ || !h_hc_in) return -1;
    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const int hc_dim = hc * E;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const int head_blocks = cfg_.head_dim / 32;

    if (tok_id < 0 || tok_id >= cfg_.vocab_size) tok_id = 0;
    // 1. e_norm = rms_norm(tok_embd[tok_id], enorm), h_norm = rms_norm(h_hc_in, hnorm) over full hc_dim
    std::vector<float> e_norm(static_cast<size_t>(E));
    std::vector<float> h_norm(static_cast<size_t>(hc_dim));
    dequantize_row(*tok_embd_, tok_id, e_norm.data(), E);
    if (cfg_.embd_scale != 1.0f) scale_inplace(e_norm.data(), cfg_.embd_scale, E);
    rms_norm(e_norm.data(), e_norm.data(), qwen4_mtp_.enorm.data(), E, cfg_.rms_eps, false);
    rms_norm(h_norm.data(), h_hc_in, qwen4_mtp_.hnorm.data(), hc_dim, cfg_.rms_eps, false);

    // 2. eh_proj([e_norm; h_norm_c]) -> res_hc_c for each stream c = 0..hc-1
    std::vector<float> res_hc(static_cast<size_t>(hc_dim), 0.0f);
    std::vector<float> eh_in(static_cast<size_t>(2 * E));
    std::vector<BlockQ8_0_F32> eh_q8(static_cast<size_t>((2 * E) / 32));
    const bool eh_k = uses_q8k(qwen4_mtp_.eh_proj) && ((2 * E) % 256 == 0);
    std::vector<BlockQ8_K> eh_q8k(eh_k ? static_cast<size_t>((2 * E) / 256) : 0);
    std::memcpy(eh_in.data(), e_norm.data(), static_cast<size_t>(E) * sizeof(float));
    for (int c = 0; c < hc; ++c) {
        std::memcpy(eh_in.data() + E, h_norm.data() + static_cast<size_t>(c) * E, static_cast<size_t>(E) * sizeof(float));
        quantize_row_q8_0(eh_in.data(), eh_q8.data(), 2 * E);
        if (eh_k) quantize_row_q8_k(eh_in.data(), eh_q8k.data(), 2 * E);
        matvec(*pool_, *qwen4_mtp_.eh_proj, eh_in.data(), eh_q8.data(),
               eh_k ? eh_q8k.data() : nullptr,
               res_hc.data() + static_cast<size_t>(c) * E, E, 2 * E);
    }

    const auto& mlw = qwen4_mtp_.layer;
    std::vector<float> hc_inject(static_cast<size_t>(hc), 0.0f);

    // 3. HC Mix (Attn) -> Full gated-Q attention (with its own compact KV cache) -> HC Combine
    run_hc_mix(res_hc.data(), mlw.hc_attn_norm, mlw.hc_attn_down, mlw.hc_attn_up,
               mlw.hc_attn_inject, mlw.hc_attn_down_inject, xb_.data(), hc_inject.data());

    const bool qkv_k = (uses_q8k(mlw.wq) || uses_q8k(mlw.wk) || uses_q8k(mlw.wv)) && (E % 256 == 0);
    if (qkv_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), E);
    quantize_row_q8_0(xb_.data(), q8_buf_.data(), E);
    const BlockQ8_K* pq8k = qkv_k ? q8k_buf_.data() : nullptr;

    if (mlw.has_gated_q) {
        std::vector<float> q_full(static_cast<size_t>(2 * q_dim), 0.0f);
        matvec(*pool_, *mlw.wq, xb_.data(), q8_buf_.data(), pq8k, q_full.data(), 2 * q_dim, E);
        for (int h = 0; h < cfg_.n_heads; ++h) {
            const float* src = q_full.data() + static_cast<size_t>(h) * (2 * cfg_.head_dim);
            std::memcpy(q_.data() + static_cast<size_t>(h) * cfg_.head_dim, src, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
            std::memcpy(q_gate_.data() + static_cast<size_t>(h) * cfg_.head_dim, src + cfg_.head_dim, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
        }
    } else {
        matvec(*pool_, *mlw.wq, xb_.data(), q8_buf_.data(), pq8k, q_.data(), q_dim, E);
    }
    matvec(*pool_, *mlw.wk, xb_.data(), q8_buf_.data(), pq8k, k_.data(), kv_dim_, E);
    matvec(*pool_, *mlw.wv, xb_.data(), q8_buf_.data(), pq8k, v_.data(), kv_dim_, E);

    compute_rope_cs(rope_cos_.data(), rope_sin_.data(), rope_inv_global_.data(), cfg_.n_rot / 2, static_cast<float>(pos));
    for (int h = 0; h < cfg_.n_heads; ++h) {
        float* qh = q_.data() + h * cfg_.head_dim;
        if (!mlw.q_norm.empty()) rms_norm(qh, qh, mlw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, false);
        apply_rope_neox_cs(qh, rope_cos_.data(), rope_sin_.data(), cfg_.n_rot);
    }
    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
        float* kh = k_.data() + h * cfg_.head_dim;
        if (!mlw.k_norm.empty()) rms_norm(kh, kh, mlw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, false);
        apply_rope_neox_cs(kh, rope_cos_.data(), rope_sin_.data(), cfg_.n_rot);
    }

    if (pos + 1 > qwen4_mtp_.kv_cap) {
        const int next_cap = std::min(cfg_.max_ctx, std::max(256, ((pos + 256) / 256) * 256));
        const size_t need = static_cast<size_t>(next_cap) * static_cast<size_t>(kv_blocks_per_pos_);
        qwen4_mtp_.k_cache.resize(need);
        qwen4_mtp_.v_cache.resize(need);
        qwen4_mtp_.kv_cap = next_cap;
    }
    quantize_row_q8_0(k_.data(), qwen4_mtp_.k_cache.data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);
    quantize_row_q8_0(v_.data(), qwen4_mtp_.v_cache.data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);

    // Attend over recent MTP KV window (up to 64 recent draft steps; self-attention at pos is always valid)
    const int t_start = std::max(0, pos - 63);
    const int t_len = pos - t_start + 1;
    pool_->parallel_for(cfg_.n_kv_heads, [&](int kv0, int kv1) {
        for (int kvh = kv0; kvh < kv1; ++kvh) {
            const int h_base = kvh * gqa_ratio;
            for (int t = t_start; t <= pos; ++t) {
                const BlockQ8_0_F32* kt = qwen4_mtp_.k_cache.data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                for (int g = 0; g < gqa_ratio; ++g) {
                    const int h = h_base + g;
                    att_[static_cast<size_t>(h) * cfg_.max_ctx + (t - t_start)] =
                        dot_f32_q8_0_blocks(q_.data() + h * cfg_.head_dim, kt, head_blocks) * attn_scale;
                }
            }
            for (int g = 0; g < gqa_ratio; ++g) {
                const int h = h_base + g;
                softmax_inplace(att_.data() + static_cast<size_t>(h) * cfg_.max_ctx, t_len);
                std::memset(xb_.data() + h * cfg_.head_dim, 0, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
            }
            for (int t = t_start; t <= pos; ++t) {
                const BlockQ8_0_F32* vt = qwen4_mtp_.v_cache.data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                for (int g = 0; g < gqa_ratio; ++g) {
                    const int h = h_base + g;
                    mad_f32_q8_0_blocks(xb_.data() + h * cfg_.head_dim,
                                        att_[static_cast<size_t>(h) * cfg_.max_ctx + (t - t_start)], vt, head_blocks);
                }
            }
        }
    });
    if (mlw.has_gated_q) {
        for (int i = 0; i < q_dim; ++i) xb_[static_cast<size_t>(i)] *= sigmoid_f32(q_gate_[static_cast<size_t>(i)]);
    }
    const bool wo_k = uses_q8k(mlw.wo) && (q_dim % 256 == 0);
    if (wo_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), q_dim);
    quantize_row_q8_0(xb_.data(), q8_buf_.data(), q_dim);
    matvec(*pool_, *mlw.wo, xb_.data(), q8_buf_.data(), wo_k ? q8k_buf_.data() : nullptr, xb2_.data(), E, q_dim);
    run_hc_combine(res_hc.data(), xb2_.data(), hc_inject.data());

    // 4. HC Mix (FFN) -> MoE FFN (Layer 40) -> HC Combine
    run_hc_mix(res_hc.data(), mlw.hc_ffn_norm, mlw.hc_ffn_down, mlw.hc_ffn_up,
               mlw.hc_ffn_inject, mlw.hc_ffn_down_inject, xb_.data(), hc_inject.data());
    run_moe_ffn(qwen4_mtp_.layer_idx, mlw, xb_.data(), xb2_.data());
    run_hc_combine(res_hc.data(), xb2_.data(), hc_inject.data());
    if (h_hc_out) {
        std::memcpy(h_hc_out, res_hc.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    }

    // 5. MTP HC Head -> LM Head -> greedy argmax draft token
    run_hc_mix(res_hc.data(), qwen4_mtp_.hc_head_norm, qwen4_mtp_.hc_head_down, qwen4_mtp_.hc_head_up,
               nullptr, nullptr, xb_.data(), nullptr);
    std::vector<float> mtp_logits(static_cast<size_t>(cfg_.vocab_size), 0.0f);
    if (!(cl_.has_tensor(output_weight_) && cl_.matvec(output_weight_, xb_.data(), mtp_logits.data(), cfg_.vocab_size, E))) {
        const bool out_k = uses_q8k(output_weight_) && (E % 256 == 0);
        if (out_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), E);
        else quantize_row_q8_0(xb_.data(), q8_buf_.data(), E);
        matvec(*pool_, *output_weight_, xb_.data(),
               out_k ? nullptr : q8_buf_.data(),
               out_k ? q8k_buf_.data() : nullptr,
               mtp_logits.data(), cfg_.vocab_size, E);
    }
    int32_t best_id = 0;
    float best_val = mtp_logits[0];
    for (int32_t i = 1; i < cfg_.vocab_size; ++i) {
        if (mtp_logits[i] > best_val) { best_val = mtp_logits[i]; best_id = i; }
    }
    return best_id;
}

void TransformerModel::prefetch_layer_dense(int layer_idx) const {
    if (!streaming_moe_ || layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return;
    const auto& lw = layers_[static_cast<size_t>(layer_idx)];
    gguf_.warmup_tensor(lw.wqkv_z);
    gguf_.warmup_tensor(lw.wqkv);
    gguf_.warmup_tensor(lw.wqkv_gate);
    gguf_.warmup_tensor(lw.ssm_beta_alpha);
    gguf_.warmup_tensor(lw.ssm_out);
    gguf_.warmup_tensor(lw.wq);
    gguf_.warmup_tensor(lw.wk);
    gguf_.warmup_tensor(lw.wv);
    gguf_.warmup_tensor(lw.wo);
    gguf_.warmup_tensor(lw.ffn_gate_inp);
    gguf_.warmup_tensor(lw.ffn_gate_shexp);
    gguf_.warmup_tensor(lw.ffn_up_shexp);
    gguf_.warmup_tensor(lw.ffn_down_shexp);
}

void TransformerModel::run_moe_ffn(int layer_idx, const LayerWeights& lw, const float* x_norm, float* out) {
    const int E = cfg_.n_embd;
    const int n_exp = cfg_.n_expert;
    const int max_k = cfg_.active_moe_top_k();
    const bool fused_gu = (lw.ffn_gate_up_exps != nullptr);
    const int n_ff_e = (cfg_.n_ff_exp > 0) ? cfg_.n_ff_exp
                     : (fused_gu ? static_cast<int>(lw.ffn_gate_up_exps->ne(1) / 2)
                                 : (lw.ffn_gate_exps && lw.ffn_gate_exps->ne(1) > 0
                                        ? static_cast<int>(lw.ffn_gate_exps->ne(1))
                                        : cfg_.n_ff));

    std::fill(out, out + E, 0.0f);
    if (!lw.ffn_gate_inp || !lw.ffn_down_exps || n_exp <= 0 ||
        (!fused_gu && (!lw.ffn_gate_exps || !lw.ffn_up_exps))) return;

    // 1. Quantize x_norm once for router + all active experts + shared expert
    quantize_row_q8_0(x_norm, q8_buf_.data(), E);
    const bool e_q8k = (E % 256 == 0);
    if (e_q8k) quantize_row_q8_k(x_norm, q8k_buf_.data(), E);
    const BlockQ8_K* pq8k = e_q8k ? q8k_buf_.data() : nullptr;

    // 2. Router logits -> softmax -> top-K selection
    thread_local std::vector<float> router_logits;
    thread_local std::vector<int> idx;
    router_logits.resize(static_cast<size_t>(n_exp));
    idx.resize(static_cast<size_t>(n_exp));
    matvec(*pool_, *lw.ffn_gate_inp, x_norm, q8_buf_.data(), pq8k, router_logits.data(), n_exp, E);
    softmax_inplace(router_logits.data(), n_exp);

    for (int i = 0; i < n_exp; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + max_k, idx.end(),
                      [&](int a, int b) { return router_logits[a] > router_logits[b]; });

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

    // Hard Cold-Flash Budget + mincore() Resident-Aware Routing (for flash-streaming MoE):
    //  - Keep ANY top-K expert ALREADY hot in RAM (0 ms flash I/O!).
    //  - Cap cold UFS flash reads at max_cold (default 2, configurable via AGY_MOE_MAX_COLD)
    //    so flash I/O drops from 573 MB/tok (8 experts) -> <= 143 MB/tok (<= 2 cold experts)
    //    while Qwen4's always-active shared expert + RAM-hot experts preserve quality!
    static const int env_max_cold = []() {
        if (const char* s = std::getenv("AGY_MOE_MAX_COLD")) {
            int v = std::atoi(s);
            if (v >= 1 && v <= 16) return v;
        }
        return 2;
    }();
    int top_k = max_k;
    bool is_hot[32] = {};
    if (streaming_moe_ && !expert_cache_.enabled() && max_k >= 2 && max_k <= 32) {
        const int max_cold = ram_only_moe_ ? 0 : std::min(max_k, env_max_cold);
        int kept[32];
        bool kept_hot[32];
        int n_kept = 0;
        int cold_kept = 0;
        for (int k = 0; k < max_k; ++k) {
            const int e = idx[k];
            const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
            bool hot = gguf_.is_range_resident(de.offset, de.nbytes);
            if (hot) {
                if (fused_gu) {
                    const TensorView gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
                    hot = gguf_.is_range_resident(gue.offset, gue.nbytes);
                } else {
                    const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
                    const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
                    hot = gguf_.is_range_resident(ge.offset, ge.nbytes) &&
                          gguf_.is_range_resident(ue.offset, ue.nbytes);
                }
            }
            if (hot || cold_kept < max_cold) {
                kept[n_kept] = e;
                kept_hot[n_kept] = hot;
                ++n_kept;
                if (!ram_only_moe_) {
                    if (hot) ++moe_stat_hot_;
                }
                if (!hot) ++cold_kept;
            } else if (!ram_only_moe_) {
                ++moe_stat_pruned_;
            }
        }
        if (!ram_only_moe_) {
            moe_stat_total_ += static_cast<uint64_t>(max_k);
            moe_stat_ran_ += static_cast<uint64_t>(n_kept);
        }
        top_k = n_kept;
        for (int k = 0; k < top_k; ++k) {
            idx[k] = kept[k];
            is_hot[k] = kept_hot[k];
        }
    } else if (streaming_moe_ && !ram_only_moe_ && max_k <= 32) {
        moe_stat_total_ += static_cast<uint64_t>(max_k);
        moe_stat_ran_ += static_cast<uint64_t>(max_k);
    }

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) w_sum += router_logits[idx[k]];
    const float inv_w = ((w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(std::max(1, top_k)))) * cfg_.expert_weights_scale;

    // Reusable scratchpads (zero heap alloc/free per layer!)
    thread_local std::vector<float> eg, eu, egu, ed;
    thread_local std::vector<BlockQ8_0_F32> eq8;
    thread_local std::vector<BlockQ8_K> eq8k;
    if (fused_gu) {
        egu.resize(static_cast<size_t>(2 * n_ff_e));
    } else {
        eg.resize(static_cast<size_t>(n_ff_e));
        eu.resize(static_cast<size_t>(n_ff_e));
    }
    ed.resize(static_cast<size_t>(E));
    eq8.resize(static_cast<size_t>((n_ff_e + 31) / 32));
    eq8k.resize(static_cast<size_t>((n_ff_e + 255) / 256));

    const bool ff_q8k = (n_ff_e % 256) == 0;

    auto run_expert_compute = [&](const TensorView& gue, const TensorView& ge, const TensorView& ue,
                                  const TensorView& de, float wt) {
        float* act_ptr = nullptr;
        if (fused_gu) {
            matvec(*pool_, gue, x_norm, q8_buf_.data(), pq8k, egu.data(), 2 * n_ff_e, E);
            act_ptr = egu.data();
            if (cfg_.use_geglu) geglu_mul(act_ptr, act_ptr + n_ff_e, n_ff_e);
            else silu_mul(act_ptr, act_ptr + n_ff_e, n_ff_e);
        } else {
            matvec_dual(*pool_, ge, ue, x_norm, q8_buf_.data(), pq8k, eg.data(), eu.data(), n_ff_e, n_ff_e, E);
            act_ptr = eg.data();
            if (cfg_.use_geglu) geglu_mul(act_ptr, eu.data(), n_ff_e);
            else silu_mul(act_ptr, eu.data(), n_ff_e);
        }
        quantize_row_q8_0(act_ptr, eq8.data(), n_ff_e);
        if (ff_q8k) quantize_row_q8_k(act_ptr, eq8k.data(), n_ff_e);
        matvec(*pool_, de, act_ptr, eq8.data(), ff_q8k ? eq8k.data() : nullptr, ed.data(), E, n_ff_e);
        for (int i = 0; i < E; ++i) out[i] += wt * ed[i];
    };

    auto run_shared_expert = [&]() {
        if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp) {
            const int n_ff_sh = (cfg_.n_ff_shexp > 0) ? cfg_.n_ff_shexp
                              : static_cast<int>(lw.ffn_gate_shexp->ne(1));
            if (n_ff_sh > 0) {
                thread_local std::vector<float> sg, su;
                thread_local std::vector<BlockQ8_0_F32> sq8;
                thread_local std::vector<BlockQ8_K> sq8k;
                sg.resize(static_cast<size_t>(n_ff_sh));
                su.resize(static_cast<size_t>(n_ff_sh));
                sq8.resize(static_cast<size_t>((n_ff_sh + 31) / 32));
                sq8k.resize(static_cast<size_t>((n_ff_sh + 255) / 256));
                matvec_dual(*pool_, *lw.ffn_gate_shexp, *lw.ffn_up_shexp, x_norm, q8_buf_.data(), pq8k,
                            sg.data(), su.data(), n_ff_sh, n_ff_sh, E);
                if (cfg_.use_geglu) geglu_mul(sg.data(), su.data(), n_ff_sh);
                else silu_mul(sg.data(), su.data(), n_ff_sh);
                quantize_row_q8_0(sg.data(), sq8.data(), n_ff_sh);
                const bool sh_q8k = (n_ff_sh % 256) == 0;
                if (sh_q8k) quantize_row_q8_k(sg.data(), sq8k.data(), n_ff_sh);
                matvec(*pool_, *lw.ffn_down_shexp, sg.data(), sq8.data(), sh_q8k ? sq8k.data() : nullptr, ed.data(), E, n_ff_sh);
                float sh_scale = 1.0f;
                if (lw.ffn_gate_inp_shexp) {
                    float sg_logit = 0.0f;
                    matvec(*pool_, *lw.ffn_gate_inp_shexp, x_norm, q8_buf_.data(), pq8k, &sg_logit, 1, E);
                    sh_scale = sigmoid_f32(sg_logit);
                }
                for (int i = 0; i < E; ++i) out[i] += sh_scale * ed[i];
            }
        }
    };

    // 3. Optional heap-cache async path (when AGY_EXPERT_CACHE_MB is explicitly enabled)
    if (expert_cache_.enabled() && moe_io_.active() && top_k <= MoEIoPool::kMaxJobs) {
        std::sort(idx.begin(), idx.begin() + top_k);
        expert_cache_.next_gen();
        struct PlanItem {
            int e = 0;
            float wt = 0.0f;
            int slot = -1;
            int io_job = -1;
            TensorView gue{}, ge{}, ue{}, de{};
        };
        PlanItem plan[MoEIoPool::kMaxJobs];
        int n_miss = 0;
        for (int k = 0; k < top_k; ++k) {
            auto& it = plan[k];
            it.e = idx[k];
            it.wt = router_logits[it.e] * inv_w;
            it.de = slice_expert(lw.ffn_down_exps, it.e, n_exp);
            size_t b0 = 0, b1 = 0, b2 = 0;
            if (fused_gu) {
                it.gue = slice_expert(lw.ffn_gate_up_exps, it.e, n_exp);
                b0 = it.gue.nbytes; b1 = it.de.nbytes; b2 = 0;
            } else {
                it.ge = slice_expert(lw.ffn_gate_exps, it.e, n_exp);
                it.ue = slice_expert(lw.ffn_up_exps, it.e, n_exp);
                b0 = it.ge.nbytes; b1 = it.ue.nbytes; b2 = it.de.nbytes;
            }
            bool hit = false;
            it.slot = expert_cache_.reserve_slot(layer_idx, it.e, b0, b1, b2, hit);
            if (!hit && it.slot >= 0) {
                const int j = n_miss++;
                it.io_job = j;
                auto& job = moe_io_.jobs[j];
                job.gguf = &gguf_;
                job.dst = expert_cache_.slots[it.slot].buf.data();
                job.b0 = b0; job.b1 = b1; job.b2 = b2;
                if (fused_gu) {
                    job.off0 = it.gue.offset; job.off1 = it.de.offset; job.off2 = 0;
                } else {
                    job.off0 = it.ge.offset;  job.off1 = it.ue.offset; job.off2 = it.de.offset;
                }
                job.state.store(0, std::memory_order_relaxed);
            }
        }
        if (n_miss > 0) moe_io_.launch_wave(n_miss);
        run_shared_expert();
        for (int k = 0; k < top_k; ++k) {
            auto& it = plan[k];
            if (it.io_job >= 0) continue;
            if (it.slot >= 0) expert_cache_.bind_slot(it.slot, fused_gu, &it.gue, &it.ge, &it.ue, &it.de);
            run_expert_compute(it.gue, it.ge, it.ue, it.de, it.wt);
        }
        for (int k = 0; k < top_k; ++k) {
            auto& it = plan[k];
            if (it.io_job < 0) continue;
            const int st = moe_io_.wait_job(it.io_job);
            if (st > 0) expert_cache_.bind_slot(it.slot, fused_gu, &it.gue, &it.ge, &it.ue, &it.de);
            else expert_cache_.invalidate_slot(it.slot);
            run_expert_compute(it.gue, it.ge, it.ue, it.de, it.wt);
        }
        return;
    }

    // Zero-copy mmap Ready-First + Async Parallel QD=4 path:
    //  1. Dispatch all cold expert slices (gate_up + down as separate jobs!) to the 4-thread
    //     MoEIoPool so UFS 3.1 fetches them in parallel at QD=4 WITHOUT blocking the main thread!
    //  2. Main thread immediately computes shared expert + all RAM-resident (mincore) experts.
    //  3. Wait on each cold expert's warmup jobs and execute with zero memcpy!
    int cold_exps[32];
    int n_cold = 0;
    int hot_exps[32];
    int n_hot = 0;
    for (int k = 0; k < top_k; ++k) {
        if (is_hot[k]) hot_exps[n_hot++] = idx[k];
        else cold_exps[n_cold++] = idx[k];
    }
    std::sort(cold_exps, cold_exps + n_cold);
    int cold_j0[32], cold_j1[32];
    bool used_async_io = false;
    if (n_cold > 0 && moe_io_.active() && (n_cold * 3 <= MoEIoPool::kMaxJobs)) {
        int n_io = 0;
        auto push_warmup_job = [&](uint64_t off, size_t nbytes) {
            auto& job = moe_io_.jobs[n_io++];
            job.gguf = &gguf_;
            job.dst = nullptr;
            job.off0 = off;
            job.b0 = nbytes;
            job.b1 = 0;
            job.b2 = 0;
            job.state.store(0, std::memory_order_relaxed);
        };
        for (int k = 0; k < n_cold; ++k) {
            const int e = cold_exps[k];
            cold_j0[k] = n_io;
            if (fused_gu) {
                const TensorView gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
                push_warmup_job(gue.offset, gue.nbytes);
            } else {
                const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
                const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
                push_warmup_job(ge.offset, ge.nbytes);
                push_warmup_job(ue.offset, ue.nbytes);
            }
            const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
            push_warmup_job(de.offset, de.nbytes);
            cold_j1[k] = n_io;
        }
        moe_io_.launch_wave(n_io);
        used_async_io = true;
    } else {
        for (int k = 0; k < n_cold; ++k) {
            const int e = cold_exps[k];
            if (fused_gu) {
                const TensorView gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
                gguf_.warmup_data_range(gue.offset, gue.nbytes);
            } else {
                const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
                const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
                gguf_.warmup_data_range(ge.offset, ge.nbytes);
                gguf_.warmup_data_range(ue.offset, ue.nbytes);
            }
            const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
            gguf_.warmup_data_range(de.offset, de.nbytes);
        }
    }
    run_shared_expert();
    auto exec_one = [&](int e) {
        const float wt = router_logits[e] * inv_w;
        TensorView gue{}, ge{}, ue{};
        TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
        if (fused_gu) {
            gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
        } else {
            ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
            ue = slice_expert(lw.ffn_up_exps, e, n_exp);
        }
        run_expert_compute(gue, ge, ue, de, wt);
    };
    for (int k = 0; k < n_hot; ++k) exec_one(hot_exps[k]);
    for (int k = 0; k < n_cold; ++k) {
        if (used_async_io) {
            for (int j = cold_j0[k]; j < cold_j1[k]; ++j) moe_io_.wait_job(j);
        }
        exec_one(cold_exps[k]);
    }
}

void TransformerModel::forward_token(int32_t token_id, int pos, bool compute_logits) {
    ensure_kv_capacity(pos + 1);
    if (token_id < 0 || token_id >= cfg_.vocab_size) token_id = 0;
    dequantize_row(*tok_embd_, token_id, x_.data(), cfg_.n_embd);
    if (!cfg_.is_qwen4 && ngram_embd_ && ngram_embd_->ne(0) == static_cast<uint64_t>(cfg_.n_embd) &&
        static_cast<uint64_t>(token_id) < ngram_embd_->ne(1)) {
        // Standalone on-disk N-Gram table (non-PLE): zero-copy mmap single-row lookup
        dequantize_row(*ngram_embd_, token_id, xb_.data(), cfg_.n_embd);
        add_inplace(x_.data(), xb_.data(), cfg_.n_embd);
    }
    if (cfg_.embd_scale != 1.0f) {
        scale_inplace(x_.data(), cfg_.embd_scale, cfg_.n_embd);
    }

    const bool use_hc = (cfg_.is_qwen4 && cfg_.hc_mult > 1);
    if (use_hc) {
        for (int c = 0; c < cfg_.hc_mult; ++c) {
            std::memcpy(x_hc_.data() + static_cast<size_t>(c) * cfg_.n_embd,
                        x_.data(), static_cast<size_t>(cfg_.n_embd) * sizeof(float));
        }
    }
    std::vector<float> hc_inject(static_cast<size_t>(cfg_.hc_mult), 0.0f);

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

        // 0. Optional Qwen4 PLE (Per-Layer N-Gram Hash Embedding) before attention mix
        if (use_hc && l == cfg_.ple_layer) {
            run_ple_layer(l, token_id, x_hc_.data());
        }

        // 1. Pre-attention norm / HC mix -> Gated DeltaNet OR full QKV attention
        if (use_hc) {
            run_hc_mix(x_hc_.data(), lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                       lw.hc_attn_inject, lw.hc_attn_down_inject, xb_.data(), hc_inject.data());
        } else {
            rms_norm(xb_.data(), x_.data(), lw.attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        if (lw.is_deltanet) {
            run_deltanet_layer(l, lw, xb_.data(), xb2_.data());
        } else {
        if (lw.has_gated_q) {
            // Qwen4 full-attention packs [Q_h, gate_h] per head in lw.wq ([n_embd, 2 * q_dim])
            const bool need_k = (uses_q8k(lw.wq) || uses_q8k(lw.wk) || uses_q8k(lw.wv)) && (cfg_.n_embd % 256 == 0);
            if (need_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), cfg_.n_embd);
            quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
            const BlockQ8_0_F32* pq8 = q8_buf_.data();
            const BlockQ8_K* pq8k = need_k ? q8k_buf_.data() : nullptr;
            std::vector<float> q_full(static_cast<size_t>(2 * q_dim), 0.0f);
            matvec(*pool_, *lw.wq, xb_.data(), pq8, pq8k, q_full.data(), 2 * q_dim, cfg_.n_embd);
            matvec(*pool_, *lw.wk, xb_.data(), pq8, pq8k, k_.data(), kv_dim_, cfg_.n_embd);
            matvec(*pool_, *lw.wv, xb_.data(), pq8, pq8k, v_.data(), kv_dim_, cfg_.n_embd);
            for (int h = 0; h < cfg_.n_heads; ++h) {
                const float* src = q_full.data() + static_cast<size_t>(h) * (2 * cfg_.head_dim);
                std::memcpy(q_.data() + static_cast<size_t>(h) * cfg_.head_dim, src, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                std::memcpy(q_gate_.data() + static_cast<size_t>(h) * cfg_.head_dim, src + cfg_.head_dim, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
            }
        } else if (!cl_.matvec_qkv(lw.wq, lw.wk, lw.wv, xb_.data(),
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

        // 2. Per-head Q/K RMSNorm (Qwen3/4 & Gemma-3) + shared precomputed RoPE (supports partial RoPE n_rot < head_dim)
        const float rope_pos = (cfg_.is_gemma3 && is_global && cfg_.rope_global_scale > 1.0f)
                               ? (static_cast<float>(pos) / cfg_.rope_global_scale)
                               : static_cast<float>(pos);
        compute_rope_cs(rope_cos_.data(), rope_sin_.data(), inv_freq, cfg_.n_rot / 2, rope_pos);
        for (int h = 0; h < cfg_.n_heads; ++h) {
            float* qh = q_.data() + h * cfg_.head_dim;
            if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox_cs(qh, rope_cos_.data(), rope_sin_.data(), cfg_.n_rot);
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            float* kh = k_.data() + h * cfg_.head_dim;
            if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox_cs(kh, rope_cos_.data(), rope_sin_.data(), cfg_.n_rot);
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

        // Apply Qwen4 per-head sigmoid output gate before wo
        if (lw.has_gated_q) {
            for (int i = 0; i < q_dim; ++i) {
                xb_[static_cast<size_t>(i)] *= sigmoid_f32(q_gate_[static_cast<size_t>(i)]);
            }
        }

        // 5. Output projection + optional Gemma-3 post-attention norm + residual
        if (!cl_.has_tensor(lw.wo)) {
            if (uses_q8k(lw.wo) && (q_dim % 256 == 0)) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), q_dim);
            else quantize_row_q8_0(xb_.data(), q8_buf_.data(), q_dim);
        }
        linear(*lw.wo, xb_.data(), q8_buf_.data(), (q_dim % 256 == 0) ? q8k_buf_.data() : nullptr, xb2_.data(), cfg_.n_embd, q_dim);
        }
        if (use_hc) {
            run_hc_combine(x_hc_.data(), xb2_.data(), hc_inject.data());
        } else {
            if (!lw.post_attn_norm.empty()) {
                rms_norm(xb2_.data(), xb2_.data(), lw.post_attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
            }
            add_inplace(x_.data(), xb2_.data(), cfg_.n_embd);
        }

        // 6. FFN: MoE routed experts (when present) OR dense SwiGLU/GeGLU
        if (use_hc) {
            run_hc_mix(x_hc_.data(), lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                       lw.hc_ffn_inject, lw.hc_ffn_down_inject, xb_.data(), hc_inject.data());
        } else {
            rms_norm(xb_.data(), x_.data(), lw.ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        if (lw.ffn_gate_inp != nullptr) {
            prefetch_layer_dense(l + 1);
            run_moe_ffn(l, lw, xb_.data(), xb2_.data());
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
        if (use_hc) {
            run_hc_combine(x_hc_.data(), xb2_.data(), hc_inject.data());
        } else {
            if (!lw.post_ffn_norm.empty()) {
                rms_norm(xb2_.data(), xb2_.data(), lw.post_ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
            }
            add_inplace(x_.data(), xb2_.data(), cfg_.n_embd);
        }
        if (do_time) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            if (cl_.has_tensor(lw.w_up) || cl_.has_tensor(lw.wq)) gpu_ms += ms;
            else cpu_ms += ms;
        }
        if ((l & 1) == 1) maybe_trim_layer_cache(l);
    }

    if (use_hc && qwen4_mtp_.loaded) {
        qwen4_last_hc_ = x_hc_;
    }

    if (compute_logits) {
        auto th0 = do_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (use_hc) {
            run_hc_mix(x_hc_.data(), hc_head_norm_, hc_head_down_, hc_head_up_,
                       nullptr, nullptr, xb_.data(), nullptr);
        } else {
            rms_norm(xb_.data(), x_.data(), output_norm_.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        if (!(cl_.has_tensor(output_weight_) && cl_.matvec(output_weight_, xb_.data(), logits_.data(), cfg_.vocab_size, cfg_.n_embd))) {
            const bool out_k = uses_q8k(output_weight_) && (cfg_.n_embd % 256 == 0);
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

void TransformerModel::run_hc_mix_batch(const float* X_hc, const std::vector<float>& w_norm,
                                        const TensorView* w_down, const TensorView* w_up,
                                        const TensorView* w_inject, const TensorView* w_down_inject,
                                        float* Out_mixed, float* Out_inject, int B) {
    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const int hc_dim = hc * E;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    std::vector<float> Xn(static_cast<size_t>(B) * hc_dim);
    const bool need_k = ((w_down_inject && uses_q8k(w_down_inject)) ||
                         (w_down && uses_q8k(w_down)) ||
                         (w_inject && uses_q8k(w_inject))) && (hc_dim % 256 == 0);
    const int q8_s = hc_dim / 32;
    const int q8k_s = hc_dim / 256;
    std::vector<BlockQ8_0_F32> Xq8(static_cast<size_t>(B) * q8_s);
    std::vector<BlockQ8_K> Xq8k(need_k ? static_cast<size_t>(B) * q8k_s : 0);

    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const float* src_b = X_hc + static_cast<size_t>(b) * hc_dim;
            float* dst_b = Xn.data() + static_cast<size_t>(b) * hc_dim;
            for (int c = 0; c < hc; ++c) {
                const float* wn = (w_norm.size() >= static_cast<size_t>(hc_dim))
                                      ? (w_norm.data() + static_cast<size_t>(c) * E)
                                      : w_norm.data();
                rms_norm(dst_b + static_cast<size_t>(c) * E, src_b + static_cast<size_t>(c) * E, wn, E, cfg_.rms_eps, false);
            }
            quantize_row_q8_0(dst_b, Xq8.data() + static_cast<size_t>(b) * q8_s, hc_dim);
            if (need_k) quantize_row_q8_k(dst_b, Xq8k.data() + static_cast<size_t>(b) * q8k_s, hc_dim);
        }
    });
    const BlockQ8_K* pq8k = need_k ? Xq8k.data() : nullptr;

    int n_lo = 0;
    std::vector<float> Lo;
    if (w_down_inject) {
        const int total_rows = static_cast<int>(w_down_inject->ne(1));
        n_lo = std::max(1, total_rows - hc);
        std::vector<float> LoInj(static_cast<size_t>(B) * total_rows, 0.0f);
        matmul_batch(*pool_, *w_down_inject, Xn.data(), Xq8.data(), pq8k, LoInj.data(), B, total_rows, hc_dim);
        Lo.resize(static_cast<size_t>(B) * n_lo);
        for (int b = 0; b < B; ++b) {
            const float* src = LoInj.data() + static_cast<size_t>(b) * total_rows;
            float* lo_b = Lo.data() + static_cast<size_t>(b) * n_lo;
            for (int i = 0; i < n_lo; ++i) lo_b[i] = silu_f32(src[i] * inv_hc);
            if (Out_inject) {
                float* inj_b = Out_inject + static_cast<size_t>(b) * hc;
                for (int c = 0; c < hc && (n_lo + c) < total_rows; ++c) inj_b[c] = src[n_lo + c] * inv_hc;
            }
        }
    } else if (w_down) {
        n_lo = static_cast<int>(w_down->ne(1));
        Lo.assign(static_cast<size_t>(B) * n_lo, 0.0f);
        matmul_batch(*pool_, *w_down, Xn.data(), Xq8.data(), pq8k, Lo.data(), B, n_lo, hc_dim);
        for (float& v : Lo) v = silu_f32(v * inv_hc);
        if (w_inject && Out_inject) {
            matmul_batch(*pool_, *w_inject, Xn.data(), Xq8.data(), pq8k, Out_inject, B, hc, hc_dim);
            for (int i = 0; i < B * hc; ++i) Out_inject[i] *= inv_hc;
        }
    }

    std::vector<float> Gate(static_cast<size_t>(B) * hc_dim, 0.0f);
    if (w_up && n_lo > 0) {
        const int lq8_s = (n_lo + 31) / 32;
        const bool up_k = uses_q8k(w_up) && (n_lo % 256 == 0);
        const int lq8k_s = up_k ? (n_lo / 256) : 1;
        std::vector<BlockQ8_0_F32> Lq8(static_cast<size_t>(B) * lq8_s);
        std::vector<BlockQ8_K> Lq8k(up_k ? static_cast<size_t>(B) * lq8k_s : 0);
        for (int b = 0; b < B; ++b) {
            const float* lo_b = Lo.data() + static_cast<size_t>(b) * n_lo;
            quantize_row_q8_0(lo_b, Lq8.data() + static_cast<size_t>(b) * lq8_s, n_lo);
            if (up_k) quantize_row_q8_k(lo_b, Lq8k.data() + static_cast<size_t>(b) * lq8k_s, n_lo);
        }
        matmul_batch(*pool_, *w_up, Lo.data(), Lq8.data(), up_k ? Lq8k.data() : nullptr, Gate.data(), B, hc_dim, n_lo);
    }

    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            float* out_b = Out_mixed + static_cast<size_t>(b) * E;
            std::memset(out_b, 0, static_cast<size_t>(E) * sizeof(float));
            const float* xn_b = Xn.data() + static_cast<size_t>(b) * hc_dim;
            const float* g_b  = Gate.data() + static_cast<size_t>(b) * hc_dim;
            for (int c = 0; c < hc; ++c) {
                const float* xnc = xn_b + static_cast<size_t>(c) * E;
                const float* gc  = g_b  + static_cast<size_t>(c) * E;
                for (int i = 0; i < E; ++i) out_b[i] += xnc[i] * sigmoid_f32(gc[i]);
            }
            for (int i = 0; i < E; ++i) out_b[i] *= inv_hc;
        }
    });
}

void TransformerModel::run_deltanet_layer_batch(int layer_idx, const LayerWeights& lw, const float* X_norm, float* Out, int B,
                                                RecurrentCheckpoint* step_ckpts, int n_step_ckpts) {
    const int E = cfg_.n_embd;
    std::memset(Out, 0, static_cast<size_t>(B) * E * sizeof(float));
    if (!lw.ssm_out || layer_idx < 0 || layer_idx >= static_cast<int>(deltanet_states_.size())) return;
    if (!lw.wqkv_z && !lw.wqkv) {
        for (int b = 0; b < B; ++b) {
            run_deltanet_layer(layer_idx, lw, X_norm + static_cast<size_t>(b) * E, Out + static_cast<size_t>(b) * E);
        }
        return;
    }

    auto& state = deltanet_states_[static_cast<size_t>(layer_idx)];
    const int out_cols = static_cast<int>(lw.ssm_out->ne(0));
    const int num_v_heads = state.n_heads;
    const int num_k_heads = state.num_k_heads;
    const int D = state.head_dim;
    const int key_dim = num_k_heads * D;
    const int val_dim = num_v_heads * D;
    const int conv_ch = 2 * key_dim + val_dim;

    // 1. Quantize X_norm once for all batched linear projections (wqkv_z, beta/alpha)
    const int e_q8_s = E / 32;
    const bool e_q8k = (E % 256 == 0);
    const int e_q8k_s = e_q8k ? (E / 256) : 1;
    std::vector<BlockQ8_0_F32> Xq8(static_cast<size_t>(B) * e_q8_s);
    std::vector<BlockQ8_K> Xq8k(e_q8k ? static_cast<size_t>(B) * e_q8k_s : 0);
    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const float* xb = X_norm + static_cast<size_t>(b) * E;
            quantize_row_q8_0(xb, Xq8.data() + static_cast<size_t>(b) * e_q8_s, E);
            if (e_q8k) quantize_row_q8_k(xb, Xq8k.data() + static_cast<size_t>(b) * e_q8k_s, E);
        }
    });
    const BlockQ8_K* pq8k = e_q8k ? Xq8k.data() : nullptr;

    // 2. Batched input projections (reads weights ONCE for all B tokens!)
    std::vector<float> QkvMixed(static_cast<size_t>(B) * conv_ch, 0.0f);
    std::vector<float> ZAll(static_cast<size_t>(B) * val_dim, 0.0f);
    if (lw.wqkv_z) {
        const int total_rows = static_cast<int>(lw.wqkv_z->ne(1));
        std::vector<float> Qkvz(static_cast<size_t>(B) * total_rows, 0.0f);
        matmul_batch(*pool_, *lw.wqkv_z, X_norm, Xq8.data(), pq8k, Qkvz.data(), B, total_rows, E);
        const int n_qkv = std::min(conv_ch, total_rows - val_dim);
        for (int b = 0; b < B; ++b) {
            const float* src = Qkvz.data() + static_cast<size_t>(b) * total_rows;
            if (n_qkv > 0) std::memcpy(QkvMixed.data() + static_cast<size_t>(b) * conv_ch, src, static_cast<size_t>(n_qkv) * sizeof(float));
            if (total_rows >= n_qkv + val_dim) {
                std::memcpy(ZAll.data() + static_cast<size_t>(b) * val_dim, src + n_qkv, static_cast<size_t>(val_dim) * sizeof(float));
            }
        }
    } else {
        const int n_qkv = std::min(conv_ch, static_cast<int>(lw.wqkv->ne(1)));
        matmul_batch(*pool_, *lw.wqkv, X_norm, Xq8.data(), pq8k, QkvMixed.data(), B, n_qkv, E);
        if (lw.wqkv_gate) {
            matmul_batch(*pool_, *lw.wqkv_gate, X_norm, Xq8.data(), pq8k, ZAll.data(), B, val_dim, E);
        }
    }

    std::vector<float> BetaAll(static_cast<size_t>(B) * num_v_heads, 1.0f);
    std::vector<float> AlphaAll(static_cast<size_t>(B) * num_v_heads, 0.0f);
    if (lw.ssm_beta_alpha) {
        const int ba_rows = static_cast<int>(lw.ssm_beta_alpha->ne(1));
        std::vector<float> BaAll(static_cast<size_t>(B) * ba_rows, 0.0f);
        matmul_batch(*pool_, *lw.ssm_beta_alpha, X_norm, Xq8.data(), pq8k, BaAll.data(), B, ba_rows, E);
        for (int b = 0; b < B; ++b) {
            const float* src = BaAll.data() + static_cast<size_t>(b) * ba_rows;
            for (int h = 0; h < num_v_heads && h < ba_rows; ++h) BetaAll[static_cast<size_t>(b) * num_v_heads + h] = src[h];
            for (int h = 0; h < num_v_heads && (num_v_heads + h) < ba_rows; ++h) AlphaAll[static_cast<size_t>(b) * num_v_heads + h] = src[num_v_heads + h];
        }
    } else {
        if (lw.ssm_beta)  matmul_batch(*pool_, *lw.ssm_beta,  X_norm, Xq8.data(), pq8k, BetaAll.data(),  B, num_v_heads, E);
        if (lw.ssm_alpha) matmul_batch(*pool_, *lw.ssm_alpha, X_norm, Xq8.data(), pq8k, AlphaAll.data(), B, num_v_heads, E);
    }

    // 3. In-RAM causal conv1d + parallelized NEON recurrent DeltaNet scan over b = 0..B-1 (zero flash I/O!)
    const int ck = state.conv_kernel;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> SsmYAll(static_cast<size_t>(B) * out_cols, 0.0f);
    std::vector<float> conv_out(static_cast<size_t>(conv_ch));
    std::vector<float> q_exp(static_cast<size_t>(val_dim));
    std::vector<float> k_exp(static_cast<size_t>(val_dim));
    std::vector<float> beta(static_cast<size_t>(num_v_heads));
    std::vector<float> decay(static_cast<size_t>(num_v_heads));

    for (int b = 0; b < B; ++b) {
        const float* qkv_b = QkvMixed.data() + static_cast<size_t>(b) * conv_ch;
        const float* z_b   = ZAll.data() + static_cast<size_t>(b) * val_dim;
        const float* bt_b  = BetaAll.data() + static_cast<size_t>(b) * num_v_heads;
        const float* al_b  = AlphaAll.data() + static_cast<size_t>(b) * num_v_heads;
        float* y_b         = SsmYAll.data() + static_cast<size_t>(b) * out_cols;

        for (int h = 0; h < num_v_heads; ++h) {
            beta[static_cast<size_t>(h)] = sigmoid_f32(bt_b[h]);
            const float dt_b = (h < static_cast<int>(lw.ssm_dt_vec.size())) ? lw.ssm_dt_vec[static_cast<size_t>(h)] : 0.0f;
            const float a_val = (h < static_cast<int>(lw.ssm_a_vec.size())) ? lw.ssm_a_vec[static_cast<size_t>(h)] : -0.01f;
            decay[static_cast<size_t>(h)] = std::exp(softplus_f32(al_b[h] + dt_b) * a_val);
        }

        if (ck > 1 && static_cast<int>(lw.ssm_conv1d_vec.size()) >= ck * conv_ch &&
            static_cast<int>(state.conv_state.size()) >= (ck - 1) * conv_ch) {
            const int hist_len = ck - 1;
            for (int ch = 0; ch < conv_ch; ++ch) {
                const float* w_ch = lw.ssm_conv1d_vec.data() + static_cast<size_t>(ch) * ck;
                float acc = w_ch[ck - 1] * qkv_b[ch];
                for (int t = 0; t < hist_len; ++t) {
                    acc += w_ch[t] * state.conv_state[static_cast<size_t>(t) * conv_ch + static_cast<size_t>(ch)];
                }
                conv_out[static_cast<size_t>(ch)] = silu_f32(acc);
            }
            if (hist_len > 1) {
                std::memmove(state.conv_state.data(),
                             state.conv_state.data() + static_cast<size_t>(conv_ch),
                             static_cast<size_t>(hist_len - 1) * static_cast<size_t>(conv_ch) * sizeof(float));
            }
            std::memcpy(state.conv_state.data() + static_cast<size_t>(hist_len - 1) * conv_ch,
                        qkv_b, static_cast<size_t>(conv_ch) * sizeof(float));
        } else {
            for (int ch = 0; ch < conv_ch; ++ch) conv_out[static_cast<size_t>(ch)] = silu_f32(qkv_b[ch]);
        }

        const float* q_raw = conv_out.data();
        const float* k_raw = conv_out.data() + key_dim;
        const float* v_raw = conv_out.data() + 2 * key_dim;
        std::vector<float> q_normed(static_cast<size_t>(key_dim));
        std::vector<float> k_normed(static_cast<size_t>(key_dim));
        for (int kh = 0; kh < num_k_heads; ++kh) {
            const float* qh = q_raw + static_cast<size_t>(kh) * D;
            const float* khp = k_raw + static_cast<size_t>(kh) * D;
            float q_ss = 0.0f, k_ss = 0.0f;
            for (int i = 0; i < D; ++i) {
                q_ss += qh[i] * qh[i];
                k_ss += khp[i] * khp[i];
            }
            const float q_inv = q_scale / std::sqrt(q_ss + cfg_.rms_eps);
            const float k_inv = 1.0f / std::sqrt(k_ss + cfg_.rms_eps);
            float* qd = q_normed.data() + static_cast<size_t>(kh) * D;
            float* kd = k_normed.data() + static_cast<size_t>(kh) * D;
            for (int i = 0; i < D; ++i) {
                qd[i] = qh[i] * q_inv;
                kd[i] = khp[i] * k_inv;
            }
        }
        for (int vh = 0; vh < num_v_heads; ++vh) {
            const int kh = vh % std::max(1, num_k_heads);
            std::memcpy(q_exp.data() + static_cast<size_t>(vh) * D, q_normed.data() + static_cast<size_t>(kh) * D, static_cast<size_t>(D) * sizeof(float));
            std::memcpy(k_exp.data() + static_cast<size_t>(vh) * D, k_normed.data() + static_cast<size_t>(kh) * D, static_cast<size_t>(D) * sizeof(float));
        }

        gated_deltanet_step(state, q_exp.data(), k_exp.data(), v_raw, decay.data(), beta.data(), y_b, pool_.get());

        if (step_ckpts && b < n_step_ckpts) {
            auto& ck = step_ckpts[b];
            auto& dst_s = ck.s_bf16[static_cast<size_t>(layer_idx)];
            dst_s.resize(state.s.size());
            for (size_t i = 0; i < state.s.size(); ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &state.s[i], sizeof(float));
                dst_s[i] = static_cast<uint16_t>(bits >> 16);
            }
            ck.conv_state[static_cast<size_t>(layer_idx)] = state.conv_state;
        }

        for (int vh = 0; vh < num_v_heads; ++vh) {
            float* yh = y_b + static_cast<size_t>(vh) * D;
            const float* zh = z_b + static_cast<size_t>(vh) * D;
            if (static_cast<int>(lw.ssm_norm_vec.size()) >= D) {
                rms_norm(yh, yh, lw.ssm_norm_vec.data(), D, cfg_.rms_eps, false);
            }
            for (int i = 0; i < D; ++i) yh[i] *= sigmoid_f32(zh[i]);
        }
    }

    // 4. Batched output projection ssm_out (reads weights ONCE for all B tokens!)
    const int o_q8_s = (out_cols + 31) / 32;
    const bool o_q8k = (out_cols % 256 == 0);
    const int o_q8k_s = o_q8k ? (out_cols / 256) : 1;
    std::vector<BlockQ8_0_F32> Oq8(static_cast<size_t>(B) * o_q8_s);
    std::vector<BlockQ8_K> Oq8k(o_q8k ? static_cast<size_t>(B) * o_q8k_s : 0);
    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const float* yb = SsmYAll.data() + static_cast<size_t>(b) * out_cols;
            quantize_row_q8_0(yb, Oq8.data() + static_cast<size_t>(b) * o_q8_s, out_cols);
            if (o_q8k) quantize_row_q8_k(yb, Oq8k.data() + static_cast<size_t>(b) * o_q8k_s, out_cols);
        }
    });
    matmul_batch(*pool_, *lw.ssm_out, SsmYAll.data(), Oq8.data(), o_q8k ? Oq8k.data() : nullptr, Out, B, E, out_cols);
}

void TransformerModel::run_moe_ffn_batch(int layer_idx, const LayerWeights& lw, const float* X_norm, float* Out, int B) {
    const int E = cfg_.n_embd;
    const int n_exp = cfg_.n_expert;
    const int top_k = cfg_.active_moe_top_k();
    const bool fused_gu = (lw.ffn_gate_up_exps != nullptr);
    const int n_ff_e = (cfg_.n_ff_exp > 0) ? cfg_.n_ff_exp
                     : (fused_gu ? static_cast<int>(lw.ffn_gate_up_exps->ne(1) / 2)
                                 : (lw.ffn_gate_exps && lw.ffn_gate_exps->ne(1) > 0
                                        ? static_cast<int>(lw.ffn_gate_exps->ne(1))
                                        : cfg_.n_ff));

    std::memset(Out, 0, static_cast<size_t>(B) * E * sizeof(float));
    if (!lw.ffn_gate_inp || !lw.ffn_down_exps || n_exp <= 0 ||
        (!fused_gu && (!lw.ffn_gate_exps || !lw.ffn_up_exps))) return;

    // 1. Quantize X_norm once for router + all routed & shared experts
    const int e_q8_s = E / 32;
    const bool e_q8k = (E % 256 == 0);
    const int e_q8k_s = e_q8k ? (E / 256) : 1;
    std::vector<BlockQ8_0_F32> Xq8(static_cast<size_t>(B) * e_q8_s);
    std::vector<BlockQ8_K> Xq8k(e_q8k ? static_cast<size_t>(B) * e_q8k_s : 0);
    pool_->parallel_for(B, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const float* xb = X_norm + static_cast<size_t>(b) * E;
            quantize_row_q8_0(xb, Xq8.data() + static_cast<size_t>(b) * e_q8_s, E);
            if (e_q8k) quantize_row_q8_k(xb, Xq8k.data() + static_cast<size_t>(b) * e_q8k_s, E);
        }
    });
    const BlockQ8_K* pq8k = e_q8k ? Xq8k.data() : nullptr;

    // 2. Batched router -> softmax -> top-K bucketing by expert ID (ascending order = sequential flash I/O!)
    std::vector<float> RouterAll(static_cast<size_t>(B) * n_exp, 0.0f);
    matmul_batch(*pool_, *lw.ffn_gate_inp, X_norm, Xq8.data(), pq8k, RouterAll.data(), B, n_exp, E);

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

    struct ExpertAssign { int b; float wt; };
    std::vector<std::vector<ExpertAssign>> buckets(static_cast<size_t>(n_exp));
    std::vector<int> idx(static_cast<size_t>(n_exp));
    std::vector<int8_t> exp_hot(static_cast<size_t>(n_exp), -1); // -1=unknown, 0=cold, 1=hot
    std::vector<uint8_t> exp_picked_cold(static_cast<size_t>(n_exp), 0);
    const bool apply_cold_budget = streaming_moe_ && !expert_cache_.enabled() && B <= 8 && top_k >= 2 && top_k <= 32;
    static const int env_max_cold_b = []() {
        if (const char* s = std::getenv("AGY_MOE_MAX_COLD")) {
            int v = std::atoi(s);
            if (v >= 1 && v <= 16) return v;
        }
        return 2;
    }();
    const int max_cold_tok = std::min(top_k, env_max_cold_b);
    const int max_batch_cold = std::min(6, max_cold_tok + std::max(0, B - 1));
    int total_batch_cold = 0;

    auto check_hot = [&](int e) -> bool {
        int8_t& st = exp_hot[static_cast<size_t>(e)];
        if (st >= 0) return st != 0;
        const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
        bool hot = gguf_.is_range_resident(de.offset, de.nbytes);
        if (hot) {
            if (fused_gu) {
                const TensorView gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
                hot = gguf_.is_range_resident(gue.offset, gue.nbytes);
            } else {
                const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
                const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
                hot = gguf_.is_range_resident(ge.offset, ge.nbytes) &&
                      gguf_.is_range_resident(ue.offset, ue.nbytes);
            }
        }
        st = hot ? 1 : 0;
        return hot;
    };

    for (int b = 0; b < B; ++b) {
        float* rl = RouterAll.data() + static_cast<size_t>(b) * n_exp;
        softmax_inplace(rl, n_exp);
        for (int i = 0; i < n_exp; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int c) { return rl[a] > rl[c]; });
        if (apply_cold_budget) {
            int kept[32];
            int n_kept = 0;
            int tok_new_cold = 0;
            for (int k = 0; k < top_k; ++k) {
                const int e = idx[k];
                const bool hot = check_hot(e);
                const bool shared_cold = !hot && (exp_picked_cold[static_cast<size_t>(e)] != 0);
                // Always keep RAM-hot experts, batch-shared cold experts (0 extra flash I/O!),
                // and up to max_cold_tok new cold experts within the batch-wide cold cap (guaranteeing >=1 per token).
                const bool allow_new_cold = (n_kept == 0) ||
                                            (tok_new_cold < max_cold_tok && total_batch_cold < max_batch_cold);
                if (hot || shared_cold || allow_new_cold) {
                    kept[n_kept++] = e;
                    if (hot) {
                        ++moe_stat_hot_;
                    } else if (!shared_cold) {
                        exp_picked_cold[static_cast<size_t>(e)] = 1;
                        ++tok_new_cold;
                        ++total_batch_cold;
                    }
                } else {
                    ++moe_stat_pruned_;
                }
            }
            moe_stat_total_ += static_cast<uint64_t>(top_k);
            moe_stat_ran_ += static_cast<uint64_t>(n_kept);
            float w_sum = 0.0f;
            for (int k = 0; k < n_kept; ++k) w_sum += rl[kept[k]];
            const float inv_w = ((w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(std::max(1, n_kept)))) * cfg_.expert_weights_scale;
            for (int k = 0; k < n_kept; ++k) {
                const int e = kept[k];
                buckets[static_cast<size_t>(e)].push_back({b, rl[e] * inv_w});
            }
        } else {
            float w_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) w_sum += rl[idx[k]];
            const float inv_w = ((w_sum > 1e-8f) ? (1.0f / w_sum) : (1.0f / static_cast<float>(top_k))) * cfg_.expert_weights_scale;
            for (int k = 0; k < top_k; ++k) {
                const int e = idx[k];
                buckets[static_cast<size_t>(e)].push_back({b, rl[e] * inv_w});
            }
        }
    }

    std::vector<int> active_exps;
    active_exps.reserve(static_cast<size_t>(n_exp));
    for (int e = 0; e < n_exp; ++e) {
        if (!buckets[static_cast<size_t>(e)].empty()) active_exps.push_back(e);
    }

    // 3. Execute each active expert ONCE for all tokens routed to it, using parallel 4-thread
    //    UFS pread waves (QD=4-8) overlapped with batched shared-expert & hit-expert NEON compute!
    std::vector<float> gx_f32;
    std::vector<BlockQ8_0_F32> gx_q8;
    std::vector<BlockQ8_K> gx_q8k;
    std::vector<float> egu, eg, eu, ed;
    std::vector<BlockQ8_0_F32> eq8;
    std::vector<BlockQ8_K> eq8k;
    const int ff_q8_s = (n_ff_e + 31) / 32;
    const bool ff_q8k = (n_ff_e % 256 == 0);
    const int ff_q8k_s = ff_q8k ? (n_ff_e / 256) : 1;

    auto compute_batched_expert = [&](int e, const TensorView& gue, const TensorView& ge,
                                      const TensorView& ue, const TensorView& de) {
        const auto& grp = buckets[static_cast<size_t>(e)];
        const int M = static_cast<int>(grp.size());
        gx_f32.resize(static_cast<size_t>(M) * E);
        gx_q8.resize(static_cast<size_t>(M) * e_q8_s);
        if (e_q8k) gx_q8k.resize(static_cast<size_t>(M) * e_q8k_s);
        for (int m = 0; m < M; ++m) {
            const int b = grp[static_cast<size_t>(m)].b;
            std::memcpy(gx_f32.data() + static_cast<size_t>(m) * E, X_norm + static_cast<size_t>(b) * E, static_cast<size_t>(E) * sizeof(float));
            std::memcpy(gx_q8.data() + static_cast<size_t>(m) * e_q8_s, Xq8.data() + static_cast<size_t>(b) * e_q8_s, static_cast<size_t>(e_q8_s) * sizeof(BlockQ8_0_F32));
            if (e_q8k) {
                std::memcpy(gx_q8k.data() + static_cast<size_t>(m) * e_q8k_s, Xq8k.data() + static_cast<size_t>(b) * e_q8k_s, static_cast<size_t>(e_q8k_s) * sizeof(BlockQ8_K));
            }
        }
        eg.resize(static_cast<size_t>(M) * n_ff_e);
        if (fused_gu) {
            egu.resize(static_cast<size_t>(M) * (2 * n_ff_e));
            matmul_batch(*pool_, gue, gx_f32.data(), gx_q8.data(), e_q8k ? gx_q8k.data() : nullptr, egu.data(), M, 2 * n_ff_e, E);
            for (int m = 0; m < M; ++m) {
                float* gm = eg.data() + static_cast<size_t>(m) * n_ff_e;
                const float* src = egu.data() + static_cast<size_t>(m) * (2 * n_ff_e);
                std::memcpy(gm, src, static_cast<size_t>(n_ff_e) * sizeof(float));
                if (cfg_.use_geglu) geglu_mul(gm, src + n_ff_e, n_ff_e);
                else silu_mul(gm, src + n_ff_e, n_ff_e);
            }
        } else {
            eu.resize(static_cast<size_t>(M) * n_ff_e);
            matmul_batch(*pool_, ge, gx_f32.data(), gx_q8.data(), e_q8k ? gx_q8k.data() : nullptr, eg.data(), M, n_ff_e, E);
            matmul_batch(*pool_, ue, gx_f32.data(), gx_q8.data(), e_q8k ? gx_q8k.data() : nullptr, eu.data(), M, n_ff_e, E);
            for (int m = 0; m < M; ++m) {
                float* gm = eg.data() + static_cast<size_t>(m) * n_ff_e;
                const float* um = eu.data() + static_cast<size_t>(m) * n_ff_e;
                if (cfg_.use_geglu) geglu_mul(gm, um, n_ff_e);
                else silu_mul(gm, um, n_ff_e);
            }
        }
        eq8.resize(static_cast<size_t>(M) * ff_q8_s);
        if (ff_q8k) eq8k.resize(static_cast<size_t>(M) * ff_q8k_s);
        for (int m = 0; m < M; ++m) {
            const float* gm = eg.data() + static_cast<size_t>(m) * n_ff_e;
            quantize_row_q8_0(gm, eq8.data() + static_cast<size_t>(m) * ff_q8_s, n_ff_e);
            if (ff_q8k) quantize_row_q8_k(gm, eq8k.data() + static_cast<size_t>(m) * ff_q8k_s, n_ff_e);
        }
        ed.resize(static_cast<size_t>(M) * E);
        matmul_batch(*pool_, de, eg.data(), eq8.data(), ff_q8k ? eq8k.data() : nullptr, ed.data(), M, E, n_ff_e);
        for (int m = 0; m < M; ++m) {
            const int b = grp[static_cast<size_t>(m)].b;
            const float wt = grp[static_cast<size_t>(m)].wt;
            float* dst = Out + static_cast<size_t>(b) * E;
            const float* src = ed.data() + static_cast<size_t>(m) * E;
            for (int i = 0; i < E; ++i) dst[i] += wt * src[i];
        }
    };

    auto run_shared_expert_batch = [&]() {
        if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp) {
            const int n_ff_sh = (cfg_.n_ff_shexp > 0) ? cfg_.n_ff_shexp
                              : static_cast<int>(lw.ffn_gate_shexp->ne(1));
            if (n_ff_sh > 0) {
                std::vector<float> sg(static_cast<size_t>(B) * n_ff_sh);
                std::vector<float> su(static_cast<size_t>(B) * n_ff_sh);
                matmul_batch(*pool_, *lw.ffn_gate_shexp, X_norm, Xq8.data(), pq8k, sg.data(), B, n_ff_sh, E);
                matmul_batch(*pool_, *lw.ffn_up_shexp,   X_norm, Xq8.data(), pq8k, su.data(), B, n_ff_sh, E);
                const int sh_q8_s = (n_ff_sh + 31) / 32;
                const bool sh_q8k = (n_ff_sh % 256 == 0);
                const int sh_q8k_s = sh_q8k ? (n_ff_sh / 256) : 1;
                std::vector<BlockQ8_0_F32> sq8(static_cast<size_t>(B) * sh_q8_s);
                std::vector<BlockQ8_K> sq8k(sh_q8k ? static_cast<size_t>(B) * sh_q8k_s : 0);
                pool_->parallel_for(B, [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        float* g_b = sg.data() + static_cast<size_t>(b) * n_ff_sh;
                        const float* u_b = su.data() + static_cast<size_t>(b) * n_ff_sh;
                        if (cfg_.use_geglu) geglu_mul(g_b, u_b, n_ff_sh);
                        else silu_mul(g_b, u_b, n_ff_sh);
                        quantize_row_q8_0(g_b, sq8.data() + static_cast<size_t>(b) * sh_q8_s, n_ff_sh);
                        if (sh_q8k) quantize_row_q8_k(g_b, sq8k.data() + static_cast<size_t>(b) * sh_q8k_s, n_ff_sh);
                    }
                });
                std::vector<float> sd(static_cast<size_t>(B) * E);
                matmul_batch(*pool_, *lw.ffn_down_shexp, sg.data(), sq8.data(), sh_q8k ? sq8k.data() : nullptr, sd.data(), B, E, n_ff_sh);
                std::vector<float> sh_gates(static_cast<size_t>(B), 1.0f);
                if (lw.ffn_gate_inp_shexp) {
                    matmul_batch(*pool_, *lw.ffn_gate_inp_shexp, X_norm, Xq8.data(), pq8k, sh_gates.data(), B, 1, E);
                    for (float& g : sh_gates) g = sigmoid_f32(g);
                }
                for (int b = 0; b < B; ++b) {
                    const float sc = sh_gates[static_cast<size_t>(b)];
                    float* dst = Out + static_cast<size_t>(b) * E;
                    const float* src = sd.data() + static_cast<size_t>(b) * E;
                    for (int i = 0; i < E; ++i) dst[i] += sc * src[i];
                }
            }
        }
    };

    if (expert_cache_.enabled() && moe_io_.active()) {
        struct WaveItem {
            int e = 0;
            int slot = -1;
            int io_job = -1;
            TensorView gue{}, ge{}, ue{}, de{};
        };
        WaveItem wave[MoEIoPool::kMaxJobs];
        bool shared_done = false;
        for (size_t w0 = 0; w0 < active_exps.size(); w0 += static_cast<size_t>(MoEIoPool::kMaxJobs)) {
            const int wn = static_cast<int>(std::min<size_t>(static_cast<size_t>(MoEIoPool::kMaxJobs), active_exps.size() - w0));
            expert_cache_.next_gen();
            int n_miss = 0;
            for (int k = 0; k < wn; ++k) {
                auto& it = wave[k];
                it = WaveItem{};
                it.e = active_exps[w0 + static_cast<size_t>(k)];
                it.de = slice_expert(lw.ffn_down_exps, it.e, n_exp);
                size_t b0 = 0, b1 = 0, b2 = 0;
                if (fused_gu) {
                    it.gue = slice_expert(lw.ffn_gate_up_exps, it.e, n_exp);
                    b0 = it.gue.nbytes; b1 = it.de.nbytes; b2 = 0;
                } else {
                    it.ge = slice_expert(lw.ffn_gate_exps, it.e, n_exp);
                    it.ue = slice_expert(lw.ffn_up_exps, it.e, n_exp);
                    b0 = it.ge.nbytes; b1 = it.ue.nbytes; b2 = it.de.nbytes;
                }
                bool hit = false;
                it.slot = expert_cache_.reserve_slot(layer_idx, it.e, b0, b1, b2, hit);
                if (!hit && it.slot >= 0) {
                    const int j = n_miss++;
                    it.io_job = j;
                    auto& job = moe_io_.jobs[j];
                    job.gguf = &gguf_;
                    job.dst = expert_cache_.slots[it.slot].buf.data();
                    job.b0 = b0; job.b1 = b1; job.b2 = b2;
                    if (fused_gu) {
                        job.off0 = it.gue.offset; job.off1 = it.de.offset; job.off2 = 0;
                    } else {
                        job.off0 = it.ge.offset;  job.off1 = it.ue.offset; job.off2 = it.de.offset;
                    }
                    job.state.store(0, std::memory_order_relaxed);
                }
            }
            if (n_miss > 0) {
                moe_io_.launch_wave(n_miss);
            }
            if (!shared_done) {
                run_shared_expert_batch();
                shared_done = true;
            }
            for (int k = 0; k < wn; ++k) {
                auto& it = wave[k];
                if (it.io_job >= 0) continue;
                if (it.slot >= 0) expert_cache_.bind_slot(it.slot, fused_gu, &it.gue, &it.ge, &it.ue, &it.de);
                compute_batched_expert(it.e, it.gue, it.ge, it.ue, it.de);
            }
            for (int k = 0; k < wn; ++k) {
                auto& it = wave[k];
                if (it.io_job < 0) continue;
                const int st = moe_io_.wait_job(it.io_job);
                if (st > 0) expert_cache_.bind_slot(it.slot, fused_gu, &it.gue, &it.ge, &it.ue, &it.de);
                else expert_cache_.invalidate_slot(it.slot);
                compute_batched_expert(it.e, it.gue, it.ge, it.ue, it.de);
            }
        }
        if (!shared_done) run_shared_expert_batch();
        return;
    }

    auto exec_batch_exp = [&](int e) {
        TensorView gue{}, ge{}, ue{};
        TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
        if (fused_gu) {
            gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
        } else {
            ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
            ue = slice_expert(lw.ffn_up_exps, e, n_exp);
        }
        compute_batched_expert(e, gue, ge, ue, de);
    };

    if (moe_io_.active() && !expert_cache_.enabled()) {
        std::vector<int> hot_exps, cold_exps;
        hot_exps.reserve(active_exps.size());
        cold_exps.reserve(active_exps.size());
        for (int e : active_exps) {
            if (exp_hot[static_cast<size_t>(e)] == 1) hot_exps.push_back(e);
            else cold_exps.push_back(e);
        }
        const size_t max_exp_per_wave = static_cast<size_t>(MoEIoPool::kMaxJobs / 3);
        bool shared_and_hot_done = false;
        for (size_t w0 = 0; w0 < cold_exps.size(); w0 += max_exp_per_wave) {
            const size_t wn = std::min(max_exp_per_wave, cold_exps.size() - w0);
            int j0[MoEIoPool::kMaxJobs], j1[MoEIoPool::kMaxJobs];
            int n_io = 0;
            auto push_job = [&](uint64_t off, size_t nbytes) {
                auto& job = moe_io_.jobs[n_io++];
                job.gguf = &gguf_;
                job.dst = nullptr;
                job.off0 = off;
                job.b0 = nbytes;
                job.b1 = 0;
                job.b2 = 0;
                job.state.store(0, std::memory_order_relaxed);
            };
            for (size_t k = 0; k < wn; ++k) {
                const int e = cold_exps[w0 + k];
                j0[k] = n_io;
                if (fused_gu) {
                    const TensorView gue = slice_expert(lw.ffn_gate_up_exps, e, n_exp);
                    push_job(gue.offset, gue.nbytes);
                } else {
                    const TensorView ge = slice_expert(lw.ffn_gate_exps, e, n_exp);
                    const TensorView ue = slice_expert(lw.ffn_up_exps, e, n_exp);
                    push_job(ge.offset, ge.nbytes);
                    push_job(ue.offset, ue.nbytes);
                }
                const TensorView de = slice_expert(lw.ffn_down_exps, e, n_exp);
                push_job(de.offset, de.nbytes);
                j1[k] = n_io;
            }
            moe_io_.launch_wave(n_io);
            if (!shared_and_hot_done) {
                run_shared_expert_batch();
                for (int e : hot_exps) exec_batch_exp(e);
                shared_and_hot_done = true;
            }
            for (size_t k = 0; k < wn; ++k) {
                for (int j = j0[k]; j < j1[k]; ++j) moe_io_.wait_job(j);
                exec_batch_exp(cold_exps[w0 + k]);
            }
        }
        if (!shared_and_hot_done) {
            run_shared_expert_batch();
            for (int e : hot_exps) exec_batch_exp(e);
        }
        return;
    }

    for (size_t ai = 0; ai < active_exps.size(); ++ai) {
        const int e = active_exps[ai];
        if (!expert_cache_.enabled() && ai + 1 < active_exps.size()) {
            const int ne_next = active_exps[ai + 1];
            if (fused_gu) {
                const TensorView ng = slice_expert(lw.ffn_gate_up_exps, ne_next, n_exp);
                gguf_.warmup_data_range(ng.offset, ng.nbytes);
            } else {
                const TensorView ng = slice_expert(lw.ffn_gate_exps, ne_next, n_exp);
                const TensorView nu = slice_expert(lw.ffn_up_exps, ne_next, n_exp);
                gguf_.warmup_data_range(ng.offset, ng.nbytes);
                gguf_.warmup_data_range(nu.offset, nu.nbytes);
            }
            const TensorView nd = slice_expert(lw.ffn_down_exps, ne_next, n_exp);
            gguf_.warmup_data_range(nd.offset, nd.nbytes);
        }
        exec_batch_exp(e);
    }
    run_shared_expert_batch();
}

void TransformerModel::forward_batch_qwen4(const int32_t* token_ids,
                                           int start_pos,
                                           int B,
                                           bool compute_last_logits,
                                           const std::function<void(int done_layers, int total_layers)>& on_layer,
                                           float* out_all_logits,
                                           float* out_all_hc,
                                           RecurrentCheckpoint* step_ckpts,
                                           int n_step_ckpts) {
    ensure_kv_capacity(start_pos + B);
    const int E = cfg_.n_embd;
    const int hc = cfg_.hc_mult;
    const int hc_dim = hc * E;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const int head_blocks = cfg_.head_dim / 32;

    if (step_ckpts && n_step_ckpts > 0) {
        for (int s = 0; s < n_step_ckpts; ++s) {
            step_ckpts[s].pos = static_cast<size_t>(start_pos + s + 1);
            step_ckpts[s].s_bf16.resize(deltanet_states_.size());
            step_ckpts[s].conv_state.resize(deltanet_states_.size());
        }
    }

    std::vector<float> X_hc(static_cast<size_t>(B) * hc_dim);
    std::vector<float> Xb(static_cast<size_t>(B) * std::max(E, q_dim));
    std::vector<float> Xb2(static_cast<size_t>(B) * E);
    std::vector<float> HcInj(static_cast<size_t>(B) * hc, 0.0f);

    std::vector<float> emb_tmp(static_cast<size_t>(E));
    for (int b = 0; b < B; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
        dequantize_row(*tok_embd_, tid, emb_tmp.data(), E);
        if (cfg_.embd_scale != 1.0f) scale_inplace(emb_tmp.data(), cfg_.embd_scale, E);
        float* dst_b = X_hc.data() + static_cast<size_t>(b) * hc_dim;
        for (int c = 0; c < hc; ++c) {
            std::memcpy(dst_b + static_cast<size_t>(c) * E, emb_tmp.data(), static_cast<size_t>(E) * sizeof(float));
        }
    }

    const int e_q8_s = E / 32;
    const bool e_q8k = (E % 256 == 0);
    const int e_q8k_s = e_q8k ? (E / 256) : 1;
    const int q_q8_s = q_dim / 32;
    const bool q_q8k = (q_dim % 256 == 0);
    const int q_q8k_s = q_q8k ? (q_dim / 256) : 1;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];

        // 0. PLE layer (runs per-token in sequence order for exact n-gram/conv state)
        if (l == cfg_.ple_layer) {
            for (int b = 0; b < B; ++b) {
                int32_t tid = token_ids[b];
                if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
                run_ple_layer(l, tid, X_hc.data() + static_cast<size_t>(b) * hc_dim);
                if (step_ckpts && b < n_step_ckpts) {
                    step_ckpts[b].ple_buf = ple_state_.buf;
                    step_ckpts[b].ple_tok_hist = ple_state_.tok_hist;
                }
            }
        }

        // 1. Batched HC Mix (Attention)
        run_hc_mix_batch(X_hc.data(), lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                         lw.hc_attn_inject, lw.hc_attn_down_inject, Xb.data(), HcInj.data(), B);

        // 2. Batched Gated DeltaNet OR Batched Full Attention (with gated Q)
        if (lw.is_deltanet) {
            run_deltanet_layer_batch(l, lw, Xb.data(), Xb2.data(), B, step_ckpts, n_step_ckpts);
        } else {
            std::vector<BlockQ8_0_F32> Xq8(static_cast<size_t>(B) * e_q8_s);
            std::vector<BlockQ8_K> Xq8k(e_q8k ? static_cast<size_t>(B) * e_q8k_s : 0);
            pool_->parallel_for(B, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    const float* xb_b = Xb.data() + static_cast<size_t>(b) * E;
                    quantize_row_q8_0(xb_b, Xq8.data() + static_cast<size_t>(b) * e_q8_s, E);
                    if (e_q8k) quantize_row_q8_k(xb_b, Xq8k.data() + static_cast<size_t>(b) * e_q8k_s, E);
                }
            });
            const BlockQ8_K* pq8k = e_q8k ? Xq8k.data() : nullptr;

            std::vector<float> Q(static_cast<size_t>(B) * q_dim);
            std::vector<float> QGate(lw.has_gated_q ? static_cast<size_t>(B) * q_dim : 0);
            std::vector<float> K(static_cast<size_t>(B) * kv_dim_);
            std::vector<float> V(static_cast<size_t>(B) * kv_dim_);

            if (lw.has_gated_q) {
                std::vector<float> QFull(static_cast<size_t>(B) * (2 * q_dim));
                matmul_batch(*pool_, *lw.wq, Xb.data(), Xq8.data(), pq8k, QFull.data(), B, 2 * q_dim, E);
                for (int b = 0; b < B; ++b) {
                    const float* qfb = QFull.data() + static_cast<size_t>(b) * (2 * q_dim);
                    float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                    float* gb = QGate.data() + static_cast<size_t>(b) * q_dim;
                    for (int h = 0; h < cfg_.n_heads; ++h) {
                        const float* src = qfb + static_cast<size_t>(h) * (2 * cfg_.head_dim);
                        std::memcpy(qb + static_cast<size_t>(h) * cfg_.head_dim, src, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                        std::memcpy(gb + static_cast<size_t>(h) * cfg_.head_dim, src + cfg_.head_dim, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                    }
                }
            } else {
                matmul_batch(*pool_, *lw.wq, Xb.data(), Xq8.data(), pq8k, Q.data(), B, q_dim, E);
            }
            matmul_batch(*pool_, *lw.wk, Xb.data(), Xq8.data(), pq8k, K.data(), B, kv_dim_, E);
            matmul_batch(*pool_, *lw.wv, Xb.data(), Xq8.data(), pq8k, V.data(), B, kv_dim_, E);

            pool_->parallel_for(B, [&](int b0, int b1) {
                const int half_rot = cfg_.n_rot / 2;
                std::vector<float> cvec(static_cast<size_t>(half_rot)), svec(static_cast<size_t>(half_rot));
                for (int b = b0; b < b1; ++b) {
                    const int pos = start_pos + b;
                    compute_rope_cs(cvec.data(), svec.data(), rope_inv_global_.data(), half_rot, static_cast<float>(pos));
                    float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                    float* kb = K.data() + static_cast<size_t>(b) * kv_dim_;
                    float* vb = V.data() + static_cast<size_t>(b) * kv_dim_;
                    for (int h = 0; h < cfg_.n_heads; ++h) {
                        float* qh = qb + static_cast<size_t>(h) * cfg_.head_dim;
                        if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, false);
                        apply_rope_neox_cs(qh, cvec.data(), svec.data(), cfg_.n_rot);
                    }
                    for (int h = 0; h < cfg_.n_kv_heads; ++h) {
                        float* kh = kb + static_cast<size_t>(h) * cfg_.head_dim;
                        if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, false);
                        apply_rope_neox_cs(kh, cvec.data(), svec.data(), cfg_.n_rot);
                    }
                    quantize_row_q8_0(kb, k_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);
                    quantize_row_q8_0(vb, v_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_, kv_dim_);
                }
            });

            const int n_attn_items = B * cfg_.n_kv_heads;
            pool_->parallel_for(n_attn_items, [&](int i0, int i1) {
                thread_local std::vector<float> att_scratch;
                for (int item = i0; item < i1; ++item) {
                    const int b = item / cfg_.n_kv_heads;
                    const int kvh = item % cfg_.n_kv_heads;
                    const int pos = start_pos + b;
                    const int t_len = pos + 1;
                    const float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                    float* out_b = Xb.data() + static_cast<size_t>(b) * q_dim;
                    const int h_base = kvh * gqa_ratio;
                    if (static_cast<int>(att_scratch.size()) < t_len) att_scratch.resize(static_cast<size_t>(t_len));
                    for (int g = 0; g < gqa_ratio; ++g) {
                        const int h = h_base + g;
                        const float* qh = qb + static_cast<size_t>(h) * cfg_.head_dim;
                        for (int t = 0; t <= pos; ++t) {
                            const BlockQ8_0_F32* kt = k_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                            att_scratch[static_cast<size_t>(t)] = dot_f32_q8_0_blocks(qh, kt, head_blocks) * attn_scale;
                        }
                        softmax_inplace(att_scratch.data(), t_len);
                        float* out_h = out_b + static_cast<size_t>(h) * cfg_.head_dim;
                        std::memset(out_h, 0, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                        for (int t = 0; t <= pos; ++t) {
                            const BlockQ8_0_F32* vt = v_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                            mad_f32_q8_0_blocks(out_h, att_scratch[static_cast<size_t>(t)], vt, head_blocks);
                        }
                    }
                }
            });

            std::vector<BlockQ8_0_F32> Oq8(static_cast<size_t>(B) * q_q8_s);
            std::vector<BlockQ8_K> Oq8k(q_q8k ? static_cast<size_t>(B) * q_q8k_s : 0);
            pool_->parallel_for(B, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    float* out_b = Xb.data() + static_cast<size_t>(b) * q_dim;
                    if (lw.has_gated_q) {
                        const float* gb = QGate.data() + static_cast<size_t>(b) * q_dim;
                        for (int i = 0; i < q_dim; ++i) out_b[i] *= sigmoid_f32(gb[i]);
                    }
                    quantize_row_q8_0(out_b, Oq8.data() + static_cast<size_t>(b) * q_q8_s, q_dim);
                    if (q_q8k) quantize_row_q8_k(out_b, Oq8k.data() + static_cast<size_t>(b) * q_q8k_s, q_dim);
                }
            });
            matmul_batch(*pool_, *lw.wo, Xb.data(), Oq8.data(), q_q8k ? Oq8k.data() : nullptr, Xb2.data(), B, E, q_dim);
        }

        // 3. HC Combine (Attention)
        for (int b = 0; b < B; ++b) {
            run_hc_combine(X_hc.data() + static_cast<size_t>(b) * hc_dim,
                           Xb2.data() + static_cast<size_t>(b) * E,
                           HcInj.data() + static_cast<size_t>(b) * hc);
        }

        // 4. Batched HC Mix (FFN)
        run_hc_mix_batch(X_hc.data(), lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                         lw.hc_ffn_inject, lw.hc_ffn_down_inject, Xb.data(), HcInj.data(), B);

        // 5. Batched Expert-Grouped MoE FFN
        if (lw.ffn_gate_inp != nullptr) {
            prefetch_layer_dense(l + 1);
            run_moe_ffn_batch(l, lw, Xb.data(), Xb2.data(), B);
        } else {
            for (int b = 0; b < B; ++b) {
                // Dense fallback if hybrid layer has no router
                const float* xb_b = Xb.data() + static_cast<size_t>(b) * E;
                quantize_row_q8_0(xb_b, q8_buf_.data(), E);
                if (e_q8k) quantize_row_q8_k(xb_b, q8k_buf_.data(), E);
                const BlockQ8_K* pk = e_q8k ? q8k_buf_.data() : nullptr;
                matvec(*pool_, *lw.w_gate, xb_b, q8_buf_.data(), pk, h1_.data(), cfg_.n_ff, E);
                matvec(*pool_, *lw.w_up,   xb_b, q8_buf_.data(), pk, h2_.data(), cfg_.n_ff, E);
                silu_mul(h1_.data(), h2_.data(), cfg_.n_ff);
                quantize_row_q8_0(h1_.data(), q8_buf_.data(), cfg_.n_ff);
                if (cfg_.n_ff % 256 == 0) quantize_row_q8_k(h1_.data(), q8k_buf_.data(), cfg_.n_ff);
                matvec(*pool_, *lw.w_down, h1_.data(), q8_buf_.data(), (cfg_.n_ff % 256 == 0) ? q8k_buf_.data() : nullptr,
                       Xb2.data() + static_cast<size_t>(b) * E, E, cfg_.n_ff);
            }
        }

        // 6. HC Combine (FFN)
        for (int b = 0; b < B; ++b) {
            run_hc_combine(X_hc.data() + static_cast<size_t>(b) * hc_dim,
                           Xb2.data() + static_cast<size_t>(b) * E,
                           HcInj.data() + static_cast<size_t>(b) * hc);
        }

        if (on_layer) on_layer(l + 1, cfg_.n_layers);
    }

    if (qwen4_mtp_.loaded) {
        qwen4_last_hc_.assign(X_hc.data() + static_cast<size_t>(B - 1) * hc_dim,
                              X_hc.data() + static_cast<size_t>(B) * hc_dim);
    }
    if (out_all_hc) {
        std::memcpy(out_all_hc, X_hc.data(), static_cast<size_t>(B) * hc_dim * sizeof(float));
    }

    if (out_all_logits) {
        std::vector<float> HeadIn(static_cast<size_t>(B) * E);
        run_hc_mix_batch(X_hc.data(), hc_head_norm_, hc_head_down_, hc_head_up_,
                         nullptr, nullptr, HeadIn.data(), nullptr, B);
        if (!(cl_.has_tensor(output_weight_) && cl_.matmul_batch(output_weight_, HeadIn.data(), out_all_logits, B, cfg_.vocab_size, E))) {
            const bool out_k = uses_q8k(output_weight_) && (E % 256 == 0);
            std::vector<BlockQ8_0_F32> Hq8(out_k ? 0 : static_cast<size_t>(B) * e_q8_s);
            std::vector<BlockQ8_K> Hq8k(out_k ? static_cast<size_t>(B) * e_q8k_s : 0);
            pool_->parallel_for(B, [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    const float* hb = HeadIn.data() + static_cast<size_t>(b) * E;
                    if (out_k) quantize_row_q8_k(hb, Hq8k.data() + static_cast<size_t>(b) * e_q8k_s, E);
                    else quantize_row_q8_0(hb, Hq8.data() + static_cast<size_t>(b) * e_q8_s, E);
                }
            });
            matmul_batch(*pool_, *output_weight_, HeadIn.data(),
                         out_k ? nullptr : Hq8.data(),
                         out_k ? Hq8k.data() : nullptr,
                         out_all_logits, B, cfg_.vocab_size, E);
        }
    } else if (compute_last_logits) {
        const float* last_hc = X_hc.data() + static_cast<size_t>(B - 1) * hc_dim;
        run_hc_mix(last_hc, hc_head_norm_, hc_head_down_, hc_head_up_,
                   nullptr, nullptr, xb_.data(), nullptr);
        if (!(cl_.has_tensor(output_weight_) && cl_.matvec(output_weight_, xb_.data(), logits_.data(), cfg_.vocab_size, E))) {
            const bool out_k = uses_q8k(output_weight_) && (E % 256 == 0);
            if (out_k) quantize_row_q8_k(xb_.data(), q8k_buf_.data(), E);
            else quantize_row_q8_0(xb_.data(), q8_buf_.data(), E);
            matvec(*pool_, *output_weight_, xb_.data(),
                   out_k ? nullptr : q8_buf_.data(),
                   out_k ? q8k_buf_.data() : nullptr,
                   logits_.data(), cfg_.vocab_size, E);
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
    if (cfg_.is_qwen4 && cfg_.hc_mult > 1) {
        forward_batch_qwen4(token_ids, start_pos, B, compute_last_logits, on_layer);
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
                const int half_rot = cfg_.n_rot / 2;
                compute_rope_cs(cptr, sptr, inv_freq, half_rot, rope_pos);
                float* qb = Q.data() + static_cast<size_t>(b) * q_dim;
                float* kb = K.data() + static_cast<size_t>(b) * kv_dim_;
                float* vb = V.data() + static_cast<size_t>(b) * kv_dim_;
                for (int h = 0; h < cfg_.n_heads; ++h) {
                    float* qh = qb + h * cfg_.head_dim;
                    if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
                    apply_rope_neox_cs(qh, cptr, sptr, cfg_.n_rot);
                }
                for (int h = 0; h < cfg_.n_kv_heads; ++h) {
                    float* kh = kb + h * cfg_.head_dim;
                    if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
                    apply_rope_neox_cs(kh, cptr, sptr, cfg_.n_rot);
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
                run_moe_ffn(l, lw, Xb.data() + static_cast<size_t>(b) * E, Xb2.data() + static_cast<size_t>(b) * E);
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
    const size_t prev_cached = cached_tokens_.size();
    size_t common = 0;
    while (common < prompt.size() && common < prev_cached &&
           prompt[common] == cached_tokens_[common]) {
        ++common;
    }
    // Always re-evaluate at least the last prompt token so logits_ are populated
    if (common == prompt.size() && common > 0) --common;

    // Compute prefix boundary right before the last user message so even if a planner pass
    // (planReq) or retry alters the last user message, Qwen4 can roll back to prefix_ckpt_
    // instead of wiping to 0 and re-prefilling the entire conversation.
    size_t prefix_boundary = 0;
    if (cfg_.is_qwen4 && messages.size() >= 2) {
        std::vector<ChatMessage> head_msgs(messages.begin(), messages.end() - 1);
        std::vector<int32_t> head_toks = tokenizer_.format_chat(head_msgs, cfg_.arch, "");
        size_t m = 0;
        while (m < head_toks.size() && m < prompt.size() && head_toks[m] == prompt[m]) ++m;
        if (m >= 16 && m < prompt.size()) prefix_boundary = m;
    }

    // Recurrent DeltaNet / PLE states cannot roll back to an arbitrary midpoint:
    // if the prefix diverged before prev_cached, restore the deepest valid BF16 checkpoint
    // (recr_ckpt_ or prefix_ckpt_) at or before common instead of wiping to 0.
    if (cfg_.is_qwen4 && common < prev_cached) {
        const RecurrentCheckpoint* best = nullptr;
        if (recr_ckpt_.valid() && recr_ckpt_.pos <= common) best = &recr_ckpt_;
        if (prefix_ckpt_.valid() && prefix_ckpt_.pos <= common &&
            (!best || prefix_ckpt_.pos > best->pos)) {
            best = &prefix_ckpt_;
        }
        if (best && restore_recurrent_ckpt(*best)) {
            common = best->pos;
            std::cerr << "[atmosphere-engine] Restored Qwen4 recurrent checkpoint at pos=" << common << "\n";
        } else {
            common = 0;
            recr_ckpt_.clear();
            prefix_ckpt_.clear();
        }
    }
    cached_tokens_.resize(common);
    if (common == 0) {
        for (auto& st : deltanet_states_) st.reset();
        ple_state_.reset();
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
    // Single-pass prefill up to kBatchChunk tokens with per-6-layer progress updates
    constexpr size_t kChunk = static_cast<size_t>(kBatchChunk);
    size_t idx = common;
    while (idx < prompt.size()) {
        if (should_abort && should_abort()) return 0;
        const size_t rem = prompt.size() - idx;
        size_t chunk = std::min(kChunk, rem);
        // Land cleanly on prefix_boundary so we can capture prefix_ckpt_ before the volatile last user message
        if (cfg_.is_qwen4 && prefix_boundary > idx && idx + chunk > prefix_boundary &&
            (!prefix_ckpt_.valid() || prefix_ckpt_.pos != prefix_boundary)) {
            chunk = prefix_boundary - idx;
        }
        const bool is_last = (idx + chunk == prompt.size());
        const size_t done_after_chunk = std::min(n_prefill, (idx - common) + chunk);
        auto on_layer_cb = [&](int done_l, int tot_l) {
            if (!on_progress || n_prefill == 0) return;
            if ((done_l % 6) != 0 && done_l < tot_l) return;
            const double done_eff = static_cast<double>(idx - common) +
                                    static_cast<double>(chunk) * (static_cast<double>(done_l) / std::max(1, tot_l));
            const int pct = std::min(99, static_cast<int>((done_eff * 100.0) / static_cast<double>(n_prefill)));
            std::string st = (common == 0)
                ? ("Prefilling prompt: layer " + std::to_string(done_l) + "/" + std::to_string(tot_l) +
                   " (" + std::to_string(pct) + "% · " + std::to_string(done_after_chunk) + "/" + std::to_string(n_prefill) + " tok)…")
                : ("KV cache hit (" + std::to_string(common) + " cached) · layer " + std::to_string(done_l) +
                   "/" + std::to_string(tot_l) + " (" + std::to_string(pct) + "%)…");
            on_progress(st, make_phase_json("prefill", "running", st));
        };
        forward_batch(prompt.data() + idx, static_cast<int>(idx), static_cast<int>(chunk), is_last, on_layer_cb);
        for (size_t k = 0; k < chunk; ++k) cached_tokens_.push_back(prompt[idx + k]);
        idx += chunk;
        if (cfg_.is_qwen4 && prefix_boundary > 0 && idx == prefix_boundary) {
            capture_recurrent_ckpt(prefix_ckpt_, idx);
        }
        if (on_progress && !is_last && n_prefill > 0) {
            const size_t done_prefill = idx - common;
            const int pct = static_cast<int>((done_prefill * 100ULL) / n_prefill);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            const double cur_tps = elapsed_ms > 1.0 ? (done_prefill * 1000.0 / elapsed_ms) : 0.0;
            std::string st = (common == 0)
                ? ("Prefilling prompt: " + std::to_string(done_prefill) + " / " +
                   std::to_string(n_prefill) + " tokens (" + std::to_string(pct) + "% · " +
                   fmt_tps(cur_tps) + " tok/s)…")
                : ("KV cache hit (" + std::to_string(common) + " cached) · prefilled " +
                   std::to_string(done_prefill) + " / " + std::to_string(n_prefill) + " tokens (" +
                   std::to_string(pct) + "% · " + fmt_tps(cur_tps) + " tok/s)…");
            on_progress(st, make_phase_json("prefill", "running", st));
        }
    }
    if (cfg_.is_qwen4 && !deltanet_states_.empty()) {
        capture_recurrent_ckpt(recr_ckpt_, cached_tokens_.size());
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
    moe_stat_total_ = moe_stat_ran_ = moe_stat_hot_ = moe_stat_pruned_ = 0;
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
    const int32_t think_start_id = tokenizer_.find_token("<think>");
    const int32_t think_end_id   = tokenizer_.find_token("</think>");
    bool in_think = false;
    std::string utf8_pending;
    auto split_complete_utf8 = [&](const std::string& raw) -> std::string {
        utf8_pending += raw;
        const size_t n = utf8_pending.size();
        if (n == 0) return {};
        // Check if the tail ends with an incomplete multi-byte UTF-8 sequence (1..3 bytes)
        size_t cut = n;
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            const unsigned char c = static_cast<unsigned char>(utf8_pending[n - back]);
            if ((c & 0xC0u) == 0x80u) continue; // continuation byte
            size_t need = 1;
            if ((c & 0xE0u) == 0xC0u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u) need = 4;
            if (back < need) cut = n - back;
            break;
        }
        std::string ready = utf8_pending.substr(0, cut);
        utf8_pending.erase(0, cut);
        return ready;
    };
    auto emit_token = [&](int32_t tid) -> bool {
        if (think_start_id >= 0 && tid == think_start_id) {
            in_think = true;
            ++generated;
            return true;
        }
        if (think_end_id >= 0 && tid == think_end_id) {
            in_think = false;
            ++generated;
            return true;
        }
        if (in_think) {
            ++generated;
            return !tokenizer_.is_eos(tid);
        }
        std::string piece = split_complete_utf8(tokenizer_.decode_token(tid));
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

        // Adaptive speculation:
        //  - Qwen4Exp with Layer-40 MTP: draft 1-2 tokens via native Layer-40 MTP head and verify
        //    in one batched trunk pass (amortizes 1.47 GB dense weights + shared experts 2-3x!).
        //  - Dense/other models: n-gram suffix drafting.
        const int want_draft = spec_draft_len(
            spec_accept_ema_.load(std::memory_order_relaxed), spec_skip_streak_);
        int32_t draft[3] = {-1, -1, -1};
        static const bool disable_ram_spec = (std::getenv("AGY_NO_RAM_SPEC") != nullptr &&
                                              std::atoi(std::getenv("AGY_NO_RAM_SPEC")) != 0);
        const bool can_qwen4_mtp =
            cfg_.is_qwen4 && qwen4_mtp_.loaded && !streaming_moe_ &&
            !qwen4_last_hc_.empty() &&
            (pos + 2 <= cfg_.max_ctx) &&
            (generated + 1 < sampler.max_tokens) &&
            (avail_ram_mb() == 0 || avail_ram_mb() >= 900);
        const bool can_qwen4_ram_spec =
            cfg_.is_qwen4 && streaming_moe_ && !expert_cache_.enabled() && !disable_ram_spec &&
            (pos + 2 <= cfg_.max_ctx) &&
            (generated + 1 < sampler.max_tokens);
        const bool can_qwen4_spec = can_qwen4_mtp || can_qwen4_ram_spec;
        int qwen4_draft_n = 0;
        if (can_qwen4_mtp && want_draft > 0) {
            const int max_mtp = std::min(2, std::min(want_draft, std::min(cfg_.max_ctx - pos - 1, sampler.max_tokens - generated - 1)));
            if (max_mtp >= 1) {
                std::vector<float> mtp_h1(static_cast<size_t>(cfg_.hc_mult * cfg_.n_embd));
                draft[0] = predict_qwen4_mtp_token(qwen4_last_hc_.data(), cur_tok, pos, (max_mtp >= 2) ? mtp_h1.data() : nullptr);
                if (draft[0] >= 0 && draft[0] < cfg_.vocab_size && !tokenizer_.is_eos(draft[0])) {
                    qwen4_draft_n = 1;
                    if (max_mtp >= 2) {
                        draft[1] = predict_qwen4_mtp_token(mtp_h1.data(), draft[0], pos + 1, nullptr);
                        if (draft[1] >= 0 && draft[1] < cfg_.vocab_size && !tokenizer_.is_eos(draft[1])) {
                            qwen4_draft_n = 2;
                        }
                    }
                }
            }
        } else if (can_qwen4_ram_spec && want_draft > 0) {
            // RAM-Only Self-Speculative Drafting (0 cold UFS flash reads!):
            // Draft up to 3 tokens using only RAM-resident dense weights + shared expert +
            // mincore()-hot experts, then rewind DeltaNet/PLE state and verify in one
            // flash-amortized batch pass!
            const int max_ram = std::min(3, std::min(want_draft, std::min(cfg_.max_ctx - pos - 1, sampler.max_tokens - generated - 1)));
            if (max_ram >= 1) {
                capture_recurrent_ckpt(draft_ckpt_, static_cast<size_t>(pos));
                ram_only_moe_ = true;
                int32_t d_in = cur_tok;
                for (int d = 0; d < max_ram; ++d) {
                    forward_token(d_in, pos + d, true);
                    int32_t best_id = 0;
                    float best_v = logits_[0];
                    for (size_t v = 1; v < V; ++v) {
                        if (logits_[v] > best_v) {
                            best_v = logits_[v];
                            best_id = static_cast<int32_t>(v);
                        }
                    }
                    if (best_id < 0 || best_id >= cfg_.vocab_size || tokenizer_.is_eos(best_id)) break;
                    draft[d] = best_id;
                    qwen4_draft_n = d + 1;
                    d_in = best_id;
                }
                ram_only_moe_ = false;
                restore_recurrent_ckpt(draft_ckpt_);
            }
        }
        const bool ngram_found =
            !cfg_.is_qwen4 &&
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
        const int draft_len = can_qwen4_spec ? qwen4_draft_n : want_draft;
        const bool have_draft = can_qwen4_spec
            ? (qwen4_draft_n > 0)
            : (ngram_found && want_draft > 0 &&
               (pos + want_draft + 1 <= cfg_.max_ctx) &&
               (generated + want_draft < sampler.max_tokens) &&
               draft_ok(want_draft));

        if (!have_draft) {
            if ((ngram_found && want_draft == 0 && draft_ok(1)) || (can_qwen4_spec && want_draft == 0)) {
                ++spec_skip_streak_;
            }
            forward_token(cur_tok, pos, true);
            cached_tokens_.push_back(cur_tok);
            ++pos;
            have_logits = true;
            continue;
        }
        const int accepted_before = spec_accepted;
        const int drafted_before = spec_drafted;

        if (spec_logits_.size() < V * 4) {
            spec_logits_.resize(V * 4);
        }
        int32_t batch_toks[4] = { cur_tok, draft[0], draft[1], draft[2] };
        const int hc_dim = cfg_.hc_mult * cfg_.n_embd;
        std::vector<float> spec_hc;
        RecurrentCheckpoint step_ckpts[3];
        if (can_qwen4_spec) {
            spec_hc.resize(static_cast<size_t>(draft_len + 1) * static_cast<size_t>(hc_dim));
            forward_batch_qwen4(batch_toks, pos, draft_len + 1, false, {},
                                spec_logits_.data(), spec_hc.data(), step_ckpts, draft_len);
        } else {
            forward_batch_logits(batch_toks, pos, draft_len + 1, spec_logits_.data());
        }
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
                    if (can_qwen4_spec) {
                        restore_recurrent_ckpt(step_ckpts[d]);
                        qwen4_last_hc_.assign(spec_hc.data() + static_cast<size_t>(d) * hc_dim,
                                              spec_hc.data() + static_cast<size_t>(d + 1) * hc_dim);
                    }
                    stop_loop = true;
                    break;
                }
                cached_tokens_.push_back(draft[d]);
                ++pos;
                if (generated >= sampler.max_tokens || pos >= cfg_.max_ctx) {
                    if (can_qwen4_spec && d + 1 < draft_len) {
                        restore_recurrent_ckpt(step_ckpts[d + 1]);
                    }
                    stop_loop = true;
                    break;
                }
            } else {
                if (can_qwen4_spec) {
                    restore_recurrent_ckpt(step_ckpts[d]);
                    qwen4_last_hc_.assign(spec_hc.data() + static_cast<size_t>(d) * hc_dim,
                                          spec_hc.data() + static_cast<size_t>(d + 1) * hc_dim);
                }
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
        if (can_qwen4_spec) {
            qwen4_last_hc_.assign(spec_hc.data() + static_cast<size_t>(draft_len) * hc_dim,
                                  spec_hc.data() + static_cast<size_t>(draft_len + 1) * hc_dim);
        }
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
        std::cerr << "[atmosphere-engine] Speculative "
                  << (cfg_.is_qwen4 ? (streaming_moe_ ? "Qwen4-RAM-Spec" : "Qwen4-MTP") : "N-gram")
                  << ": accepted " << spec_accepted
                  << "/" << spec_drafted << " (" << (100 * spec_accepted / spec_drafted) << "%)\n";
    }
    if (expert_cache_.enabled() && (expert_cache_.hits + expert_cache_.misses) > 0) {
        const uint64_t total_lu = expert_cache_.hits + expert_cache_.misses;
        std::cerr << "[atmosphere-engine] MoE expert cache: " << expert_cache_.hits
                  << "/" << total_lu << " hits (" << (100ULL * expert_cache_.hits / total_lu)
                  << "%), slots=" << expert_cache_.used << "/" << expert_cache_.max_slots
                  << " (" << (expert_cache_.budget_bytes >> 20) << " MB)\n";
    }
    if (moe_stat_total_ > 0) {
        const int eff_max_k = cfg_.active_moe_top_k();
        const double avg_k = (eff_max_k > 0)
                                 ? (static_cast<double>(moe_stat_ran_) * static_cast<double>(eff_max_k) /
                                    static_cast<double>(moe_stat_total_))
                                 : 0.0;
        const uint64_t hot_pct = (moe_stat_ran_ > 0) ? (100ULL * moe_stat_hot_ / moe_stat_ran_) : 0;
        const uint64_t pruned_pct = 100ULL * moe_stat_pruned_ / moe_stat_total_;
        char avg_buf[32];
        std::snprintf(avg_buf, sizeof(avg_buf), "%.1f", avg_k);
        std::cerr << "[atmosphere-engine] MoE adaptive routing: ran " << moe_stat_ran_
                  << "/" << moe_stat_total_ << " experts (avg " << avg_buf << "/layer, hot_ram="
                  << hot_pct << "%, cold_pruned=" << pruned_pct << "%)\n";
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

void TransformerModel::capture_recurrent_ckpt(RecurrentCheckpoint& dst, size_t pos) const {
    if (deltanet_states_.empty()) {
        dst.clear();
        return;
    }
    dst.pos = pos;
    dst.s_bf16.resize(deltanet_states_.size());
    dst.conv_state.resize(deltanet_states_.size());
    for (size_t l = 0; l < deltanet_states_.size(); ++l) {
        const auto& src = deltanet_states_[l];
        auto& dst_s = dst.s_bf16[l];
        dst_s.resize(src.s.size());
        for (size_t i = 0; i < src.s.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &src.s[i], sizeof(float));
            dst_s[i] = static_cast<uint16_t>(bits >> 16);
        }
        dst.conv_state[l] = src.conv_state;
    }
    dst.ple_buf = ple_state_.buf;
    dst.ple_tok_hist = ple_state_.tok_hist;
}

bool TransformerModel::restore_recurrent_ckpt(const RecurrentCheckpoint& src) {
    if (!src.valid() || src.s_bf16.size() != deltanet_states_.size()) return false;
    for (size_t l = 0; l < deltanet_states_.size(); ++l) {
        auto& dst = deltanet_states_[l];
        const auto& src_s = src.s_bf16[l];
        if (dst.s.size() == src_s.size()) {
            for (size_t i = 0; i < src_s.size(); ++i) {
                const uint32_t bits = static_cast<uint32_t>(src_s[i]) << 16;
                std::memcpy(&dst.s[i], &bits, sizeof(float));
            }
        }
        if (dst.conv_state.size() == src.conv_state[l].size()) {
            dst.conv_state = src.conv_state[l];
        }
    }
    ple_state_.buf = src.ple_buf;
    ple_state_.tok_hist = src.ple_tok_hist;
    return true;
}

bool TransformerModel::save_kv_snapshot(const std::string& path) const {
    // Attention-only v1 KV snapshot does not serialize DeltaNet/PLE recurrent states.
    if (cfg_.is_qwen4 || cached_tokens_.empty()) return false;
    KvSnapshotHeader hdr{0x564B4741u, 1u, model_sig_, static_cast<uint32_t>(cfg_.n_layers),
                         static_cast<uint32_t>(kv_blocks_per_pos_),
                         static_cast<uint32_t>(cached_tokens_.size()), 0u};
    return write_kv_snapshot_file(path, hdr, cached_tokens_, k_cache_, v_cache_);
}

void TransformerModel::save_kv_snapshot_async(const std::string& path) {
    if (cfg_.is_qwen4 || cached_tokens_.empty()) return;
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
    if (cfg_.is_qwen4) return 0;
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
