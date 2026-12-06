#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>

namespace agy {

namespace {

bool load_norm_vec(const GgufFile& gguf, const std::string& name, int expected, std::vector<float>& out) {
    const auto* tv = gguf.find_tensor(name);
    if (!tv) return false;
    out.resize(static_cast<size_t>(expected));
    dequantize_row(*tv, 0, out.data(), expected);
    return true;
}

} // namespace

bool TransformerModel::load(const std::string& gguf_path, int max_ctx, int n_threads, std::string& err) {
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
    cfg_.n_heads = static_cast<int>(gguf_.get_int(k("attention.head_count"), 0));
    cfg_.n_kv_heads = static_cast<int>(gguf_.get_int(k("attention.head_count_kv"), cfg_.n_heads));
    cfg_.head_dim = static_cast<int>(gguf_.get_int(k("attention.key_length"),
                                                   cfg_.n_heads > 0 ? cfg_.n_embd / cfg_.n_heads : 0));
    cfg_.n_ff = static_cast<int>(gguf_.get_int(k("feed_forward_length"), 0));
    cfg_.rms_eps = static_cast<float>(gguf_.get_float(k("attention.layer_norm_rms_epsilon"), 1e-6));
    cfg_.rope_freq_base = static_cast<float>(gguf_.get_float(k("rope.freq_base"), cfg_.is_gemma3 ? 1000000.0 : 1000000.0));
    cfg_.rope_local_freq_base = static_cast<float>(gguf_.get_float(k("rope.local_freq_base"), 10000.0));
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

    if (!load_norm_vec(gguf_, "output_norm.weight", cfg_.n_embd, output_norm_)) {
        err = "Missing output_norm.weight";
        return false;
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
            err = "Missing " + p + "ffn_norm.weight";
            return false;
        }
        load_norm_vec(gguf_, p + "post_ffw_norm.weight", cfg_.n_embd, lw.post_ffn_norm);
        load_norm_vec(gguf_, p + "attn_q_norm.weight", cfg_.head_dim, lw.q_norm);
        load_norm_vec(gguf_, p + "attn_k_norm.weight", cfg_.head_dim, lw.k_norm);

        lw.wq = gguf_.require_tensor(p + "attn_q.weight", err);
        lw.wk = gguf_.require_tensor(p + "attn_k.weight", err);
        lw.wv = gguf_.require_tensor(p + "attn_v.weight", err);
        lw.wo = gguf_.require_tensor(p + "attn_output.weight", err);
        lw.w_gate = gguf_.require_tensor(p + "ffn_gate.weight", err);
        lw.w_up   = gguf_.require_tensor(p + "ffn_up.weight", err);
        lw.w_down = gguf_.require_tensor(p + "ffn_down.weight", err);
        if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.w_gate || !lw.w_up || !lw.w_down) {
            return false;
        }
    }

    // Allocate Q8_0 KV cache (4x smaller than FP32, FP32 scale prevents Gemma-3 FP16 overflow)
    kv_dim_ = cfg_.n_kv_heads * cfg_.head_dim;
    kv_blocks_per_pos_ = kv_dim_ / 32;
    k_cache_.assign(static_cast<size_t>(cfg_.n_layers),
                    std::vector<BlockQ8_0_F32>(static_cast<size_t>(cfg_.max_ctx) * kv_blocks_per_pos_));
    v_cache_.assign(static_cast<size_t>(cfg_.n_layers),
                    std::vector<BlockQ8_0_F32>(static_cast<size_t>(cfg_.max_ctx) * kv_blocks_per_pos_));
    cached_tokens_.clear();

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

    pool_ = std::make_unique<ThreadPool>(n_threads);
    return true;
}

void TransformerModel::forward_token(int32_t token_id, int pos, bool compute_logits) {
    if (token_id < 0 || token_id >= cfg_.vocab_size) token_id = 0;
    dequantize_row(*tok_embd_, token_id, x_.data(), cfg_.n_embd);
    if (cfg_.embd_scale != 1.0f) {
        for (int i = 0; i < cfg_.n_embd; ++i) x_[i] *= cfg_.embd_scale;
    }

    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const int head_blocks = cfg_.head_dim / 32;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        const bool is_global = !cfg_.is_gemma3 || ((l + 1) % cfg_.global_layer_period == 0);
        const float rope_base = (cfg_.is_gemma3 && !is_global) ? cfg_.rope_local_freq_base : cfg_.rope_freq_base;

        // 1. Pre-attention RMSNorm + quantize once for Q, K, V
        rms_norm(xb_.data(), x_.data(), lw.attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);

        matvec(*pool_, *lw.wq, xb_.data(), q8_buf_.data(), q_.data(), q_dim, cfg_.n_embd);
        matvec(*pool_, *lw.wk, xb_.data(), q8_buf_.data(), k_.data(), kv_dim_, cfg_.n_embd);
        matvec(*pool_, *lw.wv, xb_.data(), q8_buf_.data(), v_.data(), kv_dim_, cfg_.n_embd);

        // 2. Per-head Q/K RMSNorm (Qwen3 & Gemma-3) + RoPE
        for (int h = 0; h < cfg_.n_heads; ++h) {
            float* qh = q_.data() + h * cfg_.head_dim;
            if (!lw.q_norm.empty()) rms_norm(qh, qh, lw.q_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox(qh, cfg_.head_dim, pos, rope_base);
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            float* kh = k_.data() + h * cfg_.head_dim;
            if (!lw.k_norm.empty()) rms_norm(kh, kh, lw.k_norm.data(), cfg_.head_dim, cfg_.rms_eps, cfg_.rms_add_one);
            apply_rope_neox(kh, cfg_.head_dim, pos, rope_base);
        }

        // 3. Store quantized K, V into Q8_0 KV Cache
        BlockQ8_0_F32* kc_pos = k_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_;
        BlockQ8_0_F32* vc_pos = v_cache_[l].data() + static_cast<size_t>(pos) * kv_blocks_per_pos_;
        quantize_row_q8_0(k_.data(), kc_pos, kv_dim_);
        quantize_row_q8_0(v_.data(), vc_pos, kv_dim_);

        // 4. Multi-Head GQA Attention (parallel across heads)
        const int t_start = (!is_global && cfg_.sliding_window > 0 && pos >= cfg_.sliding_window)
                            ? (pos - cfg_.sliding_window + 1) : 0;
        const int t_len = pos - t_start + 1;

        pool_->parallel_for(cfg_.n_heads, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                const float* qh = q_.data() + h * cfg_.head_dim;
                const int kvh = h / gqa_ratio;
                float* att_h = att_.data() + static_cast<size_t>(h) * cfg_.max_ctx;

                for (int t = t_start; t <= pos; ++t) {
                    const BlockQ8_0_F32* kt = k_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                    float dot = 0.0f;
                    for (int b = 0; b < head_blocks; ++b) {
                        const float* qb = qh + b * 32;
                        const float d = kt[b].d;
                        float bs = 0.0f;
                        for (int j = 0; j < 32; ++j) bs += qb[j] * static_cast<float>(kt[b].qs[j]);
                        dot += bs * d;
                    }
                    att_h[t - t_start] = dot * attn_scale;
                }
                softmax_inplace(att_h, t_len);

                float* out_h = xb_.data() + h * cfg_.head_dim;
                std::memset(out_h, 0, static_cast<size_t>(cfg_.head_dim) * sizeof(float));
                for (int t = t_start; t <= pos; ++t) {
                    const float a = att_h[t - t_start];
                    const BlockQ8_0_F32* vt = v_cache_[l].data() + static_cast<size_t>(t) * kv_blocks_per_pos_ + kvh * head_blocks;
                    for (int b = 0; b < head_blocks; ++b) {
                        const float ad = a * vt[b].d;
                        float* ob = out_h + b * 32;
                        for (int j = 0; j < 32; ++j) ob[j] += ad * static_cast<float>(vt[b].qs[j]);
                    }
                }
            }
        });

        // 5. Output projection + optional Gemma-3 post-attention norm + residual
        quantize_row_q8_0(xb_.data(), q8_buf_.data(), q_dim);
        matvec(*pool_, *lw.wo, xb_.data(), q8_buf_.data(), xb2_.data(), cfg_.n_embd, q_dim);
        if (!lw.post_attn_norm.empty()) {
            rms_norm(xb2_.data(), xb2_.data(), lw.post_attn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        for (int i = 0; i < cfg_.n_embd; ++i) x_[i] += xb2_[i];

        // 6. FFN: RMSNorm -> Gate & Up -> SwiGLU/GeGLU -> Down -> optional Gemma-3 post-FFN norm -> residual
        rms_norm(xb_.data(), x_.data(), lw.ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
        matvec(*pool_, *lw.w_gate, xb_.data(), q8_buf_.data(), h1_.data(), cfg_.n_ff, cfg_.n_embd);
        matvec(*pool_, *lw.w_up,   xb_.data(), q8_buf_.data(), h2_.data(), cfg_.n_ff, cfg_.n_embd);

        if (cfg_.use_geglu) {
            geglu_mul(h1_.data(), h2_.data(), cfg_.n_ff);
        } else {
            silu_mul(h1_.data(), h2_.data(), cfg_.n_ff);
        }

        quantize_row_q8_0(h1_.data(), q8_buf_.data(), cfg_.n_ff);
        matvec(*pool_, *lw.w_down, h1_.data(), q8_buf_.data(), xb2_.data(), cfg_.n_embd, cfg_.n_ff);
        if (!lw.post_ffn_norm.empty()) {
            rms_norm(xb2_.data(), xb2_.data(), lw.post_ffn_norm.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        }
        for (int i = 0; i < cfg_.n_embd; ++i) x_[i] += xb2_[i];
    }

    if (compute_logits) {
        rms_norm(xb_.data(), x_.data(), output_norm_.data(), cfg_.n_embd, cfg_.rms_eps, cfg_.rms_add_one);
        quantize_row_q8_0(xb_.data(), q8_buf_.data(), cfg_.n_embd);
        matvec(*pool_, *output_weight_, xb_.data(), q8_buf_.data(), logits_.data(), cfg_.vocab_size, cfg_.n_embd);
    }
}

int32_t TransformerModel::sample_logits(const SamplerConfig& sc) {
    const int V = cfg_.vocab_size;
    if (sc.temperature <= 1e-4f) {
        return static_cast<int32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
    }

    // Top-K selection
    const int k = std::clamp(sc.top_k, 1, V);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(V));
    const float inv_t = 1.0f / sc.temperature;
    for (int i = 0; i < V; ++i) {
        float v = logits_[i];
        if (std::isfinite(v)) cand.emplace_back(v * inv_t, i);
    }
    if (cand.empty()) return 0;
    if (static_cast<int>(cand.size()) > k) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(k));
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = cand[0].first;
    double sum = 0.0;
    std::vector<float> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(cand[i].first - max_l);
        sum += probs[i];
    }
    double cum = 0.0;
    size_t cutoff = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] /= static_cast<float>(sum);
        cum += probs[i];
        if (cum >= sc.top_p) {
            cutoff = i + 1;
            break;
        }
    }

    static thread_local std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, static_cast<float>(cum));
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[0].second;
}

int TransformerModel::generate(const std::vector<ChatMessage>& messages,
                               const SamplerConfig& sampler,
                               const std::function<bool(const std::string& piece)>& on_token) {
    std::vector<int32_t> prompt = tokenizer_.format_chat(messages, cfg_.arch);
    if (prompt.empty()) return 0;
    const int max_prompt = std::max(1, cfg_.max_ctx - 64);
    if (static_cast<int>(prompt.size()) > max_prompt) {
        prompt.erase(prompt.begin(), prompt.end() - max_prompt);
    }

    // Prefix KV-cache reuse: find longest matching prefix with cached_tokens_
    size_t common = 0;
    while (common < prompt.size() && common < cached_tokens_.size() &&
           prompt[common] == cached_tokens_[common]) {
        ++common;
    }
    // Always re-evaluate at least the last prompt token so logits_ are populated
    if (common == prompt.size() && common > 0) --common;

    cached_tokens_.resize(common);
    for (size_t i = common; i < prompt.size(); ++i) {
        const bool need_logits = (i + 1 == prompt.size());
        forward_token(prompt[i], static_cast<int>(i), need_logits);
        cached_tokens_.push_back(prompt[i]);
    }

    int pos = static_cast<int>(prompt.size());
    int generated = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int step = 0; step < sampler.max_tokens && pos < cfg_.max_ctx; ++step) {
        int32_t next_id = sample_logits(sampler);
        if (tokenizer_.is_eos(next_id)) break;

        std::string piece = tokenizer_.decode_token(next_id);
        ++generated;
        if (!piece.empty()) {
            if (!on_token(piece)) break;
        }
        forward_token(next_id, pos, true);
        cached_tokens_.push_back(next_id);
        ++pos;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    if (generated > 0 && secs > 1e-4) {
        last_tok_per_sec_ = static_cast<double>(generated) / secs;
    }
    return generated;
}

} // namespace agy
