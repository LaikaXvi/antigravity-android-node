#pragma once

#include "agentic_fsm.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "opencl_backend.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace agy {

struct SamplerConfig {
    float temperature = 0.7f;
    int top_k = 64;
    float top_p = 0.95f;
    float repeat_penalty = 1.08f;
    float min_p = 0.0f;              // relative probability floor (0 disables)
    float frequency_penalty = 0.0f;  // subtract alpha * generated-count
    float presence_penalty = 0.0f;   // subtract beta once per generated token type
    int max_tokens = 512;
    int pinned_head_tokens = 512;
    // Native OpenAI tool protocol: request carried `tools` (and choice != none).
    // The interceptor diverts trained tool-call markup out of the content
    // stream into structured tool_call events instead of compat text tags.
    bool native_tools = false;
    std::vector<std::string> tool_names;
    AgyGrammarMode grammar_mode = AgyGrammarMode::NONE;
    std::vector<std::string> stop;
    std::string assistant_prefill;
};

// --- Sampler helpers (pure, unit-tested in tests/sampler_test.cpp) --------
struct GeneratedTokenCount {
    int32_t id = 0;
    int count = 0;         // occurrences in the whole generated span
    int recent_count = 0;  // occurrences within the trailing recent window
};

// Count occurrences of each token in toks[0..n), tracking the trailing
// `recent_window` tokens separately (repeat-penalty scope). Writes up to
// `cap` unique entries to out (first-seen order); returns the unique count
// (truncated at cap).
inline size_t count_generated_tokens(const int32_t* toks, size_t n, size_t recent_window,
                                     GeneratedTokenCount* out, size_t cap) {
    const size_t recent_start = (n > recent_window) ? (n - recent_window) : 0;
    size_t uniq = 0;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = toks[i];
        size_t k = 0;
        while (k < uniq && out[k].id != tid) ++k;
        if (k == uniq) {
            if (uniq >= cap) continue;
            out[uniq++] = GeneratedTokenCount{tid, 1, (i >= recent_start) ? 1 : 0};
        } else {
            out[k].count += 1;
            if (i >= recent_start) out[k].recent_count += 1;
        }
    }
    return uniq;
}

inline float penalize_logit(float orig, const GeneratedTokenCount& c,
                            float frequency_penalty, float presence_penalty,
                            float repeat_penalty) {
    float adj = orig;
    if (frequency_penalty != 0.0f) adj -= frequency_penalty * static_cast<float>(c.count);
    if (presence_penalty != 0.0f) adj -= presence_penalty;
    if (repeat_penalty > 1.001f && c.recent_count > 0) {
        adj = (adj > 0.0f) ? (adj / repeat_penalty) : (adj * repeat_penalty);
    }
    return adj;
}

// Nucleus (top_p) + min_p cutoff over normalized probabilities sorted in
// descending order. Returns the kept prefix length; cum_out receives the
// probability mass of the kept prefix (the sampling range).
inline size_t sampler_cutoff(const float* probs_desc, size_t n, float top_p,
                             float min_p, double& cum_out) {
    cum_out = 0.0;
    if (n == 0) return 0;
    const float thresh = (min_p > 0.0f) ? probs_desc[0] * min_p : 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (i > 0 && min_p > 0.0f && probs_desc[i] < thresh) return i;
        cum_out += static_cast<double>(probs_desc[i]);
        if (cum_out >= static_cast<double>(top_p)) return i + 1;
    }
    return n;
}

struct ModelConfig {
    std::string arch;
    bool is_gemma = false;
    bool is_gemma3 = false;
    bool is_qwen4 = false;
    bool rms_add_one = false;
    bool use_geglu = false;
    float embd_scale = 1.0f;

    int n_embd = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int n_rot = 0; // partial RoPE dimension count (equals head_dim when full RoPE)
    int n_ff = 0;
    int vocab_size = 0;
    int max_ctx = 2048;

    float rms_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    float rope_local_freq_base = 10000.0f;
    float rope_global_scale = 1.0f;
    int sliding_window = 0;
    int global_layer_period = 6; // Gemma-3: every 6th layer is global attention

    // Mixture-of-Experts (MoE) metadata (0 for dense models)
    int n_expert = 0;
    int n_expert_used = 0;
    int moe_top_k_cap = 0; // optional cap (0 = use full n_expert_used; e.g. 6 or 4 for faster UFS streaming)
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    float expert_weights_scale = 1.0f;
    int active_moe_top_k() const {
        if (n_expert <= 0) return 0;
        int k = std::max(1, std::min(n_expert_used, n_expert));
        if (moe_top_k_cap > 0) k = std::min(k, moe_top_k_cap);
        return k;
    }

    // Qwen4 Hyper-Connections & Gated DeltaNet metadata
    int hc_mult = 1;
    int hc_low_rank = 0;
    int ssm_conv_kernel = 4;
    int ssm_d_inner = 0;
    int ssm_d_state = 0;
    int ssm_dt_rank = 0;
    int ssm_n_group = 0;

    // Qwen4 Per-Layer N-Gram Hash Embedding (PLE) metadata
    int ple_layer = -1;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = 0;
    int ple_n_embd = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
};

struct GatedDeltaNetState {
    int n_heads = 0;
    int num_k_heads = 0;
    int head_dim = 0;
    int conv_kernel = 0;
    int conv_channels = 0;
    // Recurrent state matrix S: [n_heads * head_dim * head_dim]
    std::vector<float> s;
    // Causal 1D depthwise conv history: [(conv_kernel - 1) * conv_channels]
    std::vector<float> conv_state;
    void init(int v_heads, int dim, int k_heads = 0, int conv_k = 0, int conv_ch = 0) {
        n_heads = v_heads;
        num_k_heads = (k_heads > 0) ? k_heads : v_heads;
        head_dim = dim;
        conv_kernel = conv_k;
        conv_channels = conv_ch;
        s.assign(static_cast<size_t>(v_heads) * static_cast<size_t>(dim) * static_cast<size_t>(dim), 0.0f);
        if (conv_k > 1 && conv_ch > 0) {
            conv_state.assign(static_cast<size_t>(conv_k - 1) * static_cast<size_t>(conv_ch), 0.0f);
        } else {
            conv_state.clear();
        }
    }
    void reset() {
        std::fill(s.begin(), s.end(), 0.0f);
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
    }
};

struct PleConvState {
    int hist = 0;
    int hc_dim = 0;
    std::vector<float> buf;        // [hist * hc_dim], oldest-first
    std::vector<int32_t> tok_hist; // sequence token history for n-gram hash
    void init(int h, int dim) {
        hist = std::max(0, h);
        hc_dim = std::max(0, dim);
        buf.assign(static_cast<size_t>(hist) * static_cast<size_t>(hc_dim), 0.0f);
        tok_hist.clear();
    }
    void reset() {
        std::fill(buf.begin(), buf.end(), 0.0f);
        tok_hist.clear();
    }
};

struct LayerWeights {
    std::vector<float> attn_norm;
    std::vector<float> post_attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> post_ffn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;

    // Qwen4 4-way Hyper-Connections
    std::vector<float> hc_attn_norm;
    const TensorView* hc_attn_down = nullptr;
    const TensorView* hc_attn_up = nullptr;
    const TensorView* hc_attn_inject = nullptr;
    const TensorView* hc_attn_down_inject = nullptr;
    std::vector<float> hc_ffn_norm;
    const TensorView* hc_ffn_down = nullptr;
    const TensorView* hc_ffn_up = nullptr;
    const TensorView* hc_ffn_inject = nullptr;
    const TensorView* hc_ffn_down_inject = nullptr;

    bool has_gated_q = false; // Qwen4 full-attn packs [Q, gate] per head in wq
    const TensorView* wq = nullptr;
    const TensorView* wk = nullptr;
    const TensorView* wv = nullptr;
    const TensorView* wo = nullptr;
    const TensorView* w_gate = nullptr;
    const TensorView* w_up = nullptr;
    const TensorView* w_down = nullptr;

    // Optional MoE routed & shared expert tensors (used when cfg_.n_expert > 0)
    const TensorView* ffn_gate_inp = nullptr;
    const TensorView* ffn_gate_exps = nullptr;
    const TensorView* ffn_up_exps = nullptr;
    const TensorView* ffn_gate_up_exps = nullptr; // fused [gate, up] experts
    const TensorView* ffn_down_exps = nullptr;
    const TensorView* ffn_gate_inp_shexp = nullptr; // shared expert sigmoid gate
    const TensorView* ffn_gate_shexp = nullptr;
    const TensorView* ffn_up_shexp = nullptr;
    const TensorView* ffn_down_shexp = nullptr;

    // Optional Gated DeltaNet linear-attention tensors (Qwen3.5/3.6/4 hybrid layers)
    bool is_deltanet = false;
    const TensorView* ssm_in = nullptr;
    const TensorView* wqkv_z = nullptr;     // blk.L.attn_qkv_gate.weight
    const TensorView* wqkv = nullptr;       // blk.L.attn_qkv.weight
    const TensorView* wqkv_gate = nullptr;  // blk.L.attn_gate.weight
    const TensorView* ssm_beta_alpha = nullptr; // blk.L.ssm_beta_alpha.weight
    const TensorView* ssm_beta = nullptr;   // blk.L.ssm_beta.weight
    const TensorView* ssm_alpha = nullptr;  // blk.L.ssm_alpha.weight
    const TensorView* ssm_out = nullptr;
    const TensorView* ssm_a = nullptr;
    const TensorView* ssm_dt = nullptr;
    const TensorView* ssm_conv1d = nullptr;
    std::vector<float> ssm_a_vec;
    std::vector<float> ssm_dt_vec;
    std::vector<float> ssm_norm_vec;
    std::vector<float> ssm_conv1d_vec;

    // Optional Qwen4 PLE (Per-Layer N-Gram Hash Embedding) tensors
    const TensorView* ple_key = nullptr;
    const TensorView* ple_value = nullptr;
    std::vector<float> ple_norm_key;
    std::vector<float> ple_norm_query;
    std::vector<float> ple_norm_conv;
    std::vector<float> ple_conv1d;
};

class TransformerModel {
public:
    TransformerModel() = default;
    ~TransformerModel();

    bool load(const std::string& gguf_path, int max_ctx, int n_threads, int gpu_layers, std::string& err, int gpu_budget_mb = 0);

    int generate(const std::vector<ChatMessage>& messages,
                 const SamplerConfig& sampler,
                 const std::function<bool(const std::string& piece)>& on_token,
                 const std::function<bool()>& should_abort = nullptr,
                 const std::function<void(const std::string& status, const std::string& phase_json)>& on_progress = nullptr,
                 const std::function<bool(const ToolCallEvent& ev)>& on_tool_call = nullptr);

    const ModelConfig& config() const { return cfg_; }
    void set_moe_top_k_cap(int k) { cfg_.moe_top_k_cap = std::max(0, k); }
    double last_tok_per_sec() const { return last_tok_per_sec_.load(std::memory_order_relaxed); }
    // EMA of speculative-draft acceptance (0..1), surfaced on /health so the
    // harness can see whether speculation is earning its keep on this model.
    double spec_accept_rate() const { return spec_accept_ema_.load(std::memory_order_relaxed); }
    int gpu_layers_loaded() const { return gpu_layers_loaded_; }
    std::string gpu_device_name() const { return cl_.is_ready() ? cl_.device_name() : ""; }
    size_t cached_token_count() const { return cached_tokens_.size(); }

    bool save_kv_snapshot(const std::string& path) const;
    // Copies KV state, then writes on a detached thread. The sync version
    // blocked the single-threaded server for ~100ms-1s (and ~150 MB of SSD
    // writes) after EVERY turn. Copy-first makes the async version safe to
    // call right before a new generation overwrites the live cache.
    void save_kv_snapshot_async(const std::string& path);
    int load_kv_snapshot(const std::string& path);

private:
    GgufFile gguf_;
    Tokenizer tokenizer_;
    ModelConfig cfg_;
    uint64_t model_sig_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    OpenClBackend cl_;
    int gpu_layers_loaded_ = 0;
    bool streaming_moe_ = false;

    const TensorView* tok_embd_ = nullptr;
    const TensorView* output_weight_ = nullptr;
    const TensorView* ngram_embd_ = nullptr;  // Qwen4 20B on-disk n-gram table (mmap row lookup)
    float per_layer_embd_scale_ = 1.0f;
    const TensorView* mtp_norm_ = nullptr;    // Qwen3.6/4 Multi-Token Prediction head
    const TensorView* mtp_fc_ = nullptr;
    const TensorView* mtp_lm_head_ = nullptr;
    std::vector<float> output_norm_;
    std::vector<float> hc_head_norm_;
    const TensorView* hc_head_down_ = nullptr;
    const TensorView* hc_head_up_ = nullptr;
    std::vector<LayerWeights> layers_;

    // Quantized Q8_0 KV Cache: [layer][pos * kv_dim_blocks] (grown lazily in 256-token chunks)
    int kv_dim_ = 0;
    int kv_blocks_per_pos_ = 0;
    int kv_cap_ = 0;
    std::vector<std::vector<BlockQ8_0_F32>> k_cache_;
    std::vector<std::vector<BlockQ8_0_F32>> v_cache_;
    std::vector<GatedDeltaNetState> deltanet_states_;
    PleConvState ple_state_;
    std::vector<int32_t> cached_tokens_;

    // Compact BF16 checkpoint of Qwen4 DeltaNet + PLE recurrent state captured at the end of
    // each prefill (~33 MB for 30 layers). If a subsequent turn's history diverges slightly
    // (e.g. trimmed whitespace or cancelled turn), we roll back to this checkpoint instead of
    // wiping the entire KV cache to 0 and re-prefilling the whole conversation.
    struct RecurrentCheckpoint {
        size_t pos = 0;
        std::vector<std::vector<uint16_t>> s_bf16;
        std::vector<std::vector<float>> conv_state;
        std::vector<float> ple_buf;
        std::vector<int32_t> ple_tok_hist;
        void clear() {
            pos = 0;
            s_bf16.clear();
            conv_state.clear();
            ple_buf.clear();
            ple_tok_hist.clear();
        }
        bool valid() const { return pos > 0 && !s_bf16.empty(); }
    };
    RecurrentCheckpoint recr_ckpt_;
    RecurrentCheckpoint prefix_ckpt_;
    void capture_recurrent_ckpt(RecurrentCheckpoint& dst, size_t pos) const;
    bool restore_recurrent_ckpt(const RecurrentCheckpoint& src);

    // Fixed-budget in-RAM frequency-aware LRU cache for streaming MoE expert slices.
    // Keeps Zipf-hot experts pinned in RAM and drops cold pread pages from kernel page cache
    // so always-active dense weights + lm_head stay resident.
    struct MoEExpertCache {
        struct Slot {
            uint64_t key = UINT64_MAX;
            uint32_t pin_gen = 0;
            uint16_t freq = 0;
            int prev = -1;
            int next = -1;
            std::vector<uint8_t> buf;
            size_t off1 = 0;
            size_t off2 = 0;
        };
        std::vector<Slot> slots;
        std::unordered_map<uint64_t, int> map;
        int head = -1; // most recently used
        int tail = -1; // least recently used
        int used = 0;
        uint32_t gen = 1;
        size_t max_slots = 0;
        size_t budget_bytes = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;

        bool enabled() const { return max_slots > 0; }
        void clear() {
            slots.clear();
            map.clear();
            head = tail = -1;
            used = 0;
            gen = 1;
            max_slots = 0;
            budget_bytes = 0;
            hits = misses = 0;
        }
        void init(size_t budget, size_t expert_bytes) {
            clear();
            if (budget == 0 || expert_bytes == 0) return;
            size_t n = budget / expert_bytes;
            if (n < 16) return;
            max_slots = n;
            budget_bytes = n * expert_bytes;
            slots.resize(n);
            map.reserve(n * 2);
        }
        void next_gen() { ++gen; if (gen == 0) gen = 1; }
        void touch_front(int s) {
            if (s == head) return;
            if (slots[s].prev >= 0) slots[slots[s].prev].next = slots[s].next;
            if (slots[s].next >= 0) slots[slots[s].next].prev = slots[s].prev;
            if (tail == s) tail = slots[s].prev;
            slots[s].prev = -1;
            slots[s].next = head;
            if (head >= 0) slots[head].prev = s;
            head = s;
            if (tail < 0) tail = s;
        }
        int pick_evict_slot() {
            // Scan up to 8 LRU tail candidates and evict the lowest-frequency unpinned slot
            // while gently aging skipped hot slots (protects Zipf-hot MoE experts from thrashing).
            int cur = tail;
            int best = -1;
            uint16_t best_freq = UINT16_MAX;
            int checked = 0;
            while (cur >= 0 && checked < 8) {
                if (slots[cur].pin_gen != gen) {
                    if (slots[cur].freq < best_freq) {
                        best_freq = slots[cur].freq;
                        best = cur;
                        if (best_freq == 0) break;
                    }
                    ++checked;
                }
                cur = slots[cur].prev;
            }
            if (best < 0) best = tail;
            // Age skipped hot candidates toward eviction over time
            cur = tail;
            int aged = 0;
            while (cur >= 0 && aged < checked) {
                if (cur != best && slots[cur].pin_gen != gen && slots[cur].freq > 0) {
                    --slots[cur].freq;
                }
                if (slots[cur].pin_gen != gen) ++aged;
                cur = slots[cur].prev;
            }
            return best;
        }
        bool contains(int layer_idx, int expert_id) const {
            if (max_slots == 0) return false;
            const uint64_t k = (static_cast<uint64_t>(layer_idx) << 20) | static_cast<uint64_t>(expert_id);
            return map.find(k) != map.end();
        }
        // Lookup or reserve a slot for async parallel pread. Returns slot index (or -1 if disabled).
        // Sets out_hit=true if already resident in RAM (pointers already valid).
        int reserve_slot(int layer_idx, int expert_id, size_t b0, size_t b1, size_t b2, bool& out_hit) {
            out_hit = false;
            if (max_slots == 0) return -1;
            const uint64_t k = (static_cast<uint64_t>(layer_idx) << 20) | static_cast<uint64_t>(expert_id);
            auto it = map.find(k);
            if (it != map.end()) {
                const int s = it->second;
                slots[s].pin_gen = gen;
                if (slots[s].freq < 15) ++slots[s].freq;
                touch_front(s);
                ++hits;
                out_hit = true;
                return s;
            }
            ++misses;
            int s = -1;
            if (used < static_cast<int>(max_slots)) {
                s = used++;
                slots[s].prev = -1;
                slots[s].next = head;
                if (head >= 0) slots[head].prev = s;
                head = s;
                if (tail < 0) tail = s;
            } else {
                s = pick_evict_slot();
                if (slots[s].key != UINT64_MAX) map.erase(slots[s].key);
                touch_front(s);
            }
            const size_t total = b0 + b1 + b2;
            if (slots[s].buf.size() < total) slots[s].buf.resize(total);
            slots[s].key = k;
            slots[s].pin_gen = gen;
            slots[s].freq = 1;
            slots[s].off1 = b0;
            slots[s].off2 = b0 + b1;
            map[k] = s;
            return s;
        }
        void invalidate_slot(int s) {
            if (s < 0 || s >= static_cast<int>(slots.size())) return;
            if (slots[s].key != UINT64_MAX) {
                map.erase(slots[s].key);
                slots[s].key = UINT64_MAX;
                slots[s].freq = 0;
            }
        }
        void bind_slot(int s, bool fused_gu, TensorView* gue, TensorView* ge, TensorView* ue, TensorView* de) const {
            if (s < 0 || s >= static_cast<int>(slots.size())) return;
            const uint8_t* base = slots[s].buf.data();
            if (fused_gu) {
                if (gue) gue->data = base;
                if (de)  de->data  = base + slots[s].off1;
            } else {
                if (ge) ge->data = base;
                if (ue) ue->data = base + slots[s].off1;
                if (de) de->data = base + slots[s].off2;
            }
        }
        // Synchronous single-expert resolve (used by prefill batch path).
        void resolve(const GgufFile& gguf, int layer_idx, int expert_id,
                     bool fused_gu,
                     TensorView* gue, TensorView* ge, TensorView* ue, TensorView* de) {
            if (max_slots == 0) return;
            const size_t b0 = fused_gu ? (gue ? gue->nbytes : 0) : (ge ? ge->nbytes : 0);
            const size_t b1 = fused_gu ? (de  ? de->nbytes  : 0) : (ue ? ue->nbytes : 0);
            const size_t b2 = fused_gu ? 0                       : (de ? de->nbytes : 0);
            bool hit = false;
            const int s = reserve_slot(layer_idx, expert_id, b0, b1, b2, hit);
            if (s < 0) return;
            if (hit) {
                bind_slot(s, fused_gu, gue, ge, ue, de);
                return;
            }
            uint8_t* base = slots[s].buf.data();
            bool ok = true;
            if (fused_gu) {
                if (gue && b0 > 0) { ok = ok && gguf.pread_tensor_slice(gue->offset, base, b0); gguf.evict_data_range(gue->offset, b0); }
                if (de  && b1 > 0) { ok = ok && gguf.pread_tensor_slice(de->offset,  base + b0, b1); gguf.evict_data_range(de->offset, b1); }
            } else {
                if (ge && b0 > 0) { ok = ok && gguf.pread_tensor_slice(ge->offset, base, b0); gguf.evict_data_range(ge->offset, b0); }
                if (ue && b1 > 0) { ok = ok && gguf.pread_tensor_slice(ue->offset, base + b0, b1); gguf.evict_data_range(ue->offset, b1); }
                if (de && b2 > 0) { ok = ok && gguf.pread_tensor_slice(de->offset, base + b0 + b1, b2); gguf.evict_data_range(de->offset, b2); }
            }
            if (ok) {
                bind_slot(s, fused_gu, gue, ge, ue, de);
            } else {
                invalidate_slot(s);
            }
        }
    };
    MoEExpertCache expert_cache_;

    // Lightweight unpinned I/O thread pool for parallel UFS pread() (Queue Depth 4-8)
    // overlapping with big-core NEON compute (runs on idle efficiency cores on big.LITTLE SoCs).
    struct MoEIoPool {
        static constexpr int kMaxJobs = 32;
        struct Job {
            const GgufFile* gguf = nullptr;
            uint64_t off0 = 0, off1 = 0, off2 = 0;
            size_t b0 = 0, b1 = 0, b2 = 0;
            uint8_t* dst = nullptr;
            std::atomic<int> state{0}; // 0=pending, 1=ok, -1=err
        };
        Job jobs[kMaxJobs];
        std::vector<std::thread> workers;
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        uint64_t wave_id = 0;
        int total_jobs = 0;
        std::atomic<int> next_job{0};
        bool stopping = false;

        ~MoEIoPool() { stop(); }
        bool active() const { return !workers.empty(); }
        void start(int n_threads) {
            if (!workers.empty() || n_threads <= 0) return;
            stopping = false;
            workers.reserve(static_cast<size_t>(n_threads));
            for (int t = 0; t < n_threads; ++t) {
                workers.emplace_back([this]() {
                    uint64_t my_wave = 0;
                    for (;;) {
                        int n = 0;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() { return stopping || wave_id != my_wave; });
                            if (stopping) return;
                            my_wave = wave_id;
                            n = total_jobs;
                        }
                        for (;;) {
                            const int idx = next_job.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n) break;
                            Job& j = jobs[idx];
                            bool ok = true;
                            if (j.gguf && j.dst) {
                                if (j.b0 > 0) ok = ok && j.gguf->copy_tensor_slice(j.off0, j.dst, j.b0);
                                if (j.b1 > 0) ok = ok && j.gguf->copy_tensor_slice(j.off1, j.dst + j.b0, j.b1);
                                if (j.b2 > 0) ok = ok && j.gguf->copy_tensor_slice(j.off2, j.dst + j.b0 + j.b1, j.b2);
                            } else if (j.gguf && !j.dst) {
                                // Zero-copy mmap async warmup mode: parallel MADV_WILLNEED across threads (QD=4)
                                if (j.b0 > 0) j.gguf->warmup_data_range(j.off0, j.b0);
                                if (j.b1 > 0) j.gguf->warmup_data_range(j.off1, j.b1);
                                if (j.b2 > 0) j.gguf->warmup_data_range(j.off2, j.b2);
                            } else {
                                ok = false;
                            }
                            j.state.store(ok ? 1 : -1, std::memory_order_release);
                            {
                                std::lock_guard<std::mutex> lk(mu);
                            }
                            cv_done.notify_all();
                        }
                    }
                });
            }
        }
        void stop() {
            if (workers.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stopping = true;
            }
            cv_work.notify_all();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
            workers.clear();
        }
        void launch_wave(int n) {
            {
                std::lock_guard<std::mutex> lk(mu);
                total_jobs = n;
                next_job.store(0, std::memory_order_relaxed);
                ++wave_id;
            }
            cv_work.notify_all();
        }
        int wait_job(int idx) {
            int st = jobs[idx].state.load(std::memory_order_acquire);
            if (st != 0) return st;
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return jobs[idx].state.load(std::memory_order_acquire) != 0; });
            return jobs[idx].state.load(std::memory_order_acquire);
        }
    };
    MoEIoPool moe_io_;
    bool ram_only_moe_ = false;
    double ram_spec_ema_ = 0.50;
    int ram_spec_skip_ = 0;
    RecurrentCheckpoint draft_ckpt_;
    std::vector<std::vector<uint32_t>> moe_exp_freq_;
    uint64_t moe_stat_total_ = 0;
    uint64_t moe_stat_ran_ = 0;
    uint64_t moe_stat_hot_ = 0;
    uint64_t moe_stat_pruned_ = 0;

    // Native Qwen4 Layer-40 MTP (Multi-Token Prediction) speculative draft block
    struct Qwen4MtpBlock {
        bool loaded = false;
        int layer_idx = -1;
        LayerWeights layer;
        const TensorView* eh_proj = nullptr;
        std::vector<float> enorm;
        std::vector<float> hnorm;
        std::vector<float> hc_head_norm;
        const TensorView* hc_head_down = nullptr;
        const TensorView* hc_head_up = nullptr;
        std::vector<BlockQ8_0_F32> k_cache;
        std::vector<BlockQ8_0_F32> v_cache;
        int kv_cap = 0;
        void clear() {
            loaded = false;
            layer_idx = -1;
            eh_proj = hc_head_down = hc_head_up = nullptr;
            enorm.clear(); hnorm.clear(); hc_head_norm.clear();
            k_cache.clear(); v_cache.clear();
            kv_cap = 0;
        }
    };
    Qwen4MtpBlock qwen4_mtp_;
    std::vector<float> qwen4_last_hc_; // trunk x_hc_ after last forward_token / forward_batch_qwen4

    void prefetch_layer_dense(int layer_idx) const;
    void run_moe_ffn(int layer_idx, const LayerWeights& lw, const float* x_norm, float* out);
    void run_moe_ffn_batch(int layer_idx, const LayerWeights& lw, const float* X_norm, float* Out, int B);
    void run_deltanet_layer(int layer_idx, const LayerWeights& lw, const float* x_norm, float* out);
    void run_deltanet_layer_batch(int layer_idx, const LayerWeights& lw, const float* X_norm, float* Out, int B,
                                  RecurrentCheckpoint* step_ckpts = nullptr, int n_step_ckpts = 0);
    void run_hc_mix(const float* x_hc, const std::vector<float>& w_norm,
                    const TensorView* w_down, const TensorView* w_up,
                    const TensorView* w_inject, const TensorView* w_down_inject,
                    float* out_mixed, float* out_inject);
    void run_hc_mix_batch(const float* X_hc, const std::vector<float>& w_norm,
                          const TensorView* w_down, const TensorView* w_up,
                          const TensorView* w_inject, const TensorView* w_down_inject,
                          float* Out_mixed, float* Out_inject, int B);
    void run_hc_combine(float* x_hc, const float* block_out, const float* inject);
    void run_ple_layer(int layer_idx, int32_t token_id, float* x_hc);
    void forward_batch_qwen4(const int32_t* token_ids, int start_pos, int B,
                             bool compute_last_logits,
                             const std::function<void(int done_layers, int total_layers)>& on_layer,
                             float* out_all_logits = nullptr,
                             float* out_all_hc = nullptr,
                             RecurrentCheckpoint* step_ckpts = nullptr,
                             int n_step_ckpts = 0);
    int32_t predict_qwen4_mtp_token(const float* h_hc_in, int32_t tok_id, int pos, float* h_hc_out);
    int32_t predict_mtp_token(const float* hidden_state, int32_t prev_token);
    static void gated_deltanet_step(GatedDeltaNetState& state,
                                    const float* q, const float* k, const float* v,
                                    const float* decay, const float* beta,
                                    float* out, ThreadPool* pool = nullptr);

    // Reusable activation scratchpads (allocated once on load -> zero per-token malloc)
    std::vector<float> x_;
    std::vector<float> x_hc_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> q_gate_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> att_;
    std::vector<float> h1_;
    std::vector<float> h2_;
    std::vector<float> logits_;
    std::vector<BlockQ8_0_F32> q8_buf_;
    std::vector<BlockQ8_K> q8k_buf_;
    std::vector<float> rope_inv_global_;
    std::vector<float> rope_inv_local_;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Pre-allocated batch scratchpads (zero per-chunk heap churn)
    // Prefill batch: weights are re-read per chunk, so on phones whose RAM
    // cannot cache the whole model, a larger chunk halves SSD weight traffic
    // vs 128. Scratchpads scale with this (allocated once at load).
    static constexpr int kBatchChunk = 256;
    std::vector<float> b_x_;
    std::vector<float> b_xb_;
    std::vector<float> b_xb2_;
    std::vector<float> b_q_;
    std::vector<float> b_k_;
    std::vector<float> b_v_;
    std::vector<float> b_h1_;
    std::vector<float> b_h2_;
    std::vector<BlockQ8_0_F32> b_xq8_;
    std::vector<BlockQ8_K> b_xq8k_;
    std::vector<float> spec_logits_;

    int meminfo_fd_ = -1;
    bool ram_guard_logged_ = false;
    std::atomic<double> last_tok_per_sec_{0.0};
    // Start conservative (0.08 -> plain decode) so short prose/chat turns
    // do not pay ~2x decode cost for speculative verification batches before
    // n-gram acceptance is proven. Periodic probes (kSpecProbeAfter) still
    // ramp up to draft=3 on repetitive code/lists.
    std::atomic<double> spec_accept_ema_{0.08};
    int spec_skip_streak_ = 0;
    std::thread warmup_thread_;
    std::atomic<bool> stop_warmup_{false};
    std::atomic<bool> in_flight_gen_{false};

    size_t avail_ram_mb() const;
    void ensure_kv_capacity(int needed_tokens);
    void maybe_trim_layer_cache(int layer_idx);
    void linear(const TensorView& W, const float* x, const BlockQ8_0_F32* x_q8, const BlockQ8_K* x_q8k, float* y, int rows, int cols);
    void forward_token(int32_t token_id, int pos, bool compute_logits);
    void forward_batch(const int32_t* token_ids,
                       int start_pos,
                       int count,
                       bool compute_last_logits,
                       const std::function<void(int done_layers, int total_layers)>& on_layer = nullptr);
    void forward_batch_logits(const int32_t* token_ids, int start_pos, int count, float* out_logits);
    int32_t sample_logits(const SamplerConfig& sc, size_t gen_start_pos = 0);
};

// How many n-gram draft tokens to verify in one speculative batch, given
// the recent acceptance EMA. draft_len=0 means "plain decode this token";
// after kSpecProbeAfter consecutive skipped rounds the budget resets to a
// full 3-token probe so a conversation that turns repetitive (code, lists,
// quoted text) re-enables speculation instead of staying off forever.
inline constexpr int kSpecProbeAfter = 24;
inline int spec_draft_len(double accept_ema, int skip_streak) {
    if (skip_streak >= kSpecProbeAfter) return 3;
    if (accept_ema >= 0.34) return 3;
    if (accept_ema >= 0.20) return 2;
    if (accept_ema >= 0.10) return 1;
    return 0;
}

} // namespace agy
