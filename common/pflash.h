// pflash.h
// Experimental speculative prefill (PFlash) scoring engine for llama.cpp.
//
// Implements the token-importance scoring of:
//   - "Cross-Family Speculative Prefill" (Upasani et al., SambaNova, ICLR 2026 WS)
//   - Luce PFlash (lucebox): tail-attention Q-hook scoring with pre-RoPE K/Q,
//     max over heads/layers, mean over lookahead, avgpool, chunk top-K.
//
// The drafter runs through a normal llama_decode() while a
// ggml_backend_sched_eval_callback captures the per-layer K/Q tensors
// ("Kcur_normed-{il}" / "Qcur_normed-{il}", pre-RoPE) of the scoring layers.
// All score math runs on the CPU afterwards (simple, debuggable, portable).
//
// WARNING: experimental prototype. Dimensions are asserted; the callback
// semantics require returning `true` on ask=false.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

// Tunables (matching Luce/paper defaults)
struct pflash_scorer_params {
    int   n_score_layers = 5;   // number of LAST layers used for scoring
    int   n_lookahead    = 8;   // tail window length (number of Q queries)
    int   chunk_size     = 32;  // tokens per block/chunk
    int   pool_kernel    = 13;  // avgpool kernel size (odd)
    int   n_head_chunks  = 8;   // forced first chunks
    int   n_tail_chunks  = 24;  // forced last chunks
    float keep_ratio     = 0.05f; // fraction of chunks kept
    bool  use_nope       = true;  // score with pre-RoPE K/Q (avoids RoPE distance decay)
    bool  force_head_tail = true; // force head/tail chunks
    // n-gram anchors: force the neighbourhood of query n-gram occurrences
    bool  use_anchors    = true;
    int   ngram_size     = 4;   // query n-gram length (tokens)
    int   query_len      = 48;  // last tokens considered as the query
    int   anchor_radius  = 0;   // 0 = auto by n_chunks (2 / 4 / 8)
    int   anchor_max_hits = 64; // max anchor-forced chunks
};

struct pflash_score_stats {
    int    n_tokens          = 0;
    int    n_blocks          = 0;
    int    n_blocks_selected = 0;
    double keep_ratio_actual = 0.0;
    double draft_time_ms     = 0.0; // drafter llama_decode time
    double score_time_ms     = 0.0; // score computation time
    double select_time_ms    = 0.0; // block selection time
    double total_ms          = 0.0;
    double min_score         = 0.0;
    double max_score         = 0.0;
    double mean_score        = 0.0;
};

struct pflash_result {
    std::vector<float> token_scores;    // [S] per-token (after layer-max, lookahead-mean)
    std::vector<float> smooth_scores;   // [S] after avgpool
    std::vector<float> chunk_scores;    // [n_blocks]
    std::vector<int>   selected_chunks; // kept chunk indices (ascending)
    std::vector<int>   kept_tokens;     // draft token ids kept, in original order (subsequence)
    std::vector<llama_token> tokens_draft_used; // the full draft token list (for re-selection)
    pflash_score_stats stats;
};

// Captures K/Q from the graph via the scheduler eval callback.
// Holds a pointer to llama_context for tensor access.
struct pflash_capture {
    const pflash_scorer_params * params = nullptr;
    const llama_context   * ctx   = nullptr;
    int   n_layer                = 0;   // drafter layer count
    int   n_tokens_total         = 0;   // S (draft tokens)
    int   n_tokens_done          = 0;   // positions accumulated across ubatches
    int   n_embd_head            = 0;   // head dim
    int   n_head                 = 0;   // Q heads
    int   n_head_kv              = 0;   // KV heads
    // per scoring layer captures: K [n_embd_head*n_head_kv][S], Qtail [n_embd_head*n_head][L]
    std::vector<std::vector<float>> K;
    std::vector<std::vector<float>> Qtail;
    std::vector<int>   layer_idx;       // actual layer numbers captured
    int    qtail_cols     = 0;          // usable columns in Qtail (last ubatch size)
    bool   tail_captured  = false;
    bool   capture_enabled = false;     // set during the scoring decode only
    int    ubatch_base     = 0;         // token offset of the current ubatch
    int    n_ubatch_tok    = 0;         // token count of the current ubatch
    // perf
    int64_t t_capture_start_ns = 0;
};

class pflash_scorer {
public:
    // Returns the ggml eval callback (must be registered on the drafter ctx
    // before llama_decode). user_data must point to this object.
    static bool eval_cb(ggml_tensor * t, bool ask, void * user_data);

    // Run the full scoring pipeline: llama_decode(drafter) + CPU score math +
    // block selection. Returns false on error.
    bool run(llama_context * ctx_draft,
             const std::vector<llama_token> & draft_tokens,
             pflash_result & out);

    // Re-run block selection + kept-token building for a different keep ratio
    // (scores already computed by run()). Returns false on error.
    bool select_for_ratio(pflash_result & out, float keep_ratio);

    // Testing hook: compute anchor chunks for an arbitrary token sequence
    std::vector<int> anchors_for_ids(const std::vector<llama_token> & ids) {
        draft_ids_ = ids;
        return compute_anchor_chunks();
    }

    const pflash_scorer_params & params() const { return params_; }
    void set_params(const pflash_scorer_params & p) { params_ = p; }
    // layer numbers actually captured for scoring (after run())
    const std::vector<int> & layers_captured() const { return cap_.layer_idx; }
    const pflash_capture & capture() const { return cap_; }
    // opaque pointer for the ggml eval callback user_data
    void * capture_data() { return &cap_; }

private:
    bool compute_scores(pflash_result & out);
    void select_blocks(pflash_result & out);
    // n-gram anchor forcing: chunk indices forced because the query repeats
    // an n-gram that occurs earlier in the prompt
    std::vector<int> compute_anchor_chunks() const;

    pflash_scorer_params params_;
    pflash_capture cap_;
    std::vector<llama_token> draft_ids_; // full draft token list (for anchors)
};

// Simple helper for chunk-top-K selection (also used by unit tests).
struct chunk_sel_result {
    std::vector<int> selected;   // chunk indices, ascending
    std::vector<int> forced;     // chunk indices forced by head/tail
};

chunk_sel_result select_chunks_topk(const std::vector<float> & chunk_scores,
                                    int n_head_chunks, int n_tail_chunks,
                                    float keep_ratio);

// ===========================================================================
// Server-side helper: compress a (target-vocab) prompt token sequence
// ===========================================================================

struct common_pflash_params {
    int    mode        = 0;      // 0 = off, 1 = auto (>= threshold), 2 = always
    float  keep_ratio  = 0.05f;
    int    threshold   = 32000;  // auto mode: min prompt tokens to compress
    std::string drafter_path;
    pflash_scorer_params scorer;
};

struct common_pflash_info {
    int    n_tokens_orig    = 0;
    int    n_tokens_comp    = 0;
    int    n_blocks_total   = 0;
    int    n_blocks_selected= 0;
    double keep_actual      = 0.0;
    double draft_ms         = 0.0;
    double score_ms         = 0.0;
    double select_ms        = 0.0;
    bool   compressed       = false;
};

// Drafter kept loaded across requests (freed explicitly).
struct common_pflash_drafter {
    llama_model * model = nullptr;
    llama_context * ctx  = nullptr;
    pflash_scorer scorer;
    std::string path;

    bool load(const std::string & path_, int n_gpu_layers);
    void unload();
    bool loaded() const { return model != nullptr && ctx != nullptr; }
};

// Compress a full prompt (target-vocab tokens, e.g. template-formatted) using
// the drafter: score -> select blocks -> text round-trip -> target re-encode.
// Returns false when compression is skipped (no drafter / short prompt).
bool common_pflash_compress(common_pflash_drafter & dr,
                            const llama_vocab * vocab_tgt,
                            const std::vector<llama_token> & prompt_tokens,
                            const common_pflash_params & p,
                            std::vector<llama_token> & out_compressed,
                            common_pflash_info & info);
