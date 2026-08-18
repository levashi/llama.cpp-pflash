// pflash_scorer.cpp
// Experimental speculative prefill (PFlash) scoring engine.
#include "pflash.h"

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// parse trailing "-N" of a tensor name like "Kcur_normed-23"
static bool parse_name_suffix(const char * name, int * layer) {
    const char * dash = strrchr(name, '-');
    if (!dash || dash == name) {
        return false;
    }
    if (dash[1] == '\0') {
        return false;
    }
    char * end = nullptr;
    long v = strtol(dash + 1, &end, 10);
    if (end == dash + 1 || *end != '\0') {
        return false;
    }
    *layer = (int) v;
    return true;
}

// ---------------------------------------------------------------------------
// eval callback: capture K/Q of scoring layers
// ---------------------------------------------------------------------------

bool pflash_scorer::eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    pflash_capture * cap = (pflash_capture *) user_data;
    if (ask) {
        if (!cap->capture_enabled) {
            return false; // ignore warmup / unrelated decodes
        }
        // we need data only from the K/Q tensors of the scoring layers
        if (cap->params->use_nope) {
            return strncmp(t->name, "Kcur_normed-", 12) == 0 ||
                   strncmp(t->name, "Qcur_normed-", 12) == 0;
        }
        return strncmp(t->name, "Kcur-", 5) == 0 ||
               strncmp(t->name, "Qcur-", 5) == 0;
    }

    // note: must return true, otherwise the graph computation is aborted
    if (!cap->capture_enabled) {
        return true;
    }
    if (strncmp(t->name, "Kcur", 4) != 0 && strncmp(t->name, "Qcur", 4) != 0) {
        return true;
    }

    int il = 0;
    const bool is_k = strncmp(t->name, "Kcur", 4) == 0;
    if (!parse_name_suffix(t->name, &il)) {
        fprintf(stderr, "[pflash] warning: unexpected tensor name '%s'\n", t->name);
        return true;
    }
    // scoring layers: the last n_score_layers
    if (il < cap->n_layer - cap->params->n_score_layers) {
        return true;
    }

    // determine which scoring slot this layer maps to
    int slot = -1;
    for (size_t i = 0; i < cap->layer_idx.size(); ++i) {
        if (cap->layer_idx[i] == il) { slot = (int) i; break; }
    }
    if (slot < 0) {
        slot = (int) cap->layer_idx.size();
        cap->layer_idx.push_back(il);
        cap->K.emplace_back();
        cap->Qtail.emplace_back();
    }

    const int ndims  = ggml_n_dims(t);
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = ndims >= 3 ? t->ne[2] : 0;

    // Tensor layout is one of:
    //   3D: [head_dim, n_heads, n_tokens]            (FA paths)
    //   2D: [n_heads * head_dim, n_tokens]           (classic paths)
    const int expect_heads = is_k ? cap->n_head_kv : cap->n_head;
    const bool is_3d = (ndims >= 3) && (ne1 == expect_heads) && (ne0 != ne1);
    int n_heads = 0, n_tok = 0, head_dim = 0;
    if (is_3d) {
        head_dim = (int) ne0;
        n_heads  = (int) ne1;
        n_tok    = (int) ne2;
    } else {
        GGML_ASSERT(ne0 % expect_heads == 0 && "2D K/Q rows must be heads*head_dim");
        head_dim = (int) (ne0 / expect_heads);
        n_heads  = expect_heads;
        n_tok    = (int) ne1;
    }
    GGML_ASSERT(n_heads == expect_heads && "unexpected head count");
    const int remaining = cap->n_tokens_total - cap->ubatch_base;
    if (n_tok < 1 || n_tok > remaining) {
        fprintf(stderr, "[pflash] SKIP capture: name='%s' ndims=%d ne=(%lld,%lld,%lld) n_tok=%d base=%d total=%d is3d=%d\n",
                t->name, ndims, (long long) ne0, (long long) ne1, (long long) ne2,
                n_tok, cap->ubatch_base, cap->n_tokens_total, (int) is_3d);
        return true;
    }

    // consistent geometry across captures
    if (cap->n_embd_head == 0) cap->n_embd_head = head_dim;
    GGML_ASSERT(cap->n_embd_head == head_dim && "head dim changed between layers");

    // (re)allocate the per-slot buffers
    if (is_k && cap->K[slot].empty()) {
        cap->K[slot].resize((size_t) cap->n_head_kv * head_dim * cap->n_tokens_total, 0.0f);
        fprintf(stderr, "[pflash] capture: head_dim=%d n_head=%d n_head_kv=%d S=%d (3d=%d)\n",
                head_dim, cap->n_head, cap->n_head_kv, cap->n_tokens_total, (int) is_3d);
    }
    if (!is_k && cap->Qtail[slot].empty()) {
        cap->Qtail[slot].resize((size_t) cap->n_head * head_dim * cap->params->n_lookahead, 0.0f);
    }

    // copy to host
    const size_t nelem = (size_t) ne0 * (size_t) ne1 * (size_t) (ndims >= 3 ? ne2 : 1);
    std::vector<float> buf(nelem);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, nelem * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<uint16_t> tmp(nelem);
        ggml_backend_tensor_get(t, tmp.data(), 0, nelem * sizeof(uint16_t));
        for (size_t i = 0; i < nelem; ++i) {
            buf[i] = ggml_fp16_to_fp32((ggml_fp16_t) tmp[i]);
        }
    } else {
        GGML_ABORT("unsupported K/Q tensor type %s", ggml_type_name(t->type));
    }

    const int D = head_dim;
    const int S = cap->n_tokens_total;

    if (is_k) {
        // all layers of one ubatch write at the same column offset (ubatch_base);
        // the base advances once per ubatch, when the LAST scored layer's K fires
        if (cap->n_tokens_done == 0 || cap->n_ubatch_tok == 0) {
            // start of a new ubatch graph
            cap->n_ubatch_tok = n_tok;
        }
        GGML_ASSERT(n_tok == cap->n_ubatch_tok && "ubatch size changed mid-graph");

        float * dst = cap->K[slot].data();
        const int off = cap->ubatch_base;
        if (is_3d) {
            // src[d,h,n] -> dst[(h*D+d)*S + off+n]
            for (int h = 0; h < n_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    const float * s = buf.data() + ((size_t) d * n_heads + h) * n_tok;
                    float * drow = dst + ((size_t) h * D + d) * S + off;
                    for (int n = 0; n < n_tok; ++n) drow[n] = s[n];
                }
            }
        } else {
            for (int r = 0; r < n_heads * D; ++r) {
                memcpy(dst + (size_t) r * S + off, buf.data() + (size_t) r * n_tok,
                       (size_t) n_tok * sizeof(float));
            }
        }
        // advance the base when the LAST scored layer of this ubatch is captured
        if (il == cap->n_layer - 1) {
            cap->ubatch_base += n_tok;
            cap->n_tokens_done += n_tok;
            cap->n_ubatch_tok = 0;
        }
    } else {
        // Q: keep the LAST captured ubatch (covers the tail window)
        cap->tail_captured = true;
        float * qt = cap->Qtail[slot].data(); // [H*D][L]
        const int L = cap->params->n_lookahead;
        // tail tokens are the last min(n_tok, L) local columns of this (final) ubatch
        const int keep = std::min(n_tok, L);
        for (int c = 0; c < keep; ++c) {
            const int col = n_tok - keep + c; // local column
            for (int h = 0; h < n_heads; ++h) {
                for (int d = 0; d < D; ++d) {
                    float v;
                    if (is_3d) {
                        v = buf[((size_t) d * n_heads + h) * n_tok + col];
                    } else {
                        v = buf[(size_t) (h * D + d) * n_tok + col];
                    }
                    qt[(size_t) c * (n_heads * D) + (size_t) h * D + d] = v;
                }
            }
        }
        cap->qtail_cols = keep;
    }
    return true;
}

// ---------------------------------------------------------------------------
// score math (CPU)
// ---------------------------------------------------------------------------

bool pflash_scorer::compute_scores(pflash_result & out) {
    const int S = cap_.n_tokens_total;
    const int D = cap_.n_embd_head;
    const int H = cap_.n_head;
    const int Hk = cap_.n_head_kv;
    const int L = std::min(cap_.params->n_lookahead, S);
    const int n_scored = (int) cap_.layer_idx.size();

    GGML_ASSERT(S > 0 && "no tokens");
    GGML_ASSERT(n_scored > 0 && "no scoring layers captured");
    GGML_ASSERT(D > 0 && H > 0 && Hk > 0 && H % Hk == 0 && "invalid geometry");
    GGML_ASSERT(cap_.tail_captured && "tail Q never captured");

    const float scale = 1.0f / std::sqrt((float) D);

    // r[t][j] : max over heads and layers of softmax prob for key j, query t
    std::vector<float> r((size_t) L * S, 0.0f);
    std::vector<float> logits(S, 0.0f);

    for (int sl = 0; sl < n_scored; ++sl) {
        const float * K  = cap_.K[sl].data();
        const float * Qt = cap_.Qtail[sl].data();
        const int    nq  = std::min((int) cap_.qtail_cols, L); // usable lookahead cols

        for (int t = 0; t < nq; ++t) {
            // causal limit for this tail query: position S - L + t (== S - nq + t + (L-nq))
            const int qpos = S - nq + t;
            const int jmax = qpos; // keys j in [0, jmax] (inclusive)

            for (int h = 0; h < H; ++h) {
                const int kh = h * Hk / H;
                // Q stored [rows=H*D][cols], column t at offset t*rows;
                // head h occupies rows h*D .. h*D+D-1
                const float * q = Qt + (size_t) t * (size_t) H * D + (size_t) h * D;

                // logits[j] = sum_d q[d] * K[kh*D + d][j] / sqrt(D)
                // NOTE: init to 0 (not -inf): -inf + finite stays -inf
                std::fill(logits.begin(), logits.end(), 0.0f);
                const float * Kk = K + (size_t) kh * D * S; // rows kh*D..kh*D+D-1
                for (int d = 0; d < D; ++d) {
                    const float qd = q[d];
                    if (qd == 0.0f) continue;
                    const float * Krow = Kk + (size_t) d * S;
                    float * lg = logits.data();
                    for (int j = 0; j <= jmax; ++j) {
                        lg[j] += qd * Krow[j];
                    }
                }
                // softmax over j in [0, jmax]
                float m = -INFINITY;
                for (int j = 0; j <= jmax; ++j) m = std::max(m, logits[j]);
                float z = 0.0f;
                for (int j = 0; j <= jmax; ++j) {
                    logits[j] = std::exp((logits[j] - m) * scale);
                    z += logits[j];
                }
                if (!(z > 0.0f)) continue; // degenerate row
                const float inv_z = 1.0f / z;
                float * rt = r.data() + (size_t) t * S;
                for (int j = 0; j <= jmax; ++j) {
                    const float p = logits[j] * inv_z;
                    if (p > rt[j]) rt[j] = p;
                }
            }
        }
    }

    // score[j] = mean over t of r[t][j]
    out.token_scores.assign((size_t) S, 0.0f);
    for (int t = 0; t < L; ++t) {
        const float * rt = r.data() + (size_t) t * S;
        for (int j = 0; j < S; ++j) out.token_scores[j] += rt[j];
    }
    for (int j = 0; j < S; ++j) out.token_scores[j] /= (float) L;

    // avgpool 1D, kernel = pool_kernel (odd), clamped at edges
    const int pk = cap_.params->pool_kernel | 1; // force odd
    const int rad = pk / 2;
    out.smooth_scores.assign((size_t) S, 0.0f);
    for (int j = 0; j < S; ++j) {
        int lo = std::max(0, j - rad);
        int hi = std::min(S - 1, j + rad);
        float s = 0.0f;
        for (int k = lo; k <= hi; ++k) s += out.token_scores[k];
        out.smooth_scores[j] = s / (float) (hi - lo + 1);
    }

    // stats
    float mn =  INFINITY, mx = -INFINITY, sm = 0.0f;
    for (int j = 0; j < S; ++j) {
        mn = std::min(mn, out.token_scores[j]);
        mx = std::max(mx, out.token_scores[j]);
        sm += out.token_scores[j];
    }
    out.stats.min_score  = mn;
    out.stats.max_score  = mx;
    out.stats.mean_score = sm / (float) S;


    // chunks
    const int cs = std::max(1, cap_.params->chunk_size);
    const int n_chunks = (S + cs - 1) / cs;
    out.chunk_scores.assign((size_t) n_chunks, 0.0f);
    std::vector<int> chunk_n((size_t) n_chunks, 0);
    for (int j = 0; j < S; ++j) {
        const int c = j / cs;
        out.chunk_scores[c] += out.smooth_scores[j];
        chunk_n[c]++;
    }
    for (int c = 0; c < n_chunks; ++c) {
        out.chunk_scores[c] /= (float) std::max(1, chunk_n[c]);
    }
    out.stats.n_blocks = n_chunks;
    return true;
}

// ---------------------------------------------------------------------------
// block selection (chunk top-K with head/tail forcing)
// ---------------------------------------------------------------------------

chunk_sel_result select_chunks_topk(const std::vector<float> & chunk_scores,
                                    int n_head_chunks, int n_tail_chunks,
                                    float keep_ratio) {
    chunk_sel_result res;
    const int n = (int) chunk_scores.size();
    if (n == 0) return res;

    int n_keep = std::max(1, (int) std::floor(n * keep_ratio));

    std::vector<int> forced;
    auto add_forced = [&](int c) {
        if (c >= 0 && c < n && std::find(forced.begin(), forced.end(), c) == forced.end()) {
            forced.push_back(c);
        }
    };
    for (int i = 0; i < n_head_chunks; ++i) add_forced(i);
    for (int i = 0; i < n_tail_chunks; ++i) add_forced(n - 1 - i);

    // if forced chunks alone exceed the budget, scale them proportionally,
    // but always reserve at least half the budget for top-K (so mid-prompt
    // needles can still win at small n_keep; deviation from Luce's exact
    // "scale to n_keep-1" rule, which leaves no top-K room at small budgets)
    if ((int) forced.size() > n_keep) {
        const int topk_min = std::max(1, n_keep / 2);
        const int forced_budget = std::max(1, n_keep - topk_min);
        const float r = (float) forced_budget / (float) (int) forced.size();
        std::vector<int> head, tail;
        for (int i = 0; i < n_head_chunks; ++i) head.push_back(i);
        for (int i = 0; i < n_tail_chunks; ++i) tail.push_back(n - 1 - i);
        int n_h = std::max(1, (int) std::floor(r * (float) head.size()));
        int n_t = std::max(1, (int) std::floor(r * (float) tail.size()));
        if (n_h + n_t > forced_budget) {
            // drop from the head side first, keep tail (context of the answer)
            n_h = std::max(1, forced_budget - n_t);
        }
        forced.clear();
        for (int i = 0; i < n_h && i < n; ++i) forced.push_back(i);
        for (int i = 0; i < n_t && n - 1 - i >= 0; ++i) forced.push_back(n - 1 - i);
        std::sort(forced.begin(), forced.end());
        forced.erase(std::unique(forced.begin(), forced.end()), forced.end());
    }

    res.forced = forced;

    // remaining budget filled by top scores
    const int budget = std::max(0, n_keep - (int) forced.size());
    std::vector<std::pair<float,int>> ranked; // (score, chunk)
    ranked.reserve(n);
    for (int c = 0; c < n; ++c) {
        if (std::find(forced.begin(), forced.end(), c) == forced.end()) {
            ranked.emplace_back(chunk_scores[c], c);
        }
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const std::pair<float,int> & a, const std::pair<float,int> & b) {
                  return a.first > b.first;
              });
    std::vector<int> selected = forced;
    for (int i = 0; i < budget && i < (int) ranked.size(); ++i) {
        selected.push_back(ranked[i].second);
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    res.selected = selected;
    return res;
}

// ---------------------------------------------------------------------------
// n-gram anchors (Luce): query n-grams occurring earlier in the prompt force
// the surrounding chunks (protects repeated rare keys, e.g. retrieval tasks)
// ---------------------------------------------------------------------------

std::vector<int> pflash_scorer::compute_anchor_chunks() const {
    std::vector<int> out;
    if (!params_.use_anchors) return out;
    const int S = (int) draft_ids_.size();
    const int ql = std::min(params_.query_len, S);
    const int ng = std::max(2, params_.ngram_size);
    if (ql <= ng || S <= ql + ng) return out;

    const int cs = std::max(1, params_.chunk_size);
    const int n_chunks = (S + cs - 1) / cs;
    int radius = params_.anchor_radius;
    if (radius <= 0) {
        radius = n_chunks < 1024 ? 2 : (n_chunks < 2048 ? 4 : 8);
    }

    // hash set of query n-grams (last ql tokens)
    const int query_start = S - ql;
    std::vector<uint64_t> q_grams;
    for (int i = query_start; i + ng <= S; ++i) {
        uint64_t h = 0;
        for (int k = 0; k < ng; ++k) {
            h = h * 1000003ULL ^ (uint32_t) draft_ids_[i + k];
        }
        q_grams.push_back(h);
    }
    std::sort(q_grams.begin(), q_grams.end());
    q_grams.erase(std::unique(q_grams.begin(), q_grams.end()), q_grams.end());

    // count occurrences of each query gram in the prompt body
    std::vector<std::pair<uint64_t,int>> gram_count; // (hash, count)
    for (uint64_t g : q_grams) gram_count.emplace_back(g, 0);
    for (int i = 0; i + ng <= query_start; ++i) {
        uint64_t h = 0;
        for (int k = 0; k < ng; ++k) {
            h = h * 1000003ULL ^ (uint32_t) draft_ids_[i + k];
        }
        auto it = std::lower_bound(gram_count.begin(), gram_count.end(),
                                   std::make_pair(h, 0));
        if (it != gram_count.end() && it->first == h) it->second++;
    }
    // keep only RARE grams: repeated by the query but uncommon in the body
    // (frequent generic 4-grams are noise; rare keys are retrieval needles)
    std::vector<uint64_t> rare_grams;
    for (auto & gc : gram_count) {
        if (gc.second >= 1 && gc.second <= 16) rare_grams.push_back(gc.first);
    }
    if (rare_grams.empty()) return out;

    // scan the prompt body for matching n-grams
    std::vector<char> hit(S, 0);
    int n_hit = 0;
    for (int i = 0; i + ng <= query_start; ++i) {
        uint64_t h = 0;
        for (int k = 0; k < ng; ++k) {
            h = h * 1000003ULL ^ (uint32_t) draft_ids_[i + k];
        }
        if (std::binary_search(rare_grams.begin(), rare_grams.end(), h)) {
            for (int k = 0; k < ng; ++k) hit[i + k] = 1;
            n_hit++;
        }
    }
    fprintf(stderr, "[pflash] anchors: %d n-gram hits (%zu/%zu query grams kept, count<=16)\n",
            n_hit, rare_grams.size(), q_grams.size());

    // force chunks covered by hits (plus radius), capped at n_keep so anchors
    // cannot blow up the effective keep ratio
    const int n_keep = std::max(1, (int) std::floor((double) n_chunks * params_.keep_ratio));
    const int anchor_cap = std::max(4, n_keep);
    std::vector<char> forced_chunk(n_chunks, 0);
    int n_forced = 0;
    for (int j = 0; j < query_start && n_forced < anchor_cap; ++j) {
        if (!hit[j]) continue;
        const int c = j / cs;
        for (int k = -radius; k <= radius; ++k) {
            const int cc = c + k;
            if (cc >= 0 && cc < n_chunks && !forced_chunk[cc]) {
                forced_chunk[cc] = 1;
                out.push_back(cc);
                n_forced++;
            }
        }
    }
    if (n_forced >= anchor_cap) {
        fprintf(stderr, "[pflash] anchors: hit cap (%d forced chunks, n_keep=%d)\n", n_forced, n_keep);
    }
    return out;
}

void pflash_scorer::select_blocks(pflash_result & out) {
    const auto & sel = select_chunks_topk(out.chunk_scores,
                                          cap_.params->n_head_chunks,
                                          cap_.params->n_tail_chunks,
                                          cap_.params->keep_ratio);
    // merge in the anchor chunks
    std::vector<int> anchors = compute_anchor_chunks();
    std::vector<int> all = sel.selected;
    if (!anchors.empty()) {
        fprintf(stderr, "[pflash] anchors: %zu chunks forced by query n-grams\n", anchors.size());
        all.insert(all.end(), anchors.begin(), anchors.end());
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
    }
    out.selected_chunks = all;

    out.stats.n_blocks_selected = (int) all.size();
    out.stats.keep_ratio_actual =
        (double) all.size() / (double) std::max(1, out.stats.n_blocks);
}

// rebuild the kept-token subsequence from the selected chunks
static void build_kept_tokens(const pflash_capture & cap,
                              const std::vector<llama_token> & draft_tokens,
                              pflash_result & out) {
    const int cs = std::max(1, cap.params->chunk_size);
    const int S = cap.n_tokens_total;
    out.kept_tokens.clear();
    for (int c : out.selected_chunks) {
        const int lo = c * cs;
        const int hi = std::min(S, (c + 1) * cs);
        for (int j = lo; j < hi; ++j) {
            out.kept_tokens.push_back(draft_tokens[j]);
        }
    }
}

bool pflash_scorer::select_for_ratio(pflash_result & out, float keep_ratio) {
    params_.keep_ratio = keep_ratio;
    const int64_t t2 = now_ns();
    select_blocks(out);
    out.stats.select_time_ms = (double) (now_ns() - t2) / 1e6;
    build_kept_tokens(cap_, out.tokens_draft_used, out);
    return true;
}

// ---------------------------------------------------------------------------
// run: drafter decode + scoring + selection
// ---------------------------------------------------------------------------

bool pflash_scorer::run(llama_context * ctx_draft,
                        const std::vector<llama_token> & draft_tokens,
                        pflash_result & out) {
    const llama_model * model = llama_get_model(ctx_draft);
    cap_.ctx          = ctx_draft;
    cap_.params       = &params_;
    cap_.n_layer      = llama_model_n_layer(model);
    cap_.n_tokens_total = (int) draft_tokens.size();
    cap_.n_head       = llama_model_n_head(model);
    cap_.n_head_kv    = llama_model_n_head_kv(model);
    cap_.n_embd_head  = 0;
    cap_.n_tokens_done = 0;
    cap_.tail_captured = false;
    cap_.qtail_cols = 0;
    cap_.ubatch_base = 0;
    cap_.n_ubatch_tok = 0;
    cap_.layer_idx.clear();
    cap_.K.clear();
    cap_.Qtail.clear();
    draft_ids_ = draft_tokens;

    GGML_ASSERT(cap_.n_tokens_total > 0 && "empty prompt");
    GGML_ASSERT(cap_.n_head >= cap_.n_head_kv && "expected GQA");

    // sanity: the eval callback must be registered on this context
    // (done by the caller via llama_context_params.cb_eval)

    const int64_t t0 = now_ns();
    cap_.capture_enabled = true;

    llama_batch batch = llama_batch_init((int) draft_tokens.size(), 0, 1);
    batch.n_tokens = (int) draft_tokens.size();
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = draft_tokens[i];
        batch.pos[i]   = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == batch.n_tokens - 1);
    }

    const int ret = llama_decode(ctx_draft, batch);
    llama_batch_free(batch);
    cap_.capture_enabled = false;
    if (ret != 0) {
        fprintf(stderr, "[pflash] drafter llama_decode failed: %d\n", ret);
        return false;
    }
    out.stats.draft_time_ms = (double) (now_ns() - t0) / 1e6;

    if (cap_.n_tokens_done != cap_.n_tokens_total) {
        fprintf(stderr, "[pflash] ERROR: captured %d/%d tokens\n",
                cap_.n_tokens_done, cap_.n_tokens_total);
        return false;
    }

    const int64_t t1 = now_ns();
    if (!compute_scores(out)) return false;
    out.stats.score_time_ms = (double) (now_ns() - t1) / 1e6;

    const int64_t t2 = now_ns();
    select_blocks(out);
    out.stats.select_time_ms = (double) (now_ns() - t2) / 1e6;

    out.stats.n_tokens = cap_.n_tokens_total;
    out.stats.total_ms = out.stats.draft_time_ms + out.stats.score_time_ms + out.stats.select_time_ms;

    // build the kept token subsequence
    out.tokens_draft_used = draft_tokens;
    build_kept_tokens(cap_, draft_tokens, out);
    return true;
}

// ===========================================================================
// Server-side helpers
// ===========================================================================

#include <cstring>
#include <fstream>
#include <sstream>

static std::string pflash_detokenize(const llama_vocab * vocab,
                                     const std::vector<llama_token> & tokens,
                                     bool render_special) {
    std::string text;
    for (int32_t t : tokens) {
        char buf[512];
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), false, render_special);
        if (n < 0) continue;
        text.append(buf, (size_t) n);
    }
    return text;
}

static std::vector<llama_token> pflash_tokenize(const llama_vocab * vocab,
                                                const std::string & text,
                                                bool add_bos, bool parse_special) {
    std::vector<llama_token> ids(1 + text.size());
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                           ids.data(), (int32_t) ids.size(), add_bos, parse_special);
    if (n < 0) return {};
    ids.resize(n);
    return ids;
}

bool common_pflash_drafter::load(const std::string & path_, int n_gpu_layers) {
    if (loaded()) return true;
    path = path_;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.main_gpu     = 0;
    // keep the drafter on a single GPU: the target already occupies the others
    mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
    model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) return false;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_threads = 4;
    cparams.n_threads_batch = 8;
    cparams.type_k = GGML_TYPE_Q4_0; // small KV: keep the worker's VRAM free
    cparams.type_v = GGML_TYPE_Q4_0;
    cparams.n_ctx = 4096;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.cb_eval           = pflash_scorer::eval_cb;
    cparams.cb_eval_user_data = scorer.capture_data();
    ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        model = nullptr;
        return false;
    }
    return true;
}

void common_pflash_drafter::unload() {
    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (model) { llama_model_free(model); model = nullptr; }
}

bool common_pflash_compress(common_pflash_drafter & dr,
                            const llama_vocab * vocab_tgt,
                            const std::vector<llama_token> & prompt_tokens,
                            const common_pflash_params & p,
                            std::vector<llama_token> & out_compressed,
                            common_pflash_info & info) {
    info = common_pflash_info{};
    if (p.mode == 0 || p.drafter_path.empty() || prompt_tokens.empty()) {
        return false;
    }
    if (p.mode == 1 && (int) prompt_tokens.size() < p.threshold) {
        return false;
    }

    if (!dr.load(p.drafter_path, 99)) {
        fprintf(stderr, "[pflash] failed to load drafter %s\n", p.drafter_path.c_str());
        return false;
    }
    // sync the CLI keep ratio into the scorer tunables (used by anchors)
    pflash_scorer_params sp = p.scorer;
    sp.keep_ratio = p.keep_ratio;
    dr.scorer.set_params(sp);

    const llama_vocab * vd = llama_model_get_vocab(dr.model);

    // 1. full prompt text (special tokens rendered so the structure survives)
    std::string prompt_text = pflash_detokenize(vocab_tgt, prompt_tokens, /*render_special=*/true);

    // 2. drafter tokenization + scoring
    std::vector<llama_token> draft_ids = pflash_tokenize(vd, prompt_text,
                                                         llama_vocab_get_add_bos(vd), false);
    if (draft_ids.empty()) return false;

    const int n_draft = (int) draft_ids.size();
    llama_context_params cp = llama_context_default_params();
    cp.n_threads = 4;
    cp.n_threads_batch = 8;
    cp.type_k = GGML_TYPE_Q4_0; // small KV: keep the worker's VRAM free
    cp.type_v = GGML_TYPE_Q4_0;
    cp.n_ctx    = n_draft;
    cp.n_batch  = std::max(1, n_draft);          // batch capacity = full prompt
    cp.n_ubatch = std::min(512, std::max(1, n_draft)); // small ubatch -> small compute buffers
    cp.cb_eval           = pflash_scorer::eval_cb;
    cp.cb_eval_user_data = dr.scorer.capture_data();

    if (dr.ctx && (llama_n_ctx(dr.ctx) < (uint32_t) n_draft ||
                   llama_n_batch(dr.ctx) < (uint32_t) n_draft)) {
        // context too small for this prompt (ctx OR batch): recreate
        llama_free(dr.ctx);
        dr.ctx = nullptr;
    }
    if (!dr.ctx) {
        dr.ctx = llama_init_from_model(dr.model, cp);
        if (!dr.ctx) {
            fprintf(stderr, "[pflash] compress: drafter ctx creation FAILED (VRAM?)\n");
            return false;
        }
        fprintf(stderr, "[pflash] compress: drafter ctx (re)created\n");
    }

    pflash_result res;
    if (!dr.scorer.run(dr.ctx, draft_ids, res)) {
        fprintf(stderr, "[pflash] compress: scorer.run failed\n");
        return false;
    }
    if (!dr.scorer.select_for_ratio(res, p.keep_ratio)) {
        fprintf(stderr, "[pflash] compress: select failed\n");
        return false;
    }

    info.n_tokens_orig     = (int) prompt_tokens.size();
    info.n_blocks_total    = res.stats.n_blocks;
    info.n_blocks_selected = res.stats.n_blocks_selected;
    info.keep_actual       = res.stats.keep_ratio_actual;
    info.draft_ms          = res.stats.draft_time_ms;
    info.score_ms          = res.stats.score_time_ms;
    info.select_ms         = res.stats.select_time_ms;

    fprintf(stderr, "[pflash] compress: selected %zu chunks, draft %.0f ms\n",
            res.selected_chunks.size(), res.stats.draft_time_ms);
    // 3. text round-trip of the kept spans (delimiter between non-contiguous spans)
    const int cs = std::max(1, p.scorer.chunk_size);
    std::string compressed_text;
    int prev_chunk = -2;
    for (int c : res.selected_chunks) {
        if (c > prev_chunk + 1) compressed_text += "\n\n";
        prev_chunk = c;
        const int lo = c * cs;
        const int hi = std::min(n_draft, (c + 1) * cs);
        std::vector<llama_token> span(draft_ids.begin() + lo, draft_ids.begin() + hi);
        compressed_text += pflash_detokenize(vd, span, /*render_special=*/true);
    }

    // 4. re-encode with the target tokenizer (contiguous positions)
    fprintf(stderr, "[pflash] compress: kept text %zu chars\n", compressed_text.size());
    out_compressed = pflash_tokenize(vocab_tgt, compressed_text, false, true);
    fprintf(stderr, "[pflash] compress: re-encoded %zu target tokens\n", out_compressed.size());
    info.n_tokens_comp = (int) out_compressed.size();
    info.compressed    = !out_compressed.empty();
    return !out_compressed.empty();
}
