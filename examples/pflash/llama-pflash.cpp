// llama-pflash.cpp
// Experimental prototype: speculative prefill (PFlash) for llama.cpp.
//
// Pipeline: prompt → drafter (importance scoring) → block selection
// → compression → accelerated target prefill → normal decode.
//
// Modes:
//   score    : run drafter + scoring + block selection, print stats (no target)
//   compress : score + produce the compressed text/ids (text round-trip)
//   generate : full pipeline: compress → target prefill → greedy decode
//   dense    : reference: full-prompt target prefill → greedy decode
//
// The default is PFlash OFF for every other llama.cpp tool; this binary is
// self-contained and does not modify the normal code paths.
//
// EXPERIMENTAL. Dimensions are asserted. Do not trust numbers you cannot
// reproduce. --pflash-* flags are not part of any upstream llama.cpp spec.

#include "common.h"
#include "log.h"
#include "llama.h"
#include "pflash_scorer.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct app_params {
    std::string model_target;
    std::string model_drafter;
    std::string prompt;
    std::string prompt_file;
    std::string mode        = "score";   // score | compress | generate | dense | niah
    std::string needle_file;
    std::vector<float> multi_ratio;      // niah mode: keep ratios to test
    int    n_ctx            = 0;         // target ctx (0 = model default)
    int    n_gen            = 64;
    int    n_threads        = 6;
    int    n_ubatch_draft   = 8192;
    int    n_gpu_layers_tgt = 99;
    int    n_gpu_layers_dft = 99;
    int    n_gl_tgt         = 99;
    int    n_gl_dft         = 99;
    bool   drafter_cpu      = false;
    bool   drafter_yarn     = false;    // apply YaRN scaling to the drafter
    int    main_gpu         = 0;
    float  tensor_split[2]  = { 0.5f, 0.5f };
    std::string kv_type     = "q8_0";    // drafter KV cache type
    std::string tgt_kv_type = "q4_0";    // target KV cache type
    // pflash tunables
    pflash_scorer_params pflash;
};

static void print_usage(const char * prog) {
    fprintf(stderr,
        "usage: %s [options]\n"
        "\n"
        "options:\n"
        "  -m, --model <path>             target model (Qwen3.8-27B GGUF)\n"
        "  --pflash-drafter <path>        drafter model (Qwen3-0.6B GGUF)\n"
        "  -p, --prompt <text>            prompt\n"
        "  -f, --file <path>              read prompt from file\n"
        "  --pflash-mode <mode>           score | compress | generate | dense | niah (default score)\n"
        "  --pflash-keep-ratio <float>    fraction of blocks kept (default 0.05)\n"
        "  --pflash-multi-ratio <list>    niah: comma-separated keep ratios, e.g. 0.5,0.25,0.1,0.05,0.02\n"
        "  --pflash-needle-file <path>    niah: file containing the needle text to search\n"
        "  --pflash-chunk <int>           tokens per block (default 32)\n"
        "  --pflash-lookahead <int>       tail window queries (default 8)\n"
        "  --pflash-score-layers <int>    number of last layers scored (default 5)\n"
        "  --pflash-pool <int>            avgpool kernel (default 13)\n"
        "  --pflash-head-chunks <int>     forced first chunks (default 8)\n"
        "  --pflash-tail-chunks <int>     forced last chunks (default 24)\n"
        "  --pflash-nope <0|1>            use pre-RoPE K/Q (default 1)\n"
        "  --pflash-ubatch <int>          drafter ubatch size (default 8192)\n"
        "  --pflash-kv-type <type>        drafter KV cache type q8_0|q4_0|f16 (default q8_0)\n"
        "  -n, --n-gen <int>              tokens to generate (default 64)\n"
        "  -c, --ctx-size <int>           target context size\n"
        "  -t, --threads <int>            CPU threads (default 6)\n"
        "  -ngl, --n-gpu-layers <int>     target offload layers (default 99)\n"
        "  --pflash-drafter-ngl <int>     drafter offload layers (default 99)\n"
        "  --pflash-drafter-cpu           run drafter on CPU (debug)\n"
        "  --main-gpu <int>               main GPU id (default 0)\n"
        "  --tensor-split <a,b>           target tensor split (default 0.5,0.5)\n"
        "  -h, --help\n");
}

static bool parse_args(int argc, char ** argv, app_params & p) {
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", name);
                exit(1);
            }
            return argv[++i];
        };
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { print_usage(argv[0]); exit(0); }
        else if (!strcmp(a, "-m") || !strcmp(a, "--model")) p.model_target = need(a);
        else if (!strcmp(a, "--pflash-drafter")) p.model_drafter = need(a);
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) p.prompt = need(a);
        else if (!strcmp(a, "-f") || !strcmp(a, "--file")) p.prompt_file = need(a);
        else if (!strcmp(a, "--pflash-mode")) p.mode = need(a);
        else if (!strcmp(a, "--pflash-keep-ratio")) p.pflash.keep_ratio = (float) atof(need(a));
        else if (!strcmp(a, "--pflash-multi-ratio")) {
            char * v = strdup(need(a));
            char * tok = strtok(v, ",");
            while (tok) {
                p.multi_ratio.push_back((float) atof(tok));
                tok = strtok(nullptr, ",");
            }
            free(v);
        }
        else if (!strcmp(a, "--pflash-needle-file")) p.needle_file = need(a);
        else if (!strcmp(a, "--pflash-chunk")) p.pflash.chunk_size = atoi(need(a));
        else if (!strcmp(a, "--pflash-lookahead")) p.pflash.n_lookahead = atoi(need(a));
        else if (!strcmp(a, "--pflash-score-layers")) p.pflash.n_score_layers = atoi(need(a));
        else if (!strcmp(a, "--pflash-pool")) p.pflash.pool_kernel = atoi(need(a));
        else if (!strcmp(a, "--pflash-head-chunks")) p.pflash.n_head_chunks = atoi(need(a));
        else if (!strcmp(a, "--pflash-tail-chunks")) p.pflash.n_tail_chunks = atoi(need(a));
        else if (!strcmp(a, "--pflash-nope")) p.pflash.use_nope = atoi(need(a)) != 0;
        else if (!strcmp(a, "--pflash-ubatch")) p.n_ubatch_draft = atoi(need(a));
        else if (!strcmp(a, "--pflash-kv-type")) p.kv_type = need(a);
        else if (!strcmp(a, "--tgt-kv-type")) p.tgt_kv_type = need(a);
        else if (!strcmp(a, "-n") || !strcmp(a, "--n-gen")) p.n_gen = atoi(need(a));
        else if (!strcmp(a, "-c") || !strcmp(a, "--ctx-size")) p.n_ctx = atoi(need(a));
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) p.n_threads = atoi(need(a));
        else if (!strcmp(a, "-ngl") || !strcmp(a, "--n-gpu-layers")) p.n_gl_tgt = atoi(need(a));
        else if (!strcmp(a, "--pflash-drafter-ngl")) p.n_gl_dft = atoi(need(a));
        else if (!strcmp(a, "--pflash-drafter-cpu")) p.drafter_cpu = true;
        else if (!strcmp(a, "--pflash-drafter-yarn")) p.drafter_yarn = true;
        else if (!strcmp(a, "--main-gpu")) p.main_gpu = atoi(need(a));
        else if (!strcmp(a, "--tensor-split")) {
            char * v = strdup(need(a));
            char * tok = strtok(v, ",");
            int idx = 0;
            while (tok && idx < 2) {
                p.tensor_split[idx++] = (float) atof(tok);
                tok = strtok(nullptr, ",");
            }
            free(v);
        }
        else {
            fprintf(stderr, "error: unknown option %s\n", a);
            print_usage(argv[0]);
            return false;
        }
    }
    if (p.model_target.empty()) {
        fprintf(stderr, "error: target model required (-m)\n");
        return false;
    }
    if (p.mode != "dense" && p.model_drafter.empty()) {
        fprintf(stderr, "error: --pflash-drafter required for mode '%s'\n", p.mode.c_str());
        return false;
    }
    if (p.prompt.empty() && !p.prompt_file.empty()) {
        std::ifstream f(p.prompt_file, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        p.prompt = ss.str();
    }
    if (p.prompt.empty()) {
        fprintf(stderr, "error: empty prompt (use -p or -f)\n");
        return false;
    }
    if (p.mode != "score" && p.mode != "compress" && p.mode != "generate" && p.mode != "dense" && p.mode != "niah") {
        fprintf(stderr, "error: unknown mode '%s'\n", p.mode.c_str());
        return false;
    }
    if (p.mode == "niah" && p.multi_ratio.empty()) {
        fprintf(stderr, "error: niah mode requires --pflash-multi-ratio\n");
        return false;
    }
    return true;
}

static ggml_type kv_type_from_string(const std::string & s) {
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "f16")  return GGML_TYPE_F16;
    fprintf(stderr, "error: unknown KV type '%s'\n", s.c_str());
    exit(1);
}

// ---------------------------------------------------------------------------
// text round-trip compression (paper / Luce method)
// ---------------------------------------------------------------------------

static std::string tokens_to_text(const llama_vocab * vocab,
                                  const std::vector<llama_token> & tokens) {
    std::string text;
    for (int32_t t : tokens) {
        char buf[64];
        int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), false, false);
        if (n < 0) continue;
        text.append(buf, (size_t) n);
    }
    return text;
}

// re-encode with the target tokenizer; add_bos per target vocab
static std::vector<llama_token> text_to_tokens(const llama_vocab * vocab,
                                               const std::string & text) {
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> ids(1 + text.size());
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                           ids.data(), (int32_t) ids.size(), add_bos, false);
    GGML_ASSERT(n >= 0 && "tokenization failed");
    ids.resize(n);
    return ids;
}

// ---------------------------------------------------------------------------
// generation helpers (greedy)
// ---------------------------------------------------------------------------

static std::string generate_greedy(llama_context * ctx,
                                   const std::vector<llama_token> & prompt_ids,
                                   int n_gen, int n_threads,
                                   double * prefill_ms, double * t_gen_ms,
                                   double * ttft_ms) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int n_prompt = (int) prompt_ids.size();

    llama_sampler * smpl = llama_sampler_init_greedy();

    const auto t0 = std::chrono::steady_clock::now();
    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    batch.n_tokens = n_prompt;
    for (int i = 0; i < n_prompt; ++i) {
        batch.token[i]   = prompt_ids[i];
        batch.pos[i]     = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]  = 0;
    }
    batch.logits[n_prompt - 1] = 1; // only last token outputs logits

    if (llama_decode(ctx, batch)) { llama_batch_free(batch); return ""; }
    llama_batch_free(batch);
    const auto t1 = std::chrono::steady_clock::now();
    *prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // first token
    llama_token id = llama_sampler_sample(smpl, ctx, -1);
    llama_sampler_accept(smpl, id);
    const auto t2 = std::chrono::steady_clock::now();
    *ttft_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();

    std::string out = tokens_to_text(vocab, { id });

    // remaining tokens
    int n_eos = 0;
    for (int g = 1; g < n_gen; ++g) {
        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.n_tokens = 1;
        b1.token[0] = id;
        b1.pos[0]   = n_prompt + g - 1;
        b1.n_seq_id[0] = 1;
        b1.seq_id[0][0] = 0;
        b1.logits[0] = 1;
        if (llama_decode(ctx, b1)) { llama_batch_free(b1); break; }
        llama_batch_free(b1);
        id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        char buf[64];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), false, false);
        if (n > 0) out.append(buf, (size_t) n);
        if (id == llama_vocab_eos(vocab)) {
            n_eos++;
            if (n_eos >= 1) break;
        }
    }
    llama_sampler_free(smpl);
    const auto t3 = std::chrono::steady_clock::now();
    *t_gen_ms = std::chrono::duration<double, std::milli>(t3 - t1).count();
    return out;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    setlocale(LC_NUMERIC, "C");
    app_params p;
    if (!parse_args(argc, argv, p)) return 1;

    llama_backend_init();
    llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);

    // ---- load target ----
    // dense: full model now; compress/generate: vocab-only (full load for
    // generate happens after the drafter is freed, park/unpark style)
    llama_model * model_tgt = nullptr;
    llama_context * ctx_tgt = nullptr;
    const llama_vocab * vocab_tgt = nullptr;
    if (p.mode == "compress" || p.mode == "generate" || p.mode == "dense") {
        llama_model_params mparams_tgt = llama_model_default_params();
        mparams_tgt.n_gpu_layers = p.n_gl_tgt;
        mparams_tgt.main_gpu    = p.main_gpu;
        mparams_tgt.vocab_only  = (p.mode != "dense");
        if (!mparams_tgt.vocab_only) {
            mparams_tgt.split_mode  = LLAMA_SPLIT_MODE_TENSOR;
            static float ts_tgt[2] = { 0.0f, 0.0f };
            ts_tgt[0] = p.tensor_split[0];
            ts_tgt[1] = p.tensor_split[1];
            mparams_tgt.tensor_split = ts_tgt;
        }

        fprintf(stderr, "[pflash] loading target %s (vocab_only=%d)\n",
                p.model_target.c_str(), (int) mparams_tgt.vocab_only);
        model_tgt = llama_model_load_from_file(p.model_target.c_str(), mparams_tgt);
        if (!model_tgt) {
            fprintf(stderr, "[pflash] failed to load target model\n");
            return 1;
        }
        vocab_tgt = llama_model_get_vocab(model_tgt);

        // NOTE: for dense mode the context is created later, sized for the prompt
        if (!mparams_tgt.vocab_only && p.mode != "dense") {
            llama_context_params cparams_tgt = llama_context_default_params();
            cparams_tgt.n_ctx      = p.n_ctx > 0 ? p.n_ctx : llama_model_n_ctx_train(model_tgt);
            cparams_tgt.n_batch    = std::max(512, (int) cparams_tgt.n_ctx);
            cparams_tgt.n_ubatch   = 512;
            cparams_tgt.n_threads  = p.n_threads;
            cparams_tgt.n_threads_batch = p.n_threads * 2;
            ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
            if (!ctx_tgt) {
                fprintf(stderr, "[pflash] failed to init target context\n");
                return 1;
            }
        }
    }

    // ---- load drafter ----
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = p.drafter_cpu ? 0 : p.n_gl_dft;
    mparams_dft.main_gpu     = 0;

    llama_context_params cparams_dft = llama_context_default_params();
    cparams_dft.n_threads  = p.n_threads;
    cparams_dft.n_threads_batch = p.n_threads * 2;
    cparams_dft.type_k     = kv_type_from_string(p.kv_type);
    cparams_dft.type_v     = kv_type_from_string(p.kv_type);
    if (p.drafter_yarn) {
        // extrapolate the drafter beyond its native context (RoPE degradation)
        cparams_dft.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        cparams_dft.yarn_orig_ctx     = 40960; // drafter native ctx (from GGUF)
        fprintf(stderr, "[pflash] drafter: YaRN scaling (orig_ctx=40960)\n");
    }

    llama_model * model_dft = nullptr;
    llama_context * ctx_dft = nullptr;
    pflash_scorer scorer;
    scorer.set_params(p.pflash);
    if (p.mode != "dense") {
        fprintf(stderr, "[pflash] loading drafter %s\n", p.model_drafter.c_str());
        model_dft = llama_model_load_from_file(p.model_drafter.c_str(), mparams_dft);
        if (!model_dft) {
            fprintf(stderr, "[pflash] failed to load drafter model\n");
            return 1;
        }
        const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);
        (void) vocab_dft;

        // tokenize the prompt with the DRAFTER tokenizer (add BOS per drafter vocab)
        const llama_vocab * vd = llama_model_get_vocab(model_dft);
        const bool add_bos_d = llama_vocab_get_add_bos(vd);
        std::vector<llama_token> draft_ids(1 + p.prompt.size());
        int n_draft = llama_tokenize(vd, p.prompt.c_str(), (int32_t) p.prompt.size(),
                                     draft_ids.data(), (int32_t) draft_ids.size(),
                                     add_bos_d, false);
        GGML_ASSERT(n_draft >= 0 && "drafter tokenization failed");
        draft_ids.resize(n_draft);
        fprintf(stderr, "[pflash] drafter tokens: %d\n", n_draft);

        cparams_dft.n_ctx    = n_draft;
        cparams_dft.n_batch  = n_draft;
        cparams_dft.n_ubatch = std::min(p.n_ubatch_draft, std::max(1, n_draft));
        cparams_dft.cb_eval           = pflash_scorer::eval_cb;
        cparams_dft.cb_eval_user_data = scorer.capture_data();

        ctx_dft = llama_init_from_model(model_dft, cparams_dft);
        if (!ctx_dft) {
            fprintf(stderr, "[pflash] failed to init drafter context\n");
            return 1;
        }

        // ---- scoring ----
        pflash_result res;
        if (!scorer.run(ctx_dft, draft_ids, res)) {
            fprintf(stderr, "[pflash] scoring failed\n");
            return 1;
        }

        const auto & st = res.stats;
        fprintf(stderr,
            "\n[pflash] === scoring summary ===\n"
            "  tokens total          : %d\n"
            "  blocks total          : %d\n"
            "  blocks selected       : %d\n"
            "  keep ratio (requested): %.3f\n"
            "  keep ratio (actual)   : %.4f\n"
            "  draft time            : %.1f ms\n"
            "  score time            : %.1f ms\n"
            "  select time           : %.1f ms\n"
            "  total (scoring)       : %.1f ms\n"
            "  score min/mean/max    : %.6f / %.6f / %.6f\n"
            "  scoring layers        :", st.n_tokens, st.n_blocks, st.n_blocks_selected,
            p.pflash.keep_ratio, st.keep_ratio_actual,
            st.draft_time_ms, st.score_time_ms, st.select_time_ms, st.total_ms,
            st.min_score, st.mean_score, st.max_score);
        for (int il : scorer.layers_captured()) fprintf(stderr, " %d", il);
        fprintf(stderr, "\n\n");

        if (p.mode == "score") {
            fprintf(stderr, "[pflash] mode=score: done (no target prefill).\n");
            // top chunks by score (info only)
            fprintf(stderr, "[pflash] top-10 chunks (score): ");
            std::vector<std::pair<float,int>> rk;
            for (size_t c = 0; c < res.chunk_scores.size(); ++c) rk.emplace_back(res.chunk_scores[c], (int) c);
            std::sort(rk.begin(), rk.end(), [](auto & a, auto & b){ return a.first > b.first; });
            for (int i = 0; i < 10 && i < (int) rk.size(); ++i) {
                fprintf(stderr, "%d(%.4f) ", rk[i].second, rk[i].first);
            }
            fprintf(stderr, "\n");
            return 0;
        }

        if (p.mode == "niah") {
            // multi-ratio needle survival on the SAME scores
            std::string needle;
            if (!p.needle_file.empty()) {
                std::ifstream f(p.needle_file);
                std::stringstream ss; ss << f.rdbuf();
                needle = ss.str();
                // trim trailing whitespace (the needle file ends with \n)
                while (!needle.empty() && isspace((unsigned char) needle.back())) needle.pop_back();
            }
            const llama_vocab * vd = llama_model_get_vocab(model_dft);
            fprintf(stderr, "\n[pflash] === NIAH multi-ratio ===\n");
            fprintf(stderr, "%-10s %-12s %-12s %-10s %-10s\n",
                    "keep", "blocks_sel", "keep_actual", "needle", "kept_tokens");
            for (float ratio : p.multi_ratio) {
                pflash_result r2 = res; // keep the computed scores, re-select
                if (!scorer.select_for_ratio(r2, ratio)) {
                    fprintf(stderr, "ratio %.3f: selection failed\n", ratio);
                    continue;
                }
                std::string kept_text = tokens_to_text(vd, r2.kept_tokens);
                const bool found = needle.empty() || kept_text.find(needle) != std::string::npos;
                if (ratio == p.multi_ratio.front()) {
                    fprintf(stderr, "[pflash] niah debug: selected chunks @%.2f:", ratio);
                    for (int c : r2.selected_chunks) fprintf(stderr, " %d", c);
                    fprintf(stderr, "\n");
                    {
                        std::ofstream f("/tmp/pflash-results/kept_text.txt");
                        f << kept_text;
                    }
                    // per-chunk decode for the region around the needle
                    const int cs = std::max(1, p.pflash.chunk_size);
                    for (int c : r2.selected_chunks) {
                        if (c < 14 || c > 19) continue;
                        const int lo = c * cs;
                        const int hi = std::min((int) res.tokens_draft_used.size(), (c + 1) * cs);
                        std::vector<llama_token> span(res.tokens_draft_used.begin() + lo,
                                                      res.tokens_draft_used.begin() + hi);
                        std::string st = tokens_to_text(vd, span);
                        fprintf(stderr, "[pflash] chunk %d: '%s'\n", c, st.c_str());
                    }
                }
                fprintf(stderr, "%-10.3f %-12d %-12.4f %-10s %-10zu\n",
                        ratio, r2.stats.n_blocks_selected, r2.stats.keep_ratio_actual,
                        found ? "YES" : "no", r2.kept_tokens.size());
            }
            return 0;
        }

        // ---- compression: text round-trip ----
        const int cs = std::max(1, p.pflash.chunk_size);
        std::string compressed_text;
        int prev_chunk = -2;
        for (int c : res.selected_chunks) {
            if (c > prev_chunk + 1) compressed_text += "\n\n"; // delimiter between non-contiguous spans
            prev_chunk = c;
            const int lo = c * cs;
            const int hi = std::min(n_draft, (c + 1) * cs);
            std::vector<llama_token> span(draft_ids.begin() + lo, draft_ids.begin() + hi);
            compressed_text += tokens_to_text(llama_model_get_vocab(model_dft), span);
        }

        fprintf(stderr, "[pflash] compressed text length: %zu chars\n", compressed_text.size());

        // re-encode with the TARGET tokenizer
        const std::vector<llama_token> tgt_compressed = text_to_tokens(vocab_tgt, compressed_text);
        fprintf(stderr, "[pflash] target tokens: original prompt -> compressed\n");
        const bool add_bos_t = llama_vocab_get_add_bos(vocab_tgt);
        std::vector<llama_token> tgt_orig(1 + p.prompt.size());
        int n_orig = llama_tokenize(vocab_tgt, p.prompt.c_str(), (int32_t) p.prompt.size(),
                                    tgt_orig.data(), (int32_t) tgt_orig.size(), add_bos_t, false);
        tgt_orig.resize(std::max(0, n_orig));
        fprintf(stderr, "  original : %zu tokens\n", tgt_orig.size());
        fprintf(stderr, "  compressed: %zu tokens (ratio %.3f)\n",
                tgt_compressed.size(), (double) tgt_compressed.size() / (double) std::max(1, (int) tgt_orig.size()));

        if (p.mode == "compress") {
            std::ofstream f("/tmp/pflash-results/compressed.txt");
            f << compressed_text;
            f.close();
            fprintf(stderr, "[pflash] mode=compress: done. compressed text saved to /tmp/pflash-results/compressed.txt\n");
            return 0;
        }

        // ---- generate: free the drafter, then load the full target (park/unpark) ----
        fprintf(stderr, "[pflash] freeing drafter (VRAM) ...\n");
        llama_free(ctx_dft);
        llama_model_free(model_dft);
        ctx_dft = nullptr;
        model_dft = nullptr;

        llama_model_params mparams_tgt = llama_model_default_params();
        mparams_tgt.n_gpu_layers = p.n_gl_tgt;
        mparams_tgt.main_gpu    = p.main_gpu;
        mparams_tgt.split_mode  = LLAMA_SPLIT_MODE_TENSOR;
        static float ts_tgt2[2] = { 0.0f, 0.0f };
        ts_tgt2[0] = p.tensor_split[0];
        ts_tgt2[1] = p.tensor_split[1];
        mparams_tgt.tensor_split = ts_tgt2;

        fprintf(stderr, "[pflash] loading target (full) %s\n", p.model_target.c_str());
        model_tgt = llama_model_load_from_file(p.model_target.c_str(), mparams_tgt);
        if (!model_tgt) {
            fprintf(stderr, "[pflash] failed to load target model (full)\n");
            return 1;
        }
        vocab_tgt = llama_model_get_vocab(model_tgt);
        llama_context_params cparams_tgt = llama_context_default_params();
        // size the KV cache for the compressed prompt only (+slack) with q4_0 KV
        cparams_tgt.n_ctx      = (int) tgt_compressed.size() + 4096;
        cparams_tgt.n_batch    = std::max(512, (int) tgt_compressed.size() + 512);
        cparams_tgt.n_ubatch   = 512;
        cparams_tgt.type_k     = kv_type_from_string(p.tgt_kv_type);
        cparams_tgt.type_v     = kv_type_from_string(p.tgt_kv_type);
        cparams_tgt.n_threads  = p.n_threads;
        cparams_tgt.n_threads_batch = p.n_threads * 2;
        ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
        if (!ctx_tgt) {
            fprintf(stderr, "[pflash] failed to init target context\n");
            return 1;
        }

        // ---- generate: target prefill on compressed prompt ----
        double prefill_ms = 0, gen_ms = 0, ttft_ms = 0;
        std::string out = generate_greedy(ctx_tgt, tgt_compressed, p.n_gen, p.n_threads,
                                          &prefill_ms, &gen_ms, &ttft_ms);
        fprintf(stderr,
            "\n[pflash] === generate (PFlash) ===\n"
            "  target prompt tokens  : %zu (was %zu)\n"
            "  prefill time          : %.1f ms\n"
            "  TTFT                  : %.1f ms\n"
            "  decode time           : %.1f ms\n"
            "\n[pflash] output:\n%s\n",
            tgt_compressed.size(), tgt_orig.size(), prefill_ms, ttft_ms, gen_ms, out.c_str());
        return 0;
    }

    // ---- dense mode: reference generation on the FULL prompt ----
    const bool add_bos_t = llama_vocab_get_add_bos(vocab_tgt);
    std::vector<llama_token> tgt_orig(1 + p.prompt.size());
    int n_orig = llama_tokenize(vocab_tgt, p.prompt.c_str(), (int32_t) p.prompt.size(),
                                tgt_orig.data(), (int32_t) tgt_orig.size(), add_bos_t, false);
    GGML_ASSERT(n_orig >= 0);
    tgt_orig.resize(n_orig);
    fprintf(stderr, "[pflash] dense mode: %zu target tokens\n", tgt_orig.size());
    {
        // recreate the target context sized for the full prompt with q4_0 KV
        llama_free(ctx_tgt);
        llama_context_params cparams_tgt = llama_context_default_params();
        cparams_tgt.n_ctx      = p.n_ctx > 0 ? p.n_ctx : (int) tgt_orig.size() + 4096;
        cparams_tgt.n_batch    = std::max(512, (int) tgt_orig.size() + 512);
        cparams_tgt.n_ubatch   = 512;
        cparams_tgt.type_k     = kv_type_from_string(p.tgt_kv_type);
        cparams_tgt.type_v     = kv_type_from_string(p.tgt_kv_type);
        cparams_tgt.n_threads  = p.n_threads;
        cparams_tgt.n_threads_batch = p.n_threads * 2;
        ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
        if (!ctx_tgt) {
            fprintf(stderr, "[pflash] failed to init target context (dense)\n");
            return 1;
        }
    }
    double prefill_ms = 0, gen_ms = 0, ttft_ms = 0;
    std::string out = generate_greedy(ctx_tgt, tgt_orig, p.n_gen, p.n_threads,
                                      &prefill_ms, &gen_ms, &ttft_ms);
    fprintf(stderr,
        "\n[pflash] === generate (dense baseline) ===\n"
        "  target prompt tokens  : %zu\n"
        "  prefill time          : %.1f ms\n"
        "  TTFT                  : %.1f ms\n"
        "  decode time           : %.1f ms\n"
        "\n[pflash] output:\n%s\n",
        tgt_orig.size(), prefill_ms, ttft_ms, gen_ms, out.c_str());
    return 0;
}
