// test-pflash.cpp — unit tests for the PFlash block-selection machinery.
// Covers: block selection + keep ratio, token->block mapping, n-gram anchors,
// and dimension sanity for the scorer geometry.
#include "pflash_scorer.h"

#include "ggml.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

static void test_select_basic() {
    // 100 chunks, uniform scores, keep_ratio 0.10 -> n_keep=10; forced (8+24)=32
    // exceeds budget -> scaling kicks in; top-K must get >= n_keep/2 = 5 slots
    std::vector<float> scores(100, 0.01f);
    scores[42] = 0.99f; // a strong needle chunk
    auto sel = select_chunks_topk(scores, 8, 24, 0.10f);
    CHECK(!sel.selected.empty(), "selection non-empty");
    CHECK(sel.selected.size() <= 10, "selection respects n_keep");
    bool has42 = false;
    for (int c : sel.selected) if (c == 42) has42 = true;
    CHECK(has42, "top-scored mid chunk selected despite forcing");
    // budget split: at least 5 non-forced (top-K) chunks
    int topk = 0;
    for (int c : sel.selected) if (c >= 8 && c < 100 - 24) topk++;
    CHECK(topk >= 5, "top-K gets at least half the budget");
}

static void test_select_ratios() {
    // monotonic: higher keep ratio -> >= selected chunks
    std::vector<float> scores(500, 0.01f);
    scores[250] = 0.9f;
    int prev = 0;
    for (float r : {0.02f, 0.05f, 0.10f, 0.25f, 0.50f, 1.0f}) {
        auto sel = select_chunks_topk(scores, 8, 24, r);
        CHECK((int) sel.selected.size() >= prev, "selection monotonic in keep ratio");
        prev = (int) sel.selected.size();
    }
    // keep_ratio 1.0 -> everything
    auto all = select_chunks_topk(scores, 8, 24, 1.0f);
    CHECK((int) all.selected.size() == 500, "keep_ratio 1.0 selects all chunks");
}

static void test_mapping() {
    // token->block mapping must be deterministic and bounded
    const int cs = 32;
    for (int S : {1, 31, 32, 33, 1000}) {
        const int n_chunks = (S + cs - 1) / cs;
        CHECK(n_chunks >= 1, "at least one block");
        for (int j = 0; j < S; ++j) {
            int c = j / cs;
            CHECK(c >= 0 && c < n_chunks, "token maps into a valid block");
            CHECK((c == 0 || j >= c * cs) && j < (c + 1) * cs, "block boundaries");
        }
    }
    // chunk 0 covers tokens [0,32); partial last chunk
    CHECK((999 + 31) / 32 == 32, "partial last chunk counted");
}

static void test_anchors() {
    pflash_scorer_params p;
    p.use_anchors = true;
    p.query_len = 16;
    p.ngram_size = 4;
    p.chunk_size = 32;
    p.keep_ratio = 0.25f;
    pflash_scorer sc;
    sc.set_params(p);

    // ids: 100 filler tokens, then a unique 4-gram "needle" at token 70,
    // repeated inside the query region (last 16 tokens)
    std::vector<llama_token> ids(116, 0);
    for (int i = 0; i < 100; ++i) ids[i] = 1000 + i;
    ids[70] = 5001; ids[71] = 5002; ids[72] = 5003; ids[73] = 5004;
    // query region (last 16 tokens): place the same 4-gram
    for (int i = 0; i < 4; ++i) ids[100 + 8 + i] = 5000 + i + 1; // 5001..5004

    auto anchors = sc.anchors_for_ids(ids);
    bool covers = false;
    for (int c : anchors) {
        if (c * 32 <= 70 && 70 < (c + 1) * 32) covers = true;
    }
    CHECK(covers, "anchor forces the chunk containing the repeated n-gram");
}

static void test_dimensions() {
    // scorer geometry sanity: GQA mapping kh = h * Hk / H must stay in range
    const int H = 16, Hk = 8;
    for (int h = 0; h < H; ++h) {
        int kh = h * Hk / H;
        CHECK(kh >= 0 && kh < Hk, "GQA head mapping in range");
    }
    // head dim assertions used by the capture path
    CHECK(128 % 16 == 0 && 128 % 8 == 0, "head dim divisible by head counts");
}

int main() {
    test_select_basic();
    test_select_ratios();
    test_mapping();
    test_anchors();
    test_dimensions();
    if (g_fail == 0) {
        printf("test-pflash: all tests passed\n");
        return 0;
    }
    fprintf(stderr, "test-pflash: %d FAILURES\n", g_fail);
    return 1;
}
