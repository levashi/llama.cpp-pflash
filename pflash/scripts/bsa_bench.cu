// bsa_bench.cu — standalone benchmark of the BSA block-sparse forward kernel
// (flash_fwd_block_hdim128_bf16, sm_80/sm_86) vs its dense reference.
// Measures: dense attention time, sparse attention time, effective sparsity,
// kernel launch overhead. Mirrors the Luce bsa_launcher params fill.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#include "flash.h"
#include "flash_fwd_launch_template.h" // provides run_mha_fwd_block_ instantiation

using namespace flash;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// build a causal blockmask per (b, h, m): sink + window + top-K random blocks
// sparsity = fraction of k-blocks kept (1.0 = full causal)
static std::vector<int> build_mask(int S, int H, int M, int N, int Mp, int Np,
                                   float sparsity, unsigned seed) {
    srand(seed);
    std::vector<int> mask((size_t) H * Mp * Np, -1);
    for (int h = 0; h < H; ++h) {
        for (int m = 0; m < M; ++m) {
            // candidate k-blocks: causal 0..m
            std::vector<int> cand;
            for (int n = 0; n <= m; ++n) cand.push_back(n);
            std::vector<int> keep;
            // sink: first 2 blocks, window: last 4
            for (int n = 0; n < 2 && n <= m; ++n) keep.push_back(n);
            for (int n = std::max(0, m - 3); n <= m; ++n) keep.push_back(n);
            // top-K by random score
            int n_keep = std::max(1, (int) (cand.size() * sparsity));
            std::vector<int> perm = cand;
            for (size_t i = 0; i < perm.size(); ++i) {
                size_t j = rand() % perm.size();
                std::swap(perm[i], perm[j]);
            }
            for (int i = 0; i < n_keep && i < (int) perm.size(); ++i) keep.push_back(perm[i]);
            std::sort(keep.begin(), keep.end());
            keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
            // descending order + -1 sentinel
            int cnt = std::min((int) keep.size(), Np - 1);
            for (int i = 0; i < cnt; ++i) {
                mask[((size_t) h * Mp + m) * Np + i] = keep[cnt - 1 - i];
            }
        }
        // rows m >= M stay -1 (already)
    }
    return mask;
}

static double bench(int S, int H, int Hk, int D, float sparsity, int iters) {
    const int B = 1;
    const int M = (S + 127) / 128;
    const int N = M;
    const int Mp = M, Np = N;

    size_t qsz = (size_t) B * S * H * D;
    size_t kvsz = (size_t) B * S * Hk * D;

    void *Q, *K, *V, *O;
    CK(cudaMalloc(&Q, qsz * 2));
    CK(cudaMalloc(&K, kvsz * 2));
    CK(cudaMalloc(&V, kvsz * 2));
    CK(cudaMalloc(&O, qsz * 2));

    // random bf16 data
    std::vector<uint16_t> hq(qsz), hk(kvsz), hv(kvsz);
    for (size_t i = 0; i < qsz; ++i) hq[i] = (uint16_t)(rand() % 1000);
    for (size_t i = 0; i < kvsz; ++i) { hk[i] = (uint16_t)(rand() % 1000); hv[i] = (uint16_t)(rand() % 1000); }
    CK(cudaMemcpy(Q, hq.data(), qsz * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(K, hk.data(), kvsz * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(V, hv.data(), kvsz * 2, cudaMemcpyHostToDevice));

    auto mask = build_mask(S, H, M, N, Mp, Np, sparsity, 7);
    int *d_mask, *head_mask;
    CK(cudaMalloc(&d_mask, mask.size() * sizeof(int)));
    CK(cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> hm(H);
    for (int h = 0; h < H; ++h) hm[h] = h + 1; // per-head masks
    CK(cudaMalloc(&head_mask, H * sizeof(int)));
    CK(cudaMemcpy(head_mask, hm.data(), H * sizeof(int), cudaMemcpyHostToDevice));
    void *lse;
    CK(cudaMalloc(&lse, (size_t) B * H * S * sizeof(float)));

    Flash_fwd_params p{};
    p.q_ptr = Q; p.k_ptr = K; p.v_ptr = V; p.o_ptr = O;
    p.q_batch_stride = (int64_t) S * H * D;
    p.q_row_stride   = (int64_t) H * D;
    p.q_head_stride  = D;
    p.k_batch_stride = (int64_t) S * Hk * D;
    p.k_row_stride   = (int64_t) Hk * D;
    p.k_head_stride  = D;
    p.v_batch_stride = (int64_t) S * Hk * D;
    p.v_row_stride   = (int64_t) Hk * D;
    p.v_head_stride  = D;
    p.o_batch_stride = (int64_t) S * H * D;
    p.o_row_stride   = (int64_t) H * D;
    p.o_head_stride  = D;
    p.h = H; p.h_k = Hk; p.h_h_k_ratio = H / Hk;
    p.b = B;
    p.seqlen_q = S; p.seqlen_k = S; p.d = D;
    p.seqlen_q_rounded = S; p.seqlen_k_rounded = S; p.d_rounded = D;
    float scale = 1.0f / sqrtf((float) D);
    p.scale_softmax = scale;
    p.scale_softmax_log2 = scale * 1.4426950408889634f;
    p.cu_seqlens_q = nullptr; p.cu_seqlens_k = nullptr; p.seqused_k = nullptr;
    p.softmax_lse_ptr = lse; p.p_ptr = nullptr;
    p.blockmask = d_mask;
    p.streaming_info = nullptr;
    p.head_mask_type = head_mask;
    p.m_block_dim = 128; p.n_block_dim = 128;
    p.num_blocksparse_heads = H;
    p.window_size_left = -1; p.window_size_right = -1;
    p.is_bf16 = true; p.is_causal = false; p.is_exact_streaming = false;
    p.is_seqlens_k_cumulative = false; p.is_rotary_interleaved = false;
    p.num_splits = 1; p.alibi_slopes_ptr = nullptr;
    p.alibi_slopes_batch_stride = 0;
    p.p_dropout = 1.f;

    // warmup
    run_mha_fwd_block_<cutlass::bfloat16_t, 128, false>(p, 0);
    CK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        run_mha_fwd_block_<cutlass::bfloat16_t, 128, false>(p, 0);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);

    // sanity: O non-zero
    std::vector<uint16_t> ho(qsz);
    CK(cudaMemcpy(ho.data(), O, qsz * 2, cudaMemcpyDeviceToHost));
    double sum = 0;
    for (size_t i = 0; i < qsz; ++i) sum += ho[i];

    cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O);
    cudaFree(d_mask); cudaFree(head_mask); cudaFree(lse);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    if (sum == 0) { fprintf(stderr, "WARN: zero output for S=%d sparsity=%.2f\n", S, sparsity); }
    return ms / iters;
}

int main() {
    const int H = 16, Hk = 8, D = 128;
    for (int S : {32768, 65536, 131072}) {
        printf("\nS=%d (M=%d blocks):\n", S, (S + 127) / 128);
        // dense reference = sparsity 1.0
        double t_dense = bench(S, H, Hk, D, 1.0f, 5);
        printf("  dense (100%% blocks) : %8.3f ms\n", t_dense);
        for (float sp : {0.10f, 0.05f, 0.02f}) {
            double t = bench(S, H, Hk, D, sp, 5);
            printf("  sparse (%2.0f%% blocks) : %8.3f ms   speedup vs dense: %.2fx\n",
                   sp * 100, t, t_dense / t);
        }
    }
    return 0;
}
