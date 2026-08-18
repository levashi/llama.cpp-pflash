# BENCHMARK.md — résultats (en cours)

Machine : 2× RTX 3060 12 GB (sm_86), Ryzen 5 3600, CUDA 12.0.140, driver 580.17
Build : /tmp/llama.cpp-pflash (commit 6b4344e, Release, GGML_CUDA=ON, sm_86, FA on)
Target : Qwen3.8-27B-IQ4_NL.gguf (qwen35 hybride, 65 couches, 15,21 GiB)
Drafter : Qwen3-0.6B-Q8_0.gguf (qwen3, 28 couches, 0,6B)
Config : KV q4_0/q4_0, FA on, n_batch=512, n_ubatch=512, tensor-split 1/1, 6 threads

## 1. Baseline dense (llama-bench, 2 GPU, warm, r=2)

| ctx | pp tok/s (q4_0 KV) | tg tok/s | pp tok/s (f16 KV) | prefill (q4_0) |
|-----|--------------------|----------|-------------------|----------------|
| 4K  | 812.91 ± 0.87      | 33.21    | 813.91 ± 0.13     | ~5,0 s  |
| 8K  | 820.03 ± 2.15      | 33.00    | 802.49 ± 0.28     | ~10,0 s |
| 16K | 778.76 ± 3.17      | 32.95    | 772.29 ± 3.50     | ~21,0 s |
| 32K | 722.97 ± 0.15      | 32.94    | —                 | ~45,3 s |
| 64K | 634.22 ± 2.51      | 32.91    | —                 | ~103,3 s |
| 96K | 566.57 ± 0.17      | 32.92    | —                 | ~173,5 s |
| 128K| 513.53 ± 0.44      | —        | —                 | ~255,3 s |

Notes : le KV q4_0 tient jusqu'à 128K sur 2 GPU (10123 MiB/GPU au chargement 128K).
prefill = ctx / pp. Le pp tok/s baisse avec le contexte (attention O(S²)).

## 2. PFlash (en cours — drafter GPU + prefill compressé)

Métrique : prefill_time_PFlash = draft_ms + score_ms + select_ms + prefill_ms(compressé)
speedup = prefill_dense / prefill_time_PFlash (même prompt, même hardware, greedy).

(à compléter après bench_pflash.sh)

## 3. NIAH (scoring) — matrice 16K-128K × positions × keep ratios

Fichier : /tmp/pflash-results/niah/niah_results.csv (en cours)

## 2bis. PFlash vs dense (mesuré, même prompt, greedy, keep 0.10)

| ctx | tokens | compressé | dense préfill | draft | score | préfill PFlash | total PFlash | **speedup** |
|-----|--------|-----------|---------------|-------|-------|----------------|--------------|-------------|
| 4K  | 2388 | 383  | 3.04 s | 0.27 s | 0.04 s | 0.62 s | 0.93 s | **3.28×** |
| 8K  | 4843 | 934  | 5.96 s | 0.62 s | 0.07 s | 1.29 s | 1.99 s | **3.00×** |
| 16K | 9834 | 1696 | 12.19 s | 1.53 s | 0.16 s | 2.20 s | 3.89 s | **3.13×** |
| 32K | 19755 | 3860 | 25.46 s | 3.86 s | 0.36 s | 4.82 s | 9.03 s | **2.82×** |
| 64K | 39576 | 7853 | 55.66 s | 11.01 s | 0.83 s | 9.75 s | 21.59 s | **2.58×** |
| 128K | 79385 | 15618 | 129.00 s | 35.08 s | 1.86 s | 20.41 s | 57.35 s | **2.25×** |

Speedup = dense_prefill / (draft + score + select + préfill_compressé). Le speedup
baisse avec le contexte car le drafter dense (attention O(S²)) domine à 64K+.
Fichier complet : bench/pflash_vs_dense.csv

## 3. NIAH (scoring) — matrice finale (ancres filtrées)

80 cas (4 ctx × 4 positions × 5 keep ratios) :

| ctx | 0.50 | 0.25 | 0.10 | 0.05 | 0.02 |
|-----|------|------|------|------|------|
| 16K | 4/4 | 4/4 | 4/4 | 3/4 | 1/4 |
| 32K | 4/4 | 4/4 | 4/4 | 2/4 | 1/4 |
| 64K | 4/4 | 4/4 | 3/4 | 2/4 | 1/4 |
| 128K | 4/4 | 4/4 | 4/4 | 3/4 | 3/4 |

Total : 63/80 (78%) ; keep ≥ 0.10 : 47/48 (98%).
Échecs : budget trop serré (keep ≤ 0.05) + needle au-delà du contexte natif drafter
(positions > ~40K aux contextes 64K/128K).
Fichier : niah/niah_results.csv

## 4. Kernel BSA block-sparse (sm_86, harness standalone)

flash_fwd_block_hdim128_bf16_sm80 (compilé -arch=sm_86, nvcc 12.0) :
attention drafter H=16, D=128, masque causal + top-K :

| S | dense 100% | 10% blocs | 5% blocs | 2% blocs |
|---|-----------|-----------|----------|----------|
| 32K | 177 ms | 25.5 ms (6.9×) | 17.4 ms (10.2×) | 12.1 ms (14.6×) |
| 64K | 707 ms | 84.9 ms (8.3×) | 51.1 ms (13.8×) | 31.6 ms (22.4×) |
| 128K | 2831 ms | 311.8 ms (9.1×) | 171.3 ms (16.5×) | 88.4 ms (32.0×) |

Le kernel sparse est réellement plus rapide que le dense sur sm_86 (RTX 3060).
Non intégré au forward du drafter (work futur) — le draft_time du §2bis reste dense.

## 5. Qualité end-to-end

Cf. QUALITY.md : 4/5 exact, 1/5 partiel (réponse correcte présente).
