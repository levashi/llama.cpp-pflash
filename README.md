# llama.cpp + PFlash — experimental speculative prefill

<a href="https://github.com/ggml-org/llama.cpp"><img alt="llama.cpp base" src="https://img.shields.io/badge/base-llama.cpp%20%40%207e4c0a968-blue"></a>
<a href="https://github.com/levashi/llama.cpp-pflash"><img alt="status" src="https://img.shields.io/badge/pflash-experimental-orange"></a>
<a href="https://opencode.ai"><img alt="AI written" src="https://img.shields.io/badge/written%20with-opencode-8A2BE2"></a>

**PFlash** ("P"-refill Flash) is an experimental implementation of *speculative prefill* for
[llama.cpp](https://github.com/ggml-org/llama.cpp): a tiny draft model scores which parts of a
long prompt actually matter, the prompt is compressed to the surviving blocks, and the real
model only prefills that. The target never sees the full 128K prompt — it prefills a few
thousand tokens instead.

- **Base:** llama.cpp at upstream commit [`7e4c0a968`](https://github.com/ggml-org/llama.cpp/commit/7e4c0a96880dae4fc4268ad441f8a6446bd5460a) (`master`, 2026-08-14), unmodified except for the PFlash integration described below.
- **PFlash is OFF by default.** Without the flags, `llama-server` and the rest of llama.cpp behave exactly as upstream.

> ## ⚠️ AI-written code — disclosure
>
> The entire PFlash integration in this repository (scoring engine, CLI tool, server hook,
> tests) was **written by an AI agent** running on [opencode](https://opencode.ai), and then
> benchmarked and used in production by the repo maintainer. No human wrote these lines. That
> is why the code is deliberately kept small, commented, and isolated (see "Code layout"):
> every line is reviewable. Treat this as an experimental research prototype, not production
> software.

---

## What this is — and what it is not

PFlash accelerates **prefill / time-to-first-token (TTFT)** for long prompts. It does *not*
speed up token generation.

It is closely related to, but distinct from, **DFlash**
([*DFlash: Block Diffusion for Flash Speculative Decoding*](https://arxiv.org/abs/2602.06036)),
which is a *decoding*-side technique: a small block-diffusion draft model proposes token
blocks that the target verifies. DFlash is already supported upstream in llama.cpp
(`--spec-type draft-dflash`).

| | PFlash (this repo) | DFlash (upstream) |
|---|---|---|
| Side | prefill (TTFT) | decoding (tok/s) |
| What the drafter does | importance-scores prompt tokens, compresses the prompt | proposes draft token blocks |
| Training-free? | yes | no (needs a trained DFlash draft checkpoint) |
| Quality | lossy (compression, calibrated) | lossless (speculative verification) |

The two are **orthogonal and stackable**: compress the prompt with PFlash, then speculate
during decoding with DFlash (or EAGLE/MTP).

### Inspiration (papers)

PFlash implements the speculative-prefill mechanism from:

- **Cross-Family Speculative Prefill: Training-Free Long-Context Compression with Small
  Draft Models** — Upasani et al. (SambaNova), ICLR 2026 Workshop,
  [arXiv:2603.02631](https://arxiv.org/abs/2603.02631). The paper that *did* PFlash in spirit:
  a small draft model from one model family scores token importance for a target from another
  family; attention-based importance transfers across families; the compressed prompt is
  re-encoded with the target tokenizer and given fresh contiguous position IDs.
- **Speculative Prefill: Turbocharging TTFT with Lightweight and Training-Free Token
  Importance Estimation** — Liu, Chen, Zhang, ICML 2025,
  [arXiv:2502.02789](https://arxiv.org/abs/2502.02789). The original Q-hook formulation that
  the SambaNova paper builds on.
- **FlashPrefill: Block-Sparse Attention for Long-Context Prefill** — Fan et al., 2026,
  [arXiv:2603.06199](https://arxiv.org/abs/2603.06199). Block-sparse attention that keeps the
  *drafter* fast at very long context. We benchmarked its BSA kernel standalone
  (`pflash/scripts/bsa_bench.cu`, 7-32x over dense on sm_86) but have **not** integrated it
  into the drafter forward yet (see Limitations).

The open-source C++/CUDA reference implementation of this approach is
[Luce PFlash](https://github.com/Luce-Org/lucebox-hub/tree/main/pflash) (Luce-Org), which this
work was developed against. PFlash here is a self-contained, portable re-implementation inside
llama.cpp itself.

---

## How it works

```
long prompt (e.g. 128K tokens)
  │
  ├─ 1. tokenize with the DRAFTER's tokenizer
  │
  ├─ 2. drafter llama_decode()  ──  ggml eval callback captures the
  │        last 5 layers' pre-RoPE K / Q tensors     (no model code changes)
  │
  ├─ 3. CPU scoring (tail-attention):
  │        r[t,j] = max_l max_h softmax_j( Q_tail[t,h] · K[j,h] / √D )   (causal)
  │        mean over the 8-token tail window → AvgPool(13)
  │        → average per 32-token chunk → chunk scores
  │
  ├─ 4. block selection:
  │        top-K chunks (keep_ratio)  +  forced head (8) / tail (24) chunks
  │        +  n-gram anchors (4-grams of the last 48 prompt tokens force the
  │            chunks around their occurrences — protects repeated keywords)
  │
  ├─ 5. text round-trip:
  │        decode kept spans with the drafter vocab, join with "\n\n",
  │        re-encode with the TARGET vocab → fresh contiguous positions
  │        (cross-tokenizer safe, per the cross-family paper)
  │
  ├─ 6. drafter freed (VRAM)
  │
  └─ 7. target: dense prefill of the compressed prompt (~5-10% of tokens)
             → normal decoding from there
```

### Key implementation choices

- **No model changes.** The drafter runs through a normal `llama_decode()`. Per-layer
  pre-RoPE `Kcur_normed-{il}` / `Qcur_normed-{il}` tensors are captured with the public
  `ggml_backend_sched_eval_callback` (exposed through `llama_context_params.cb_eval`).
  This works with any model whose graph exposes these tensor names — no per-arch C++ added.
- **Pre-RoPE (NoPE) scoring.** Scoring on RoPE'd keys buries early "needles" in the distance
  decay; the reference work found pre-RoPE K/Q is required for long-range retrieval. Hence
  `use_nope = true` by default.
- **Aggregation: max over heads and layers, mean over the tail lookahead.** Matches the
  papers; robust single scalar per position.
- **Chunked top-K, not per-token.** 32-token chunks with forced head/tail chunks keep
  document structure intact; n-gram anchors protect query keywords that the attention
  scores underestimate.
- **All score math on CPU, in C++.** No GPU scoring kernel yet — simple, debuggable,
  portable. At 128K the CPU scorer costs ~1.9 s, acceptable next to the drafter forward.
- **Cross-vocab text round-trip.** Draft and target tokenizers rarely match; kept spans are
  decoded with the drafter vocab and re-encoded with the target vocab, with *new contiguous*
  positions (the paper's method) — no position alignment across tokenizers.
- **Park/unpark memory management.** Drafter + target do not coexist. CLI tool: score with
  the drafter alone, `llama_free`, then load the target. Server: the drafter is lazily
  loaded on a single GPU and unloaded after each request, so the target keeps the VRAM it
  already had.
- **Server hook is a single, early, idempotent point.** Compression happens in the
  `PROMPT` phase, once per slot, before the first prefill decode; multimodal prompts are
  skipped; everything else flows through the normal server pipeline unchanged.

### Code layout

| Path | What it is |
|---|---|
| `common/pflash.h`, `common/pflash.cpp` | Scoring engine (K/Q capture, CPU math, selection) + `common_pflash_compress()` used by the server + drafter load/unload helper |
| `examples/pflash/llama-pflash.cpp` | Standalone CLI tool: modes `score`, `niah`, `compress`, `generate`, `dense` (reference) |
| `examples/pflash/pflash_scorer.{h,cpp}` | Scorer core (used by the tool and unit tests) |
| `tests/test-pflash.cpp` | Unit tests (selection budget/top-K, keep-ratio monotonicity, token→chunk mapping, anchors, GQA dims) — no model needed |
| `common/arg.cpp`, `common/common.h`, `common/CMakeLists.txt`, `examples/CMakeLists.txt`, `tests/CMakeLists.txt`, `tools/server/server-common.h`, `tools/server/server-context.cpp` | Minimal integration: 4 CLI flags, a params struct, and the server PROMPT-phase hook |
| `pflash/docs/` | Development notes (in French): architecture, implementation, benchmarks, quality, honest limitations |
| `pflash/scripts/` | Benchmark/NIAH/quality harnesses + standalone BSA kernel benchmark |

Total surface added to the upstream tree: ~2.4 kLOC — ~1.3 kLOC standalone tool
(`llama-pflash` + tests), ~0.8 kLOC shared scoring engine (`common/pflash.*`), and ~100
lines of server/CLI integration.

---

## Supported model panel

**This implementation is only realized for a specific, calibrated panel of models.** It is
not a general-purpose feature. Validated and expected to work:

- **Targets:** Qwen3.x-family models that expose the standard pre-RoPE normed K/Q graph
  tensors (e.g. **Qwen3.8-27B**, `qwen35` hybrid attention + SSM, 262K context, IQ4_NL).
  Anything else: the scoring code is arch-agnostic, but you are on your own — tensor naming,
  keep-ratio calibration and quality are untested.
- **Drafters:** small Qwen3.x models. Calibrated:
  - `Qwen3-0.6B` (~0.6B, **40K native context** — scores degrade for prompt positions
    beyond ~40K; only useful up to ~32K-64K source length),
  - `Qwen3.5-0.8B` (262K native context — the recommended drafter for long prompts;
    1.19 GB in Q8_K_XL).
- **Cross-vocab pairs** drafter ≠ target tokenizer are supported via the text round-trip
  (that is the common case: `Qwen3.5-0.8B` drafter for a `Qwen3.8-27B` target).

The drafter's **native context matters** (experimental finding, see
[`pflash/docs/LIMITATIONS.md`](pflash/docs/LIMITATIONS.md)): a 40K-context drafter reliably
scores positions within ~40K and mis-ranks deeper needles beyond it. Pick the drafter
according to your source length.

Other panels (LLaMA targets, other drafters, >27B MoE targets, …) were **not** validated and
need keep-ratio + anchor re-calibration before use.

---

## Building

Standard llama.cpp build (see [docs/build.md](docs/build.md)). CUDA is the tested backend;
the scoring math itself is CPU:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j --target llama-server llama-pflash test-pflash
```

Unit tests (no model required):

```bash
cd build && ctest -R pflash --output-on-failure
```

---

## Usage

### llama-server (transparent compression)

```bash
llama-server -m target-27B.gguf \
  --pflash-mode auto \
  --pflash-drafter /path/to/Qwen3.5-0.8B.gguf \
  --pflash-keep-ratio 0.10 \
  --pflash-threshold 32000
```

- `--pflash-mode off|auto|always` (default `off` = upstream behavior)
- `--pflash-keep-ratio` — fraction of blocks kept (0.10 is the calibrated default here)
- `--pflash-threshold` — `auto` mode only compresses prompts with ≥ N tokens

On a long request you will see the compression happen once, then the normal flow:

```
PFlash: prompt 9864 -> 1883 tokens (keep 0.191, draft 1284 ms, score 3 ms, sel 0 ms)
```

Notes:
- With `GGML_CUDA` and constrained VRAM, set `GGML_CUDA_DISABLE_GRAPHS=1` so the lazily
  created drafter context does not reserve graph memory.
- The drafter loads on a single GPU (GPU 0) to avoid colliding with a target split over
  several GPUs.
- Each compressed request is re-scored (compressed prompts do not share prefix cache).

### llama-pflash (standalone tool)

Modes: `score` (scores only + stats), `compress` (compressed text out), `niah`
(multi-ratio NIAH retrieval eval), `generate` (full pipeline: compress → dense prefill →
decode), `dense` (baseline of the same binary, for A/B comparison):

```bash
llama-pflash -m target-27B.gguf \
  --pflash-drafter Qwen3.5-0.8B.gguf \
  --pflash-mode generate \
  --pflash-keep-ratio 0.10 \
  -c 65536 -n 128 \
  --pflash-needle-file needle.txt \
  < prompt.txt > out.txt
```

Main flags: `--pflash-mode`, `--pflash-keep-ratio`, `--pflash-chunk`, `--pflash-lookahead`,
`--pflash-score-layers`, `--pflash-pool`, `--pflash-head-chunks` / `--pflash-tail-chunks`,
`--pflash-nope 0|1`, `--pflash-ubatch`, `--pflash-kv-type q8_0|q4_0|f16`,
`--pflash-drafter-ngl`, `--tensor-split`.

---

## Measured results (honest numbers)

Hardware: **2× RTX 3060 12 GB (sm_86), Ryzen 5 3600** — a real consumer setup, not a lab
box. Target `Qwen3.8-27B-IQ4_NL`, KV q4_0, flash attention.

CLI tool, `keep_ratio = 0.10`, drafter `Qwen3-0.6B` (dense forward):

| source ctx | tokens | after compress | dense prefill | PFlash total | speedup |
|---:|---:|---:|---:|---:|---:|
| 4K   |  2 388 |    383 |   3.0 s |  0.93 s | **3.3×** |
| 16K  |  9 834 |  1 696 |  12.2 s |  3.89 s | **3.1×** |
| 32K  | 19 755 |  3 860 |  25.5 s |  9.03 s | **2.8×** |
| 64K  | 39 576 |  7 853 |  55.7 s | 21.59 s | **2.6×** |
| 128K | 79 385 | 15 618 | 129.0 s | 57.35 s | **2.2×** |

Speedup shrinks with context because the *drafter's* dense O(S²) forward becomes the
bottleneck at 64K+ — this is exactly what the (not-yet-integrated) FlashPrefill block-sparse
kernel is meant to fix (standalone measurement: 7-32× over dense on sm_86).

Production server run (`Qwen3.8-27B` + `Qwen3.5-0.8B` drafter, keep 0.10): a 9 864-token
request compressed to 1 883 tokens — **prefill 2.76 s vs ~13.6 s dense**, correct answer in
both.

Quality (NIAH, single needle, 16K-128K × positions × keep ratios): **47/48 (98 %) at
keep ≥ 0.10**; keep ≤ 0.05 starts losing needles, and needles placed beyond the drafter's
native context are not reliably retrieved. Full tables:
[`pflash/docs/BENCHMARK.md`](pflash/docs/BENCHMARK.md),
[`pflash/docs/QUALITY.md`](pflash/docs/QUALITY.md).

The reference implementation (Luce PFlash, single RTX 3090, with the BSA sparse drafter
forward integrated) reports ~10× at 128K — different hardware, quantization and sparse-kernel
status, so the numbers are not directly comparable.

---

## Limitations (read before trying)

- **Lossy by design.** Compression drops tokens; "lossless" is not assumed or claimed.
- **Drafter native context is a hard boundary** for scoring quality (~40K with the 0.6B
  drafter; use a 262K drafter beyond that).
- **Anchors inflate the real keep ratio** (≈0.10 requested → 0.14-0.19 actual) and hurt
  repetitive text (chats, generated code) where n-grams are too frequent.
- **Text round-trip seams.** Chunk-boundary cuts can truncate sentences; the `"\n\n"`
  separator between spans is a pragmatic choice, not a paper-specified one.
- **Prototype ergonomics.** CPU-only scorer, no BSA integration in the drafter forward,
  synthetic benchmark corpus, single-needle NIAH only. Details and the honest accounting:
  [`pflash/docs/LIMITATIONS.md`](pflash/docs/LIMITATIONS.md).

---

## References

1. J. Liu, B. Chen, C. Zhang. *Speculative Prefill: Turbocharging TTFT with Lightweight and
   Training-Free Token Importance Estimation.* ICML 2025. [arXiv:2502.02789](https://arxiv.org/abs/2502.02789)
2. R. Upasani et al. *Cross-Family Speculative Prefill: Training-Free Long-Context Compression
   with Small Draft Models.* SambaNova, ICLR 2026 Workshop. [arXiv:2603.02631](https://arxiv.org/abs/2603.02631)
3. Q. Fan et al. *FlashPrefill: Block-Sparse Attention for Long-Context Prefill.* 2026.
   [arXiv:2603.06199](https://arxiv.org/abs/2603.06199) — reference impl:
   [qhfan/FlashPrefill](https://github.com/qhfan/FlashPrefill)
4. J. Chen, Y. Liang, Z. Liu. *DFlash: Block Diffusion for Flash Speculative Decoding.*
   2026. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) — the decoding-side
   companion; already upstream in llama.cpp as `--spec-type draft-dflash`.
   Reference impl: [z-lab/dflash](https://github.com/z-lab/dflash)
5. Luce PFlash — open-source C++/CUDA reference implementation of speculative prefill in
   front of DFlash: [Luce-Org/lucebox-hub/pflash](https://github.com/Luce-Org/lucebox-hub/tree/main/pflash)
6. Base code: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) @
   `7e4c0a968` (MIT license)

## License

This project is based on llama.cpp, licensed under [MIT](LICENSE). The PFlash additions are
released under the same MIT license.

---

*This README, and the PFlash code it describes, were written by an AI agent —
[opencode](https://opencode.ai) — on behalf of the maintainer (AI-written, disclosed above).
If anything in the numbers or the code looks off, that is a bug; open an issue.*
