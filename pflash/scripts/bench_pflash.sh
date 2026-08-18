#!/usr/bin/env bash
# PFlash vs dense : TTFT / prefill réel sur Qwen3.8-27B (2x RTX 3060).
# Usage: ./bench_pflash.sh [keep_ratio...]
set -u
BIN=/tmp/llama.cpp-pflash/build/bin/llama-pflash
TARGET=${TARGET:-$HOME/.llama.cpp/models/Qwen3.8/Qwen3.8-27B-IQ4_NL.gguf}
DRAFTER=${DRAFTER:-/tmp/pflash-results/models/drafter/Qwen3-0.6B-Q8_0.gguf}
GEN=/tmp/pflash-results/scripts/niah_gen.py
OUT=/tmp/pflash-results/bench
mkdir -p "$OUT"
CSV="$OUT/pflash_vs_dense.csv"
RATIOS="${1:-0.05}"
CTXS=(4096 8192 16384 32768 65536)
echo "ctx,keep,prompt_tokens,compressed_tokens,dense_prefill_ms,pflash_draft_ms,pflash_score_ms,pflash_prefill_ms,pflash_total_ms,speedup" > "$CSV"

for CTX in "${CTXS[@]}"; do
    PROMPT="$OUT/prompt_${CTX}.txt"
    python3 "$GEN" --tokens "$CTX" --needle-pos 0.5 --needle-id 1 --seed "$CTX" --out "$PROMPT" >/dev/null 2>&1

    # dense reference (warm: second run)
    DLOG="$OUT/dense_${CTX}.log"
    "$BIN" -m "$TARGET" --pflash-mode dense -f "$PROMPT" -n 16 -ngl 99 --tensor-split 1,1 -c 131072 -t 6 > "$DLOG" 2>&1
    DENSE_PRE=$(grep -oE "prefill time          : [0-9.]+" "$DLOG" | grep -oE "[0-9.]+" | tail -1)
    PTOK=$(grep -oE "target prompt tokens  : [0-9]+" "$DLOG" | grep -oE "[0-9]+" | tail -1)

    for R in $RATIOS; do
        PLOG="$OUT/pflash_${CTX}_${R}.log"
        "$BIN" -m "$TARGET" --pflash-drafter "$DRAFTER" --pflash-mode generate \
            -f "$PROMPT" -n 16 -ngl 99 --pflash-drafter-ngl 99 --tensor-split 1,1 -c 131072 \
            --pflash-keep-ratio "$R" -t 6 --pflash-ubatch 8192 > "$PLOG" 2>&1
        DRAFT=$(grep -oE "draft time            : [0-9.]+" "$PLOG" | grep -oE "[0-9.]+")
        SCORE=$(grep -oE "score time            : [0-9.]+" "$PLOG" | grep -oE "[0-9.]+")
        PRE=$(grep -oE "prefill time          : [0-9.]+" "$PLOG" | grep -oE "[0-9.]+" | tail -1)
        CTOK=$(grep -oE "compressed: [0-9]+ tokens" "$PLOG" | grep -oE "[0-9]+")
        TOTAL=$(python3 -c "print(f'{$DRAFT+$SCORE+$PRE:.1f}')")
        SPEED=$(python3 -c "print(f'{$DENSE_PRE/$TOTAL:.2f}')")
        echo "$CTX,$R,$PTOK,$CTOK,$DENSE_PRE,$DRAFT,$SCORE,$PRE,$TOTAL,$SPEED" | tee -a "$CSV"
    done
done
echo "=== $CSV ==="
column -s, -t "$CSV"
