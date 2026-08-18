#!/usr/bin/env bash
# NIAH validation matrix: contexts x positions x keep ratios.
# One drafter decode per (ctx, position) case; all keep ratios reuse the scores.
set -u
BIN=${BIN:-/tmp/llama.cpp-pflash/build/bin/llama-pflash}
TARGET=${TARGET:-$HOME/.llama.cpp/models/Qwen3.8/Qwen3.8-27B-IQ4_NL.gguf}
DRAFTER=${DRAFTER:-/tmp/pflash-results/models/drafter/Qwen3-0.6B-Q8_0.gguf}
GEN=/tmp/pflash-results/scripts/niah_gen.py
OUT=/tmp/pflash-results/niah
mkdir -p "$OUT"
CSV="$OUT/niah_results.csv"
echo "ctx,needle_pos,needle_id,keep,blocks_total,blocks_sel,keep_actual,needle,kept_tokens,draft_ms,score_ms" > "$CSV"

RATIOS="0.50,0.25,0.10,0.05,0.02"
CTXS=(16384 32768 65536 131072)
POSITIONS=(0.05 0.25 0.50 0.75)

for CTX in "${CTXS[@]}"; do
    for POS in "${POSITIONS[@]}"; do
        SEED=$(( (CTX / 1024) * 10 + $(echo "$POS * 100" | bc -l | cut -d. -f1) ))
        CASE="$OUT/case_${CTX}_${POS}.txt"
        python3 "$GEN" --tokens "$CTX" --needle-pos "$POS" --needle-id $((SEED % 5)) --seed "$SEED" --out "$CASE" >/dev/null 2>&1
        LOG="$OUT/run_${CTX}_${POS}.log"
        echo "=== ctx=$CTX pos=$POS ==="
        timeout 1800 "$BIN" -m "$TARGET" --pflash-drafter "$DRAFTER" --pflash-mode niah \
            -f "$CASE" --pflash-needle-file "$CASE.needle" \
            --pflash-multi-ratio "$RATIOS" \
            -ngl 99 --pflash-drafter-ngl 99 -t 6 --pflash-ubatch 8192 > "$LOG" 2>&1
        # parse: draft time + score time + table rows
        DRAFT=$(grep -oE "draft time            : [0-9.]+" "$LOG" | grep -oE "[0-9.]+")
        SCORE=$(grep -oE "score time            : [0-9.]+" "$LOG" | grep -oE "[0-9.]+")
        BLOCKS=$(grep -oE "blocks total          : [0-9]+" "$LOG" | grep -oE "[0-9]+")
        grep -E "^0\.[0-9]+ " "$LOG" | while read -r K B A N T; do
            echo "$CTX,$POS,$((SEED % 5)),$K,$BLOCKS,$B,$A,$N,$T,$DRAFT,$SCORE" >> "$CSV"
        done
    done
done
echo "=== done: $CSV ==="
column -s, -t "$CSV" | head -40
