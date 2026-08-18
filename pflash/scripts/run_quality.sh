#!/usr/bin/env bash
# Quality tests: greedy decode, dense vs PFlash, same prompts, same seed (temp 0).
# 1) NIAH-with-generation: does the compressed prompt let the target ANSWER correctly?
# 2) a few long-document prompts (extract a fact), 3) a long conversation summary.
set -u
BIN=/tmp/llama.cpp-pflash/build/bin/llama-pflash
TARGET=${TARGET:-$HOME/.llama.cpp/models/Qwen3.8/Qwen3.8-27B-IQ4_NL.gguf}
DRAFTER=${DRAFTER:-/tmp/pflash-results/models/drafter/Qwen3-0.6B-Q8_0.gguf}
GEN=/tmp/pflash-results/scripts/niah_gen.py
OUT=/tmp/pflash-results/quality
mkdir -p "$OUT"
CSV="$OUT/quality.csv"
echo "case,keep,answer_ok,dense_out,pflash_out" > "$CSV"

run_pair() { # name, prompt, needle_id, expected_substring
    local name="$1" prompt="$2" needle_id="$3" expected="$4"
    # dense
    "$BIN" -m "$TARGET" --pflash-mode dense -f "$prompt" -n 128 -ngl 99 --tensor-split 1,1 -c 32768 -t 6 > "$OUT/${name}_dense.log" 2>&1
    local d_out; d_out=$(sed -n '/\[pflash\] output:/,$p' "$OUT/${name}_dense.log" | tail -n +2)
    echo "$d_out" > "$OUT/${name}_dense.out"
    local d_ok=no; echo "$d_out" | grep -qF "$expected" && d_ok=yes
    # pflash
    "$BIN" -m "$TARGET" --pflash-drafter "$DRAFTER" --pflash-mode generate -f "$prompt" \
        -n 128 -ngl 99 --pflash-drafter-ngl 99 --tensor-split 1,1 -c 32768 \
        --pflash-keep-ratio "$KEEP" -t 6 --pflash-ubatch 8192 > "$OUT/${name}_pflash.log" 2>&1
    local p_out; p_out=$(sed -n '/\[pflash\] output:/,$p' "$OUT/${name}_pflash.log" | tail -n +2)
    echo "$p_out" > "$OUT/${name}_pflash.out"
    local p_ok=no; echo "$p_out" | grep -qF "$expected" && p_ok=yes
    echo "$name,$KEEP,$p_ok,dense_ok=$d_ok,see .out files" >> "$CSV"
    echo "[$name] dense_ok=$d_ok pflash_ok=$p_ok (keep=$KEEP)"
}

KEEP=0.10
# NIAH cases (16K, positions 0.25 / 0.75)
for POS in 0.25 0.75; do
    python3 "$GEN" --tokens 16384 --needle-pos "$POS" --needle-id 3 --seed 11 --out "$OUT/niah16k_${POS}.txt" >/dev/null 2>&1
    NID=$(cat "$OUT/niah16k_${POS}.txt.needle" | grep -oE "[0-9]+-[0-9]+")
    run_pair "niah16k_${POS}" "$OUT/niah16k_${POS}.txt" 3 "$NID"
done

# long-document fact extraction (needle-style but with a different question form)
python3 "$GEN" --tokens 32768 --needle-pos 0.5 --needle-id 4 --seed 22 --out "$OUT/doc32k.txt" >/dev/null 2>&1
NID=$(cat "$OUT/doc32k.txt.needle" | grep -oE "[0-9]+-[0-9]+")
run_pair "doc32k" "$OUT/doc32k.txt" 4 "$NID"

echo "=== $CSV ==="
column -s, -t "$CSV"
