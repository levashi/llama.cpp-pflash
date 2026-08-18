#!/usr/bin/env bash
# Baseline benchmark for Qwen3.8-27B with llama.cpp-pflash (CUDA sm_86).
set -u
MODEL="${1:-$HOME/.llama.cpp/models/Qwen3.8/Qwen3.8-27B-IQ4_NL.gguf}"
BIN=/tmp/llama.cpp-pflash/build/bin/llama-bench
OUT=/tmp/pflash-results/baseline
mkdir -p "$OUT"
LOG="$OUT/baseline-$(date +%H%M).log"

{
echo "=== baseline $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv
echo
} | tee -a "$LOG"

# KV q4_0 (config production de l'utilisateur), FA on, 2 GPU tensor-split 1,1
for CTX in 4096 8192 16384 32768 65536 98304 131072; do
    echo "--- ctx=$CTX (KV q4_0, fa) ---" | tee -a "$LOG"
    timeout 1500 "$BIN" -m "$MODEL" -p "$CTX" -n 64 -b 512 -ub 512 -fa 1 \
        -ctk q4_0 -ctv q4_0 -ngl 99 -sm tensor -ts 1/1 -t 6 -r 2 2>&1 | tee -a "$LOG"
done

# reference KV f16 aux petites tailles
for CTX in 4096 8192 16384; do
    echo "--- ctx=$CTX (KV f16, fa) ---" | tee -a "$LOG"
    timeout 1500 "$BIN" -m "$MODEL" -p "$CTX" -n 64 -b 512 -ub 512 -fa 1 \
        -ngl 99 -sm tensor -ts 1/1 -t 6 -r 2 2>&1 | tee -a "$LOG"
done
echo "=== done $(date -Iseconds) ===" | tee -a "$LOG"
