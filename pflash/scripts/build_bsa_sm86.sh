#!/usr/bin/env bash
# Build the BSA block-sparse forward kernel (hdim=128, bf16) for sm_86.
# Validates compatibility with the RTX 3060 (Ampere) before integration.
# Produces /tmp/opencode/bsa_bf16_sm86.o
set -euo pipefail
BSA=/tmp/BSA
STUBS=/tmp/lucebox/server/deps/bsa_stubs
SRC=$BSA/csrc/block_sparse_attn/src
CUTLASS=$BSA/csrc/cutlass
[ -d "$CUTLASS/include" ] || (cd "$BSA" && git submodule update --init --recursive)
nvcc -c "$SRC/flash_fwd_block_hdim128_bf16_sm80.cu" \
  -o /tmp/opencode/bsa_bf16_sm86.o \
  -arch=sm_86 -std=c++17 -O2 --expt-relaxed-constexpr \
  -I"$SRC" \
  -I"$CUTLASS/include" \
  -I"$CUTLASS/tools/util/include" \
  -I"$STUBS" \
  -DFLASHATTENTION_DISABLE_DROPOUT \
  -DFLASH_NAMESPACE=flash
echo "OK: sm_86 cubin built ($(du -h /tmp/opencode/bsa_bf16_sm86.o | cut -f1))"
