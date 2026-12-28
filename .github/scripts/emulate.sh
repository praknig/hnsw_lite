#!/usr/bin/env bash
# Runs a program on an emulated CPU, for example:
#   emulate.sh Nehalem ./build/test_comprehensive --group hnsw
# It is qemu-x86_64 -cpu, plus a remedy for hosts where emulating AVX2 crawls.
#
# QEMU's translated code uses the full AVX registers and then calls its own helpers,
# compiled to older SSE instructions, without clearing the registers' upper halves
# first. Recent Intel servers (Sapphire Rapids, Granite Rapids: a good part of GitHub's
# machines) punish that mix heavily around every fused multiply-add, the heart of the
# AVX2 kernels: 129 ns each instead of 22, and single tests took 30 minutes. So QEMU's
# calls to fma() and fmaf() go to the same instruction as in the C library, followed by
# the missing vzeroupper: the results are the same bits. Only QEMU itself gets it (-U
# keeps the variable from the emulated program).
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: emulate.sh <QEMU CPU model> <program> [arguments...]" >&2
  exit 2
fi
cpu=$1
shift

# Nothing to remedy on a host without the instruction.
if [ "$(uname -m)" != x86_64 ] || ! grep -qw -m1 fma /proc/cpuinfo; then
  exec qemu-x86_64 -cpu "$cpu" "$@"
fi

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cat > "$dir/fma.S" <<'ASM'
    .globl fmaf
    .type fmaf, @function
fmaf:
    endbr64
    vfmadd213ss %xmm2, %xmm1, %xmm0
    vzeroupper
    ret
    .globl fma
    .type fma, @function
fma:
    endbr64
    vfmadd213sd %xmm2, %xmm1, %xmm0
    vzeroupper
    ret
    .section .note.GNU-stack, "", @progbits
ASM
"${CC:-cc}" -shared -o "$dir/fma.so" "$dir/fma.S"

LD_PRELOAD="$dir/fma.so" qemu-x86_64 -U LD_PRELOAD -cpu "$cpu" "$@"
