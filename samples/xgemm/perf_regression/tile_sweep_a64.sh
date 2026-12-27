#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# AArch64 register tiles: GFLOPS of forced plans (LIBXSMM_AARCH64_GEMM_RB_PLAN=<rows>x<n>) on shapes
# (rows) x (TS_NB * n) x TS_K, strided batch-reduce (br_sweep.c list mode, count TS_COUNT), one process per tile.
# Usage: tile_sweep_a64.sh <tree> <F32|F64|BF16|I8> <asimd|sve|adot|mmla> <rows per unit> <out file>
#   Tiles: m units (1..4, SVE 1..8) x n columns as the microkernel's register formula allows.
# Env: TS_K (default 64), TS_NB (N blocks per shape, default 8), TS_COUNT (default 16), TS_WORKERS (default 4),
#      TS_KS (several K, e.g., "4 16 64"), TS_ENV ("VAR=value ..." e.g., LIBXSMM_TARGET=appl_m1).
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
if [ "5" != "$#" ]; then
  >&2 echo "Usage: $0 <tree> <F32|F64|BF16|I8> <asimd|sve|adot|mmla> <rows per unit> <out file>"
  exit 1
fi
TREE=$(cd "$1" && pwd -P); X=$2; KIND=$3; VL=$4; OUT=$5
KS=${TS_KS:-${TS_K:-64}}; NB=${TS_NB:-8}; WORKERS=${TS_WORKERS:-4}
case ${X} in F32) D="-DREAL=float";; F64) D="-DREAL=double";; BF16) D="-DBRS_BF16";; I8) D="-DBRS_I8";; esac
LIB=${TREE}/lib/libxsmm.so; if [ ! -e "${LIB}" ]; then LIB=${TREE}/lib/libxsmm.dylib; fi
TMP=$(mktemp -d)
${CC:-cc} -O2 ${D} -I"${TREE}/include" "${HERE}/br_sweep.c" -ldl -o "${TMP}/br_sweep"
unset $(env | grep -o '^LIBXSMM_[A-Za-z0-9_]*') || true
for V in ${TS_ENV}; do export "${V?}"; done
export LIBXSMM_VERBOSE=0 BRS_TARGET_US=${BRS_TARGET_US:-2000} BRS_ROUNDS=${BRS_ROUNDS:-5} BRS_COUNT=${TS_COUNT:-16} TMP LIB
case ${KIND} in asimd) MV=4;; adot) MV=4;; mmla) MV=4;; *) MV=8;; esac
: > "${TMP}/tiles"
for K in ${KS}; do
  for M in $(seq 1 ${MV}); do
    for N in $(seq 1 30); do
      case ${KIND} in
        asimd) R=$((M * N + M + N));;
        sve) R=$((M * N + M + 1));;
        adot) R=$((M * N + M + 1));;
        mmla) R=$(( 2 * ((N + 1) / 2) * (1 + M) + 2 ));;
      esac
      if [ "${R}" -le 32 ]; then echo "${M} ${N} ${K}" >> "${TMP}/tiles"; fi
    done
  done
done
run_tile() { # "m n k": one shape, forced plan
  local M=$1 N=$2 K=$3
  # explicit NMAX/KMAX: list mode drops shapes above 100 (e.g., 14-column MMLA tiles with TS_NB=8)
  echo "$((M * VL)) $((N * NB)) ${K}" | LIBXSMM_AARCH64_GEMM_RB_PLAN="$((M * VL))x${N}" \
    "${TMP}/br_sweep" "${LIB}" "${LIB}" - "$((N * NB))" "${K}" \
    | awk -v m="${M}" -v n="${N}" 'NF == 11 { print m, n, $1, $2, $3, $6, $10 }'
}
export -f run_tile; export VL NB
xargs -P "${WORKERS}" -L 1 bash -c 'run_tile $0 $1 $2' < "${TMP}/tiles" | sort -n -k5 -k1 -k2 > "${OUT}"
rm -rf "${TMP}"
echo "units n M N K gflops ok -> ${OUT}"
