#!/usr/bin/env bash
# Usage: tile_sweep.sh <SP|DP> [K-list]
# Measures every feasible AVX2 tile (M = m vectors, N = 4 tiles of n columns) via forced plans and prints
# "layout m_vecs n K gflops" (best of RB_ROUNDS). Calibration data for the tile cost model.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${HERE}/.." && pwd)
PREC=${1:-SP}; KS=${2:-"4 16 64 256"}
ROUNDS=${RB_ROUNDS:-5}; CPU=${RB_CPU:-0}
case ${PREC} in SP) DT=F32; VL=8;; DP) DT=F64; VL=4;; esac
make -s -C "${ROOT}/samples/xgemm" gemm_kernel > /dev/null
TMP=$(mktemp -d)
nmax() { # $1 layout (0 legacy, 1 areg), $2 m_vecs
  if [ "$1" = "1" ]; then echo $(( (16 - $2 - 1) / $2 )); elif [ "$2" = "1" ]; then echo 7; elif [ "$2" = "4" ]; then echo 3; else echo $(( (16 - $2) / ($2 + 1) )); fi
}
for L in 0 1; do for MV in 1 2 3 4 5 6 7; do
  NM=$(nmax $L $MV); [ "${NM}" -lt 1 ] && continue
  LEG=$(nmax 0 $MV)
  for N in $(seq 1 "${NM}"); do
    # forced plans pick the legacy layout whenever n fits it
    if [ "$L" = "1" ] && [ "${N}" -le "${LEG}" ]; then continue; fi
    for K in ${KS}; do
      M=$((MV * VL)); NN=$((N * 4))
      REPS=$(( 200000000 / (M * NN * K) + 1 ))
      echo "${M} ${NN} ${K} ${M} ${K} ${M}" > "${TMP}/s.txt"
      BEST=0
      for R in $(seq 1 "${ROUNDS}"); do
        G=$(LIBXSMM_X86_GEMM_REGBLOCK=1 LIBXSMM_X86_GEMM_RB_PLAN="${M}x${N}" taskset -c "${CPU}" "${ROOT}/samples/xgemm/gemm_kernel" \
            ${DT} ${DT} ${DT} ${DT} "${TMP}/s.txt" 1 1 0 0 0 0 0 0 0 nobr 1 0 "${REPS}" 0 2>&1 | awk -v dt=${DT} '$1==dt && NF>=15 { print $14 }')
        BEST=$(echo "${G} ${BEST}" | awk '{ print ($1 > $2) ? $1 : $2 }')
      done
      echo "$L ${MV} ${N} ${K} ${BEST}"
    done
  done
done; done
rm -rf "${TMP}"
