#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: tile_sweep.sh <SP|DP> [K-list]
# Measures every feasible tile (M = m vectors, N = 4 tiles of n columns) of this tree via forced plans and prints
# "layout m_vecs n K gflops" (best of PRF_ROUNDS): calibration data for the tile cost model (fit_model.py).
# Env: PRF_ISA = avx2 (default) | vl512 | vl256 | sse (JIT target wsm) | avx (snb), PRF_CPU, PRF_ROUNDS, PRF_NOMAKE,
#      LIBXSMM_TARGET (e.g., adl/srf for the hybrid code paths).
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "${HERE}/common.sh"
PREC=${1:-SP}; KS=${2:-"4 16 64 256"}
ROUNDS=${PRF_ROUNDS:-5}; CPU=${PRF_CPU:-0}; ISA=${PRF_ISA:-avx2}
if [ "${ISA}" = "avx2" ] && grep -q avx512f /proc/cpuinfo; then export LIBXSMM_TARGET=${LIBXSMM_TARGET:-hsw}; fi
if [ "${ISA}" = "vl256" ]; then export LIBXSMM_TARGET=${LIBXSMM_TARGET:-avx512_vl256}; fi
if [ "${ISA}" = "sse" ]; then export LIBXSMM_TARGET=${LIBXSMM_TARGET:-wsm}; fi
if [ "${ISA}" = "avx" ]; then export LIBXSMM_TARGET=${LIBXSMM_TARGET:-snb}; fi
case ${PREC} in SP) DT=F32; VL=8;; DP) DT=F64; VL=4;; *) echo "unknown precision ${PREC}"; exit 1;; esac
if [ "${ISA}" = "vl512" ]; then VL=$((VL * 2)); fi
if [ "${ISA}" = "sse" ]; then VL=$((VL / 2)); fi
if [ "${ISA}" = "avx2" ]; then LAYOUTS="0 1"; MVS="1 2 3 4 5 6 7"; elif [ "${ISA}" = "sse" ] || [ "${ISA}" = "avx" ]; then LAYOUTS="0"; MVS="1 2 3 4 5 6 7"; else LAYOUTS="0"; MVS="1 2 3 4 5 6 7 8"; fi
if [ -z "${PRF_NOMAKE}" ]; then make -s -C "${PRF_ROOT}/samples/xgemm" gemm_kernel > /dev/null; fi
TMP=$(mktemp -d)
nmax() { # $1 layout (0 legacy, 1 areg), $2 m_vecs; mirrors libxsmm_generator_gemm_x86_rb_n_max
  if [ "${ISA}" = "sse" ]; then
    if [ "$2" = "1" ]; then echo 7; else echo $(( 15 / ($2 + 1) )); fi
  elif [ "${ISA}" = "avx" ]; then
    if [ "$2" = "1" ]; then echo 7; elif [ "$2" = "2" ]; then echo 4; else echo $(( 14 / ($2 + 1) )); fi
  elif [ "${ISA}" != "avx2" ]; then
    if [ "$2" = "1" ]; then echo 28; elif [ "${ISA}" = "vl256" ]; then echo $(( 31 / ($2 + 1) )); else echo $(( (31 - $2) / $2 )); fi
  elif [ "$1" = "1" ]; then echo $(( (16 - $2 - 1) / $2 )); elif [ "$2" = "1" ]; then echo 7; elif [ "$2" = "4" ]; then echo 3; else echo $(( (16 - $2) / ($2 + 1) )); fi
}
for L in ${LAYOUTS}; do for MV in ${MVS}; do
  NM=$(nmax $L $MV); [ "${NM}" -lt 1 ] && continue
  LEG=$(nmax 0 $MV)
  for N in $(seq 1 "${NM}"); do
    # forced plans pick the legacy layout whenever n fits it
    if [ "$L" = "1" ] && [ "${N}" -le "${LEG}" ]; then continue; fi
    for K in ${KS}; do
      M=$((MV * VL)); NN=$((N * 4))
      REPS=$(( 400000000 / (M * NN * K) + 1 ))
      echo "${M} ${NN} ${K} ${M} ${K} ${M}" > "${TMP}/s.txt"
      BEST=0
      for R in $(seq 1 "${ROUNDS}"); do
        # calibration measures the plain tile schedule: K-loop options off
        OUT=$(set -o pipefail; LIBXSMM_X86_GEMM_RB_PLAN="${M}x${N}" \
              LIBXSMM_X86_GEMM_RB_ACCK=0 LIBXSMM_X86_GEMM_RB_CLATE=0 LIBXSMM_X86_GEMM_RB_CPF=0 taskset -c "${CPU}" "${PRF_ROOT}/samples/xgemm/gemm_kernel" \
            ${DT} ${DT} ${DT} ${DT} "${TMP}/s.txt" 1 1 0 0 0 0 0 0 0 nobr 1 0 "${REPS}" 0 2>&1 | awk -v dt=${DT} '$1==dt && NF>=15 { print $14 }') || {
          echo "tile ${L} ${MV}x${N} K=${K}: gemm_kernel failed" >&2; exit 1; }
        if [ "$(echo "${OUT}" | grep -c .)" != "1" ] || ! echo "${OUT}" | awk '($1+0) > 0 && $1 !~ /inf|nan/ { ok = 1 } END { exit !ok }'; then
          echo "tile ${L} ${MV}x${N} K=${K}: expected one positive, finite GFLOPS value, got '${OUT}'" >&2; exit 1
        fi
        BEST=$(echo "${OUT} ${BEST}" | awk '{ print ($1 > $2) ? $1 : $2 }')
      done
      echo "$L ${MV} ${N} ${K} ${BEST}"
    done
  done
done; done
rm -rf "${TMP}"
