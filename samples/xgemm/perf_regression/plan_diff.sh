#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: plan_diff.sh <tree A> <tree B> <LIBXSMM_TARGET> <F32|F64|BF16|U8I8|I8|F16|F16V> <out list> [MMAX]
# Register-blocking plans (LIBXSMM_X86_GEMM_RB_VERBOSE, LIBXSMM_AARCH64_GEMM_RB_VERBOSE) of all strided batch-reduce
# shapes of the br_sweep cube, code generation only (any target of the host's ISA family); writes the "M N K" shapes
# whose plan differs between the builds (libxsmm.so of each tree). Measure only those:
# BRS_SHAPES_<prec>=<out list> br_sweep.sh <A> <B> <dir>.
# Env: PRF_JOBS (parallel processes, default nproc), PRF_PLANS (directory to keep the sorted plan dumps),
#      PRF_ENV ("VAR=value ..." for both builds, e.g., LIBXSMM_AARCH64_USE_BFDOT=1).
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "${HERE}/common.sh"
if [ "$#" -lt 5 ]; then
  >&2 echo "Usage: $0 <tree A> <tree B> <LIBXSMM_TARGET> <F32|F64|BF16|U8I8|I8|F16|F16V> <out list> [MMAX]"
  exit 1
fi
A=$(cd "$1" && pwd -P); B=$(cd "$2" && pwd -P); TGT=$3; X=$4; LIST=$5; MMAX=${6:-100}
case ${X} in F32|F64|BF16|U8I8|I8|F16|F16V) ;; *) echo "unknown precision ${X}"; exit 1;; esac
TMP=$(mktemp -d)
trap 'rm -rf "${TMP}"' EXIT
${CC:-cc} -O2 -DBRS_${X} -I"${B}/include" "${HERE}/br_sweep.c" -ldl -lm -o "${TMP}/br_sweep"
unset $(env | grep -o '^LIBXSMM_[A-Za-z0-9_]*') || true
for V in ${PRF_ENV}; do export "${V?}"; done
export LIBXSMM_TARGET=${TGT} LIBXSMM_X86_GEMM_RB_VERBOSE=1 LIBXSMM_AARCH64_GEMM_RB_VERBOSE=1 BRS_JIT_ONLY=1 TMP
for T in A:"${A}" B:"${B}"; do
  export NAME=${T%%:*} LIB=${T#*:}/lib/libxsmm.so
  if [ ! -e "${LIB}" ]; then LIB=${T#*:}/lib/libxsmm.dylib; fi
  seq 1 "${MMAX}" | xargs -P "${PRF_JOBS:-$(getconf _NPROCESSORS_ONLN)}" -I{} bash -c 'set -o pipefail; '\
'"${TMP}/br_sweep" "${LIB}" "${LIB}" {} 2>&1 >/dev/null | sed -n "s/^LIBXSMM_[A-Z0-9]*_GEMM_RB: //p" > "${TMP}/${NAME}_{}.txt"' \
    || { >&2 echo "ERROR: br_sweep failed for ${LIB}"; exit 1; }
  cat "${TMP}/${NAME}"_*.txt | sort > "${TMP}/${NAME}.all"
done
# kernels outside the planner's code path (e.g., AMX) print no plan; both builds must print the same set
NA=$(wc -l < "${TMP}/A.all" | tr -d ' '); NB=$(wc -l < "${TMP}/B.all" | tr -d ' ')
if [ "${NA}" != "${NB}" ]; then
  >&2 echo "ERROR: plan dumps differ in size (${NA} / ${NB})"
  exit 1
fi
# key "M= N= K=" (fields 2-4), plan from field 5 on
awk 'NR == FNR { k = $2" "$3" "$4; $1 = $2 = $3 = $4 = ""; p[k] = $0; next }
     { k = $2" "$3" "$4; $1 = $2 = $3 = $4 = ""; if (p[k] != $0) print k }' "${TMP}/A.all" "${TMP}/B.all" \
  | sed 's/[MNK]=//g; s/://' > "${LIST}"
if [ "${PRF_PLANS}" ]; then
  mkdir -p "${PRF_PLANS}"
  cp "${TMP}/A.all" "${PRF_PLANS}/A_${TGT}_${X}.txt"; cp "${TMP}/B.all" "${PRF_PLANS}/B_${TGT}_${X}.txt"
fi
echo "${TGT} ${X}: $(wc -l < "${LIST}" | tr -d ' ') of ${NB} planned shapes differ -> ${LIST}"
