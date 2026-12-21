#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: check_sde.sh <shape-file|shape-set> [targets]
# Correctness of this tree's kernels under Intel SDE (or natively with PRF_SDE=native): gemm_kernel for each
# LIBXSMM_TARGET, F32/F64 (PRF_PRECS), NN/NT, beta 0/1; reports cases with max. error > 1e-3 and incomplete runs.
# Env: PRF_SDE (sde64 path, default newest /swtools/sde/sde-*/sde64; "native" runs without SDE),
#      PRF_ENV (extra env, e.g. "LIBXSMM_X86_GEMM_REGBLOCK=0"), PRF_PRECS, PRF_BRS (nobr addrbr offsbr strdbr; default nobr),
#      PRF_BRCOUNT (batches of the batch-reduce runs, default 3), PRF_TBS (transB values, default "0 1"),
#      PRF_TOL (error threshold, default 1e-3), PRF_VSREF=1 (fail only if the error exceeds 2x the greedy blocking's + PRF_TOL).
#      PRF_PRECS entries: one type (F32) or A:B:COMP:C[:VNNI_A] (e.g. BF16:BF16:F32:F32:1).
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "${HERE}/common.sh"
SDE=${PRF_SDE:-$(ls -d /swtools/sde/sde-*/sde64 2>/dev/null | tail -1)}
SHAPES=$1; TARGETS=${2:-"skx clx cpx spr gnr dmr ace1 ace2 avx512_vl256 avx512_vl256_clx avx512_vl256_cpx"}
if [ ! -f "${SHAPES}" ]; then SHAPES="${HERE}/shapes/${SHAPES}.txt"; fi
if [ "${SDE}" = "native" ]; then RUN=""; elif [ -x "${SDE}" ]; then RUN="${SDE} -future --"; else
  echo "ERROR: no SDE found (set PRF_SDE)"; exit 1; fi
make -s -C "${PRF_ROOT}/samples/xgemm" gemm_kernel > /dev/null
FAIL=0
# transposed B needs ldb >= n
SHAPES_NT=$(mktemp)
trap 'rm -f "${SHAPES_NT}"' EXIT
awk 'NF == 6 { if ($5 < $2) $5 = $2; print }' "${SHAPES}" > "${SHAPES_NT}"
EXPECTED=$(awk 'NF == 6 { n++ } END { print n+0 }' "${SHAPES}")
for T in ${TARGETS}; do for DT in ${PRF_PRECS:-F32 F64}; do for BR in ${PRF_BRS:-nobr}; do for TB in ${PRF_TBS:-0 1}; do for BETA in 0 1; do
  if [ "${TB}" = "1" ]; then S=${SHAPES_NT}; else S=${SHAPES}; fi
  if [ "${BR}" = "nobr" ]; then BRCOUNT=1; else BRCOUNT=${PRF_BRCOUNT:-3}; fi
  # DT: one type for A/B/compute/C, or A:B:COMP:C[:VNNI_A]
  IFS=: read -r TA TBT TCOMP TC TVA <<< "${DT}"
  if [ -z "${TBT}" ]; then TBT=${TA}; TCOMP=${TA}; TC=${TA}; fi
  RC=0
  OUT=$(set -o pipefail; env ${PRF_ENV} LIBXSMM_TARGET=${T} ${RUN} "${PRF_ROOT}/samples/xgemm/gemm_kernel" \
        ${TA} ${TBT} ${TCOMP} ${TC} "${S}" 1 ${BETA} 0 0 0 ${TB} ${TVA:-0} 0 0 ${BR} ${BRCOUNT} 0 1 1 2>&1 | awk -v dt=${TA} '$1==dt && NF>=16') || RC=$?
  N=$(echo "${OUT}" | grep -c . || true)
  if [ "${PRF_VSREF}" ]; then
    # error of the greedy (historic) blocking as reference: low-precision results carry rounding errors of their own
    REFRC=0
    REF=$(set -o pipefail; env ${PRF_ENV} LIBXSMM_X86_GEMM_REGBLOCK=0 LIBXSMM_TARGET=${T} ${RUN} "${PRF_ROOT}/samples/xgemm/gemm_kernel" \
          ${TA} ${TBT} ${TCOMP} ${TC} "${S}" 1 ${BETA} 0 0 0 ${TB} ${TVA:-0} 0 0 ${BR} ${BRCOUNT} 0 1 1 2>&1 | awk -v dt=${TA} '$1==dt && NF>=16') || REFRC=$?
    BADL=$(paste -d' ' <(echo "${OUT}" | awk '{print $5,$6,$7,$16}') <(echo "${REF}" | awk '{print $16}') | awk -v t=${PRF_TOL:-1e-3} '$4 > 2*$5 + t')
    NREF=$(echo "${REF}" | grep -c . || true)
    # gemm_kernel exits with 1 if its own (absolute) error threshold is exceeded; with all results present, the comparison decides
    if [ "${RC}" = "1" ] && [ "${N}" = "${EXPECTED}" ]; then RC=0; fi
  else
    BADL=$(echo "${OUT}" | awk -v t=${PRF_TOL:-1e-3} '$16 > t')
  fi
  BAD=$(echo "${BADL}" | grep -c . || true)
  echo "${T} ${DT} ${BR} transB=${TB} beta=${BETA}: ${N}/${EXPECTED} cases, ${BAD} errors"
  if [ "${RC}" != "0" ]; then echo "  exit code ${RC}"; FAIL=1; fi
  if [ "${N}" != "${EXPECTED}" ]; then echo "  incomplete run"; FAIL=1; fi
  if [ "${PRF_VSREF}" ] && [ "${NREF}" != "${EXPECTED}" ]; then echo "  incomplete reference run (${NREF})"; FAIL=1; fi
  # 254: gemm_kernel's reference fallback, not a JIT baseline
  if [ "${PRF_VSREF}" ] && [ "${REFRC}" != "0" ] && [ "${REFRC}" != "1" ]; then echo "  reference exit code ${REFRC}"; FAIL=1; fi
  if [ "${BAD}" != "0" ]; then echo "${BADL}" | head -5; FAIL=1; fi
done; done; done; done; done
exit ${FAIL}
