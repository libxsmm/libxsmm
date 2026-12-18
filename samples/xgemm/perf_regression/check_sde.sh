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
#      PRF_ENV (extra env, e.g. "LIBXSMM_X86_GEMM_REGBLOCK=0"), PRF_PRECS.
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
for T in ${TARGETS}; do for DT in ${PRF_PRECS:-F32 F64}; do for TB in 0 1; do for BETA in 0 1; do
  if [ "${TB}" = "1" ]; then S=${SHAPES_NT}; else S=${SHAPES}; fi
  RC=0
  OUT=$(set -o pipefail; env ${PRF_ENV} LIBXSMM_TARGET=${T} ${RUN} "${PRF_ROOT}/samples/xgemm/gemm_kernel" \
        ${DT} ${DT} ${DT} ${DT} "${S}" 1 ${BETA} 0 0 0 ${TB} 0 0 0 nobr 1 0 1 1 2>&1 | awk -v dt=${DT} '$1==dt && NF>=16') || RC=$?
  N=$(echo "${OUT}" | grep -c . || true)
  BAD=$(echo "${OUT}" | awk '$16 > 1e-3' | grep -c . || true)
  echo "${T} ${DT} transB=${TB} beta=${BETA}: ${N}/${EXPECTED} cases, ${BAD} errors"
  if [ "${RC}" != "0" ]; then echo "  exit code ${RC}"; FAIL=1; fi
  if [ "${N}" != "${EXPECTED}" ]; then echo "  incomplete run"; FAIL=1; fi
  if [ "${BAD}" != "0" ]; then echo "${OUT}" | awk '$16 > 1e-3' | head -5; FAIL=1; fi
done; done; done; done
exit ${FAIL}
