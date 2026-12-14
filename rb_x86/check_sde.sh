#!/usr/bin/env bash
# Usage: check_sde.sh <shape-file|shape-set> [targets]
# Correctness of planner-generated kernels under SDE: runs gemm_kernel (this tree) with LIBXSMM_X86_GEMM_REGBLOCK=1
# for SP/DP, NN/NT, beta 0/1 and reports cases with max. error > 1e-3.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${HERE}/.." && pwd)
SDE=${RB_SDE:-$(ls -d /swtools/sde/sde-*/sde64 2>/dev/null | tail -1)}
SHAPES=$1; TARGETS=${2:-"skx clx cpx spr gnr avx512_vl256 avx512_vl256_clx avx512_vl256_cpx"}
if [ ! -f "${SHAPES}" ]; then SHAPES="${HERE}/shapes/${SHAPES}.txt"; fi
make -s -C "${ROOT}/samples/xgemm" gemm_kernel > /dev/null
FAIL=0
for T in ${TARGETS}; do for DT in F32 F64; do for TB in 0 1; do for BETA in 0 1; do
  OUT=$(LIBXSMM_TARGET=${T} LIBXSMM_X86_GEMM_REGBLOCK=${RB_REGBLOCK:-1} "${SDE}" -future -- "${ROOT}/samples/xgemm/gemm_kernel" \
        ${DT} ${DT} ${DT} ${DT} "${SHAPES}" 1 ${BETA} 0 0 0 ${TB} 0 0 0 nobr 1 0 1 1 2>&1 | awk -v dt=${DT} '$1==dt && NF>=16')
  N=$(echo "${OUT}" | grep -c . || true)
  BAD=$(echo "${OUT}" | awk '$16 > 1e-3' | grep -c . || true)
  echo "${T} ${DT} transB=${TB} beta=${BETA}: ${N} cases, ${BAD} errors"
  if [ "${BAD}" != "0" ]; then echo "${OUT}" | awk '$16 > 1e-3' | head -5; FAIL=1; fi
done; done; done; done
exit ${FAIL}
