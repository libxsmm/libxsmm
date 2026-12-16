#!/usr/bin/env bash
# x86 register blocking: forced plans with two M strips of different N widths (split-M pointer rewinds),
# F32 NT, strided batch-reduce, padded ldc; gemm_kernel compares every output against its reference
# (run by kernel_test.sh). Elsewhere the variables are ignored and the plain kernel is tested.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}"' EXIT

for M in 21 37 45; do
  for N in 5 13 24; do
    for K in 7 32; do
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done

export LIBXSMM_X86_GEMM_REGBLOCK=1
RESULT=0
for PLAN in "16x4,7" "8x2,5" "24x3,1"; do
  for BETA in 0 1; do
    LIBXSMM_X86_GEMM_RB_PLAN=${PLAN} ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F32 F32 F32 F32 "${TESTFILE}" 1 ${BETA} 0 0 0 1 0 0 0 strdbr 5 ${BETA} 1 1 0
    RC=$?
    # 254: correct results from the reference kernel (no JIT kernel on this platform), reported as REFER by tool_pexec
    if [ "254" = "${RC}" ]; then RESULT=254; elif [ "0" != "${RC}" ]; then exit ${RC}; fi
  done
done
exit ${RESULT}
