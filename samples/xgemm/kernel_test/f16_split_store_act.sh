#!/usr/bin/env bash
# F16 compute with F32 or F16 C: column bias, fused ReLU, ReLU with bitmask, and sigmoid (native F16: split store
# of each F16 accumulator into two F32 halves; F16C emulation: F32 promotion); M tails end in either half of a
# 16- and 32-lane F16 vector. gemm_kernel_fused checks C (also beyond M), the bitmask, and guards after both.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}"' EXIT

for M in 5 8 12 16 17 31 37 48 63 72; do
  for N in 1 3 7; do
    for K in 9 32; do
      echo "${M} ${N} ${K} ${M} ${K} ${M}" >> "${TESTFILE}"
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done

RESULT=0
for PREC_C in F32 F16; do
  for BINARY_POSTOP in 0 1; do
    for UNARY_POSTOP in 0 1 2 3; do
      if [ "0" = "${BINARY_POSTOP}" ] && [ "0" = "${UNARY_POSTOP}" ]; then continue; fi
      for BETA in 0 1; do
        for BR in "nobr 1" "strdbr 5"; do
          # shellcheck disable=SC2086
          ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" F16 F16 F16 ${PREC_C} "${TESTFILE}" 1 ${BETA} 0 0 0 0 0 0 0 ${BR} 1 1 1 0 ${BINARY_POSTOP} ${UNARY_POSTOP}
          RC=$?
          if [ "254" = "${RC}" ]; then
            RESULT=${RC}
          elif [ "0" != "${RC}" ]; then
            echo "ERROR: C=${PREC_C} bop=${BINARY_POSTOP} uop=${UNARY_POSTOP} beta=${BETA} ${BR}: exit code ${RC}"
            exit ${RC}
          fi
        done
      done
    done
  done
done
exit ${RESULT}
