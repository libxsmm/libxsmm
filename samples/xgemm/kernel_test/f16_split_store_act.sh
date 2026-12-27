#!/usr/bin/env bash
# F16 compute with F32 or F16 C: column bias, fused ReLU, ReLU with bitmask, and sigmoid (native F16: split store
# of each F16 accumulator into two F32 halves; F16C emulation: F32 promotion); M tails end in either half of a
# 16- and 32-lane F16 vector. gemm_kernel_fused checks C (also beyond M), the bitmask, and guards after both.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}"' EXIT

# M > 16 first: reference-only targets stop after 10 shapes (REFERENCE_TEST_LIMIT)
for M in 37 63 72 5 8 12 16 17 31 48; do
  for N in 7 3 1; do
    for K in 9 32; do
      echo "${M} ${N} ${K} ${M} ${K} ${M}" >> "${TESTFILE}"
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done

RESULT=0
# usage: run <zero_a> <prec_c> <bop> <uop> <beta> <br_type> <br_count>
run() {
  # shellcheck disable=SC2086
  GEMM_KERNEL_ZERO_A=$1 GEMM_KERNEL_MASK_LD_M=${MASK_LD_M:-0} ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" F16 F16 F16 $2 "${TESTFILE}" 1 $5 0 0 0 0 0 0 0 $6 $7 1 1 1 0 $3 $4
  RC=$?
  if [ "254" = "${RC}" ]; then
    RESULT=${RC}
  elif [ "0" != "${RC}" ]; then
    echo "ERROR: zero_a=$1 mask_ld_m=${MASK_LD_M:-0} C=$2 bop=$3 uop=$4 beta=$5 $6 $7: exit code ${RC}"
    exit ${RC}
  fi
}

for PREC_C in F32 F16; do
  for BINARY_POSTOP in 0 1; do
    for UNARY_POSTOP in 0 1 2 3; do
      if [ "0" = "${BINARY_POSTOP}" ] && [ "0" = "${UNARY_POSTOP}" ]; then continue; fi
      for BETA in 0 1; do
        run 0 ${PREC_C} ${BINARY_POSTOP} ${UNARY_POSTOP} ${BETA} nobr 1
        run 0 ${PREC_C} ${BINARY_POSTOP} ${UNARY_POSTOP} ${BETA} strdbr 5
      done
    done
  done
  # A = 0: (beta*C +) bias must be exact, e.g. an F32 bias must reach F32 C without rounding to F16,
  # and F32 C (seeded beyond the F16 range) must be added in F32
  for BINARY_POSTOP in 0 1; do
    for UNARY_POSTOP in 0 1; do
      for BETA in 0 1; do
        run 1 ${PREC_C} ${BINARY_POSTOP} ${UNARY_POSTOP} ${BETA} nobr 1
      done
    done
  done
  # ReLU bitmask stride (ldcp) from M, independent of ldc (shapes with ldc=100)
  for BETA in 0 1; do
    MASK_LD_M=1 run 0 ${PREC_C} 0 2 ${BETA} nobr 1
  done
done
exit ${RESULT}
