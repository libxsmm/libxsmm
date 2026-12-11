#!/usr/bin/env bash
# Deterministic TN shapes for the inner-product kernel (run via kernel_test_inner_product.sh):
# K from remainder-only up to several runtime K-loop iterations plus remainder for all SIMD widths,
# odd K for BF16/F16, equal and larger leading dimensions, beta 0/1 and all batch-reduce variants.

HERE=$(cd "$(dirname "$0")" && pwd -P)
PREC=${1:-F32}
# FP32 is checked against a sequential-order reference with a tight bound: K <= 257 still runs the
# 512-bit K-loop several times plus a remainder, beyond that the summation-order error can exceed it
KS="1 2 3 31 33 127 128 129 255 256 257"
case "${PREC}" in
  F64) PREC_COMP=F64; PREC_C=F64; KS="${KS} 511 513 1023 1025";;
  F32) PREC_COMP=F32; PREC_C=F32;;
  BF16|F16) PREC_COMP=F32; PREC_C=F32; KS="${KS} 511 513 1023 1025";;
  *) >&2 echo "ERROR: unsupported precision ${PREC}"; exit 1;;
esac

TESTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}"' EXIT
for M in 1 5 17; do
  for N in 1 9; do
    for K in ${KS}; do
      echo "${M} ${N} ${K} ${K} ${K} ${M}"
      echo "${M} ${N} ${K} $((K+3)) $((K+1)) $((M+2))"
    done
  done
done > "${TESTFILE}"

RESULT=0
cd "${HERE}/.." || exit 1
for BETA in 0 1; do
  for BR in "nobr 1" "addrbr 3" "offsbr 3" "strdbr 3"; do
    # shellcheck disable=SC2086
    ${BIN_INSTR_TOOL} ./gemm_kernel ${PREC} ${PREC} ${PREC_COMP} ${PREC_C} "${TESTFILE}" 1 ${BETA} 0 0 1 0 0 0 0 ${BR} 0 1 1 0
    CODE=$?
    # 254: the reference kernel was used (F16 on SSE/AVX)
    if [ "0" != "${CODE}" ] && [ "254" != "${CODE}" ]; then
      RESULT=${CODE}
    fi
  done
done
exit ${RESULT}
