#!/usr/bin/env bash
# Deterministic TN shapes for the inner-product kernel (run via kernel_test_inner_product.sh):
# K from remainder-only up to several runtime K-loop iterations plus remainder for all SIMD widths,
# odd K for BF16/F16, equal and larger leading dimensions, beta 0/1 and all batch-reduce variants.
# FP8 takes A:B pairs (e.g., BF8:HF8), a single FP8 type is used for both.

HERE=$(cd "$(dirname "$0")" && pwd -P)
PREC=${1:-F32}
PREC_A=${PREC%%:*}
PREC_B=${PREC##*:}
# FP32 is checked against a sequential-order reference with a tight bound: K <= 257 still runs the
# 512-bit K-loop several times plus a remainder, beyond that the summation-order error can exceed it
KS="1 2 3 31 33 127 128 129 255 256 257"
case "${PREC_A}" in
  F64) PREC_COMP=F64; PREC_C=F64; KS="${KS} 511 513 1023 1025";;
  F32) PREC_COMP=F32; PREC_C=F32;;
  BF16|F16|BF8|HF8) PREC_COMP=F32; PREC_C=F32; KS="${KS} 511 513 1023 1025";;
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
# F16 GEMMs fall back to the reference kernel on SSE/AVX by design, FP8 GEMMs before ADL; any other fallback is an error
ALLOW_REF=0
if [ "F16" = "${PREC_A}" ] || [ "BF8" = "${PREC_A}" ] || [ "HF8" = "${PREC_A}" ]; then
  # shellcheck disable=SC2086
  TARGET=$(LIBXSMM_VERBOSE=1 ${BIN_INSTR_TOOL} ./gemm_kernel F32 F32 F32 F32 1 1 1 1 1 1 1 0 0 0 1 0 0 0 0 nopf nobr 1 0 1 0 2>&1 \
    | sed -n 's/^LIBXSMM_TARGET: *//p' | head -n1)
  case "${PREC_A}:${TARGET}" in
    F16:sse3|F16:wsm|F16:snb) ALLOW_REF=1;;
    BF8:sse3|BF8:wsm|BF8:snb|BF8:hsw|HF8:sse3|HF8:wsm|HF8:snb|HF8:hsw) ALLOW_REF=1;;
  esac
fi
for BETA in 0 1; do
  for BR in "nobr 1" "addrbr 3" "offsbr 3" "strdbr 3"; do
    # shellcheck disable=SC2086
    ${BIN_INSTR_TOOL} ./gemm_kernel ${PREC_A} ${PREC_B} ${PREC_COMP} ${PREC_C} "${TESTFILE}" 1 ${BETA} 0 0 1 0 0 0 0 ${BR} 0 1 1 0
    CODE=$?
    if [ "254" = "${CODE}" ] && [ "0" = "${ALLOW_REF}" ]; then
      >&2 echo "ERROR: unexpected reference fallback (${PREC}, target ${TARGET:-${LIBXSMM_TARGET:-cpuid}})"
      RESULT=1
    elif [ "0" != "${CODE}" ] && [ "254" != "${CODE}" ]; then
      RESULT=${CODE}
    fi
  done
done
exit ${RESULT}
