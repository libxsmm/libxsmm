#!/usr/bin/env bash
# GEMM numerics against the reference (libxsmm/libxsmm#1156): F16 accumulation is bit-exact against the per-target
# model (GEMM_KERNEL_EXACT), the fused bias (another type, or a full matrix D) is added in F32 after beta*C and the
# products, VNNI C with ldc > M leaves the padding rows untouched, and store_cp (GEMM_KERNEL_STORE_CP) keeps C before the
# activation and writes the activation to Cp. Exit code 254 (reference kernel) is no error.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
# M of more than one vector: a JIT kernel with a single-vector tile splits K into two accumulator chains
EXACTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}" "${EXACTFILE}"' EXIT

for M in 37 64 5 16; do
  for N in 8 4; do
    for K in 4 8; do
      echo "${M} ${N} ${K} ${M} ${K} ${M}" >> "${TESTFILE}"
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done
for M in 37 64; do
  for N in 8 4; do
    for K in 4 9; do
      echo "${M} ${N} ${K} ${M} ${K} ${M}" >> "${EXACTFILE}"
      echo "${M} ${N} ${K} 100 100 100" >> "${EXACTFILE}"
    done
  done
done

RESULT=0
run() {
  "$@"
  RC=$?
  if [ "254" = "${RC}" ]; then
    RESULT=${RC}
  elif [ "0" != "${RC}" ]; then
    echo "ERROR: $*: exit code ${RC}"
    exit ${RC}
  fi
}

# shellcheck disable=SC2086
for BETA in 0 1; do
  for PREC_C in F16 F32; do
    for PREC_COMP in F16 IMPLICIT; do
      run env GEMM_KERNEL_EXACT=1 ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F16 F16 ${PREC_COMP} ${PREC_C} "${EXACTFILE}" \
        1 ${BETA} 0 0 0 0 0 0 0 nobr 1 1 1 1 0
    done
    # column bias of any type is added in F32 (exact for F16 accumulation)
    for PREC_COMP in F16 F32; do
      for BIAS_TYPE in F32 F16 BF16 BF8 HF8; do
        for UNARY_POSTOP in 0 1; do
          run env GEMM_KERNEL_EXACT=1 GEMM_KERNEL_BIAS_TYPE=${BIAS_TYPE} ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" F16 F16 ${PREC_COMP} ${PREC_C} \
            "${EXACTFILE}" 1 ${BETA} 0 0 0 0 0 0 0 nobr 1 1 1 1 0 1 ${UNARY_POSTOP}
        done
      done
    done
  done
  for UNARY_POSTOP in 0 1 3; do
    run env GEMM_KERNEL_BIAS_TYPE=F32 ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" BF16 BF16 F32 BF16 "${TESTFILE}" \
      1 ${BETA} 0 0 0 0 0 0 0 nobr 1 1 1 1 0 1 ${UNARY_POSTOP}
    for PREC_C in F32 BF16; do
      PREC_AB=$([ "F32" = "${PREC_C}" ] && echo F32 || echo BF16)
      run env GEMM_KERNEL_BIAS_FULL=1 ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" ${PREC_AB} ${PREC_AB} F32 ${PREC_C} "${TESTFILE}" \
        1 ${BETA} 0 0 0 0 0 0 0 nobr 1 1 1 1 0 1 ${UNARY_POSTOP}
    done
  done
  run ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" BF16 BF16 F32 BF16 "${TESTFILE}" 1 ${BETA} 0 0 0 0 0 0 1 nobr 1 1 1 1 0
  # store_cp: C before, Cp after the activation (flat and VNNI A, F16 split store)
  for UNARY_POSTOP in 1 3; do
    for PREC in F32:F32:F32:F32:0 BF16:BF16:F32:BF16:0 BF16:BF16:F32:BF16:1 BF16:BF16:F32:F32:1 F16:F16:F16:F16:0 F16:F16:F16:F32:0; do
      IFS=: read -r PREC_A PREC_B PREC_COMP PREC_C AVNNI <<< "${PREC}"
      run env GEMM_KERNEL_STORE_CP=1 ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel_fused" ${PREC_A} ${PREC_B} ${PREC_COMP} ${PREC_C} "${TESTFILE}" \
        1 ${BETA} 0 0 0 0 ${AVNNI} 0 0 nobr 1 1 1 1 0 1 ${UNARY_POSTOP}
    done
  done
done
exit ${RESULT}
