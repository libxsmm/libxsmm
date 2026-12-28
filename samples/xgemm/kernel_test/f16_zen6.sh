#!/usr/bin/env bash
# Zen 6 uses AVX512-FP16 without AMX, so these kernels also run on EMR and GNR.
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
trap 'rm -f "${TESTFILE}"' EXIT
export LIBXSMM_TARGET=zen6
export LIBXSMM_X86_GEMM_REGBLOCK=1

# A single vector of up to 32 rows exercises broadcast FMA with 4, 2 or 1
# accumulator sets. Cover unrolled K, the four-step loop and its remainders,
# then a multi-vector tile with a masked tail. Padded ldb works for NN and NT.
cat > "${TESTFILE}" <<'SHAPES'
13 5 23 80 80 80
32 5 25 80 80 80
17 6 26 80 80 80
31 11 27 80 80 80
32 12 24 80 80 80
65 5 29 80 80 80
SHAPES

# Explicit F16 uses native half precision. IMPLICIT retains F32 accumulation.
for COMP in F16 IMPLICIT; do
  for OUT in F16 F32; do
    for TRANS_B in 0 1; do
      for BETA in 0 1; do
        # Require a JIT kernel: gemm_kernel returns 254 for a reference fallback.
        ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F16 F16 "${COMP}" "${OUT}" "${TESTFILE}" \
          1 "${BETA}" 0 0 0 "${TRANS_B}" 0 0 0 nobr 1 1 1 1 0 || exit 1
      done
    done
  done
done
