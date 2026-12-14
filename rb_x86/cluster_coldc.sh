#!/usr/bin/env bash
# Slurm job: cold-C benchmark (rb_x86/cold_c.c) of main (RB_BASE) and this tree with C prefetch modes 0/1/2,
# C footprints in L3 and memory. Submit from the branch tree: sbatch -p <partition> --exclusive rb_x86/cluster_coldc.sh
# Output: ${RB_RESULTS:-../rb_x86_results}/<partition>/coldc_<prec>_<MB>_<variant>_<P|E|X>.txt (m n k lda ldb ldc hot cold)
#SBATCH -N 1
#SBATCH -t 4:00:00
#SBATCH -J rb_x86_coldc
set -e
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}/rb_x86
ROOT=$(cd "${HERE}/.." && pwd)
BASE=${RB_BASE:-$(cd "${ROOT}/../rb_x86_base" && pwd)}
PART=${SLURM_JOB_PARTITION:-local}
OUT=${RB_RESULTS:-${ROOT}/../rb_x86_results}/${PART}
SHAPES=${RB_SHAPES:-${HERE}/shapes/coldc.txt}
mkdir -p "${OUT}"
TMP=$(mktemp -d)
cc -O2 -std=c99 -I"${BASE}/include" "${HERE}/cold_c.c" "${BASE}/lib/libxsmm.a" -lpthread -lm -ldl -lrt -o "${TMP}/cold_base"
cc -O2 -std=c99 -I"${ROOT}/include" "${HERE}/cold_c.c" "${ROOT}/lib/libxsmm.a" -lpthread -lm -ldl -lrt -o "${TMP}/cold_new"
cat > "${TMP}/coretype.c" <<'EOF'
#include <stdio.h>
#include <cpuid.h>
int main(void) { unsigned int a, b, c, d; __cpuid_count(0x1a, 0, a, b, c, d); printf("%x\n", a >> 24); return 0; }
EOF
cc -O "${TMP}/coretype.c" -o "${TMP}/coretype"
PCORE=""; ECORE=""
for C in $(seq 1 $(($(nproc) - 1))); do
  T=$(taskset -c "${C}" "${TMP}/coretype")
  if [ "${T}" = "40" ] && [ -z "${PCORE}" ]; then PCORE=${C}; fi
  if [ "${T}" = "20" ] && [ -z "${ECORE}" ]; then ECORE=${C}; fi
done
CORES=""
if [ -n "${PCORE}" ]; then CORES="P:${PCORE}"; fi
if [ -n "${ECORE}" ]; then CORES="${CORES} E:${ECORE}"; fi
if [ -z "${CORES}" ]; then CORES="X:2"; fi
for CC in ${CORES}; do
  TYPE=${CC%%:*}; CPU=${CC#*:}
  for PREC in ${RB_PRECS:-F32}; do
    for MB in ${RB_MBS:-16 512}; do
      taskset -c "${CPU}" "${TMP}/cold_base" "${SHAPES}" ${PREC} 1 ${MB} 5 > "${OUT}/coldc_${PREC}_${MB}_main_${TYPE}.txt"
      for V in 0 1 2; do
        LIBXSMM_X86_GEMM_REGBLOCK=1 LIBXSMM_X86_GEMM_RB_CPF=${V} taskset -c "${CPU}" "${TMP}/cold_new" "${SHAPES}" ${PREC} 1 ${MB} 5 \
          > "${OUT}/coldc_${PREC}_${MB}_cpf${V}_${TYPE}.txt"
      done
    done
  done
done
rm -rf "${TMP}"
echo done > "${OUT}/COLDC_DONE"
