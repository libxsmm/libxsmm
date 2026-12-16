#!/usr/bin/env bash
# Slurm job: tile_sweep.sh on the P and/or E core of a node, SP and DP.
# Submit from the branch tree: sbatch -p <partition> --exclusive rb_x86/cluster_sweep.sh
#SBATCH -N 1
#SBATCH -t 4:00:00
#SBATCH -J rb_x86_sweep
set -e
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}/rb_x86
ROOT=$(cd "${HERE}/.." && pwd)
PART=${SLURM_JOB_PARTITION:-local}
OUT=${RB_RESULTS:-${ROOT}/../rb_x86_results}/${PART}
mkdir -p "${OUT}"
cat > /tmp/rb_coretype.c <<'EOF'
#include <stdio.h>
#include <cpuid.h>
int main(void) { unsigned int a, b, c, d; __cpuid_count(0x1a, 0, a, b, c, d); printf("%x\n", a >> 24); return 0; }
EOF
cc -O /tmp/rb_coretype.c -o /tmp/rb_coretype
PCORE=""; ECORE=""
for C in $(seq 1 $(($(nproc) - 1))); do
  T=$(taskset -c "${C}" /tmp/rb_coretype)
  if [ "${T}" = "40" ] && [ -z "${PCORE}" ]; then PCORE=${C}; fi
  if [ "${T}" = "20" ] && [ -z "${ECORE}" ]; then ECORE=${C}; fi
done
CORES=""
if [ -n "${PCORE}" ]; then CORES="P:${PCORE}"; fi
if [ -n "${ECORE}" ]; then CORES="${CORES} E:${ECORE}"; fi
if [ -z "${CORES}" ]; then CORES="X:2"; fi
if grep -q avx512f /proc/cpuinfo; then ISA=vl512; else ISA=avx2; fi
ISA=${RB_ISA:-${ISA}}
for CC in ${CORES}; do
  TYPE=${CC%%:*}; CPU=${CC#*:}
  for PREC in SP DP; do
    RB_NOMAKE=1 RB_ISA=${ISA} RB_CPU=${CPU} "${HERE}/tile_sweep.sh" ${PREC} > "${OUT}/tiles_${PREC}_${TYPE}.txt" 2>&1 || true
  done
done
echo done > "${OUT}/SWEEP_DONE"
