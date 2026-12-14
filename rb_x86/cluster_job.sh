#!/usr/bin/env bash
# Slurm job: correctness + performance of the x86 register blocking planner vs. baseline on one node.
# Submit from the branch tree: sbatch -p <partition> --exclusive rb_x86/cluster_job.sh
# Env: RB_BASE (baseline tree, default ../rb_x86_base), RB_SETS (default "small_mnk:SP small_mnk:DP mrem:SP square:SP"),
#      RB_RESULTS (output dir, default ../rb_x86_results/<partition>)
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH -J rb_x86
set -e
HERE=${SLURM_SUBMIT_DIR:-$(pwd)}/rb_x86
ROOT=$(cd "${HERE}/.." && pwd)
export RB_BASE=${RB_BASE:-$(cd "${ROOT}/../rb_x86_base" && pwd)}
PART=${SLURM_JOB_PARTITION:-local}
OUT=${RB_RESULTS:-${ROOT}/../rb_x86_results}/${PART}
SETS=${RB_SETS:-"small_mnk:SP small_mnk:DP mrem:SP square:SP"}
mkdir -p "${OUT}"

# pick one P core and one E core on hybrid parts (CPUID leaf 0x1A), otherwise one core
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

{ hostname; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "cores: ${CORES}";
  LIBXSMM_VERBOSE=1 "${ROOT}/samples/xgemm/gemm_kernel" F32 F32 F32 F32 8 8 8 8 8 8 1 1 0 0 0 0 0 0 0 nopf nobr 1 0 1 2>&1 | grep -iE 'target|arch' | head -3; } > "${OUT}/info.txt"

for CC in ${CORES}; do
  TYPE=${CC%%:*}; CPU=${CC#*:}
  for S in ${SETS}; do
    SET=${S%%:*}; PREC=${S#*:}
    RB_NOMAKE=1 RB_RAW="${OUT}/raw_${SET}_${PREC}_${TYPE}.txt" RB_CPU=${CPU} RB_ROUNDS=${RB_ROUNDS:-3} RB_REPS=${RB_REPS:-5000} RB_ENV_NEW="${RB_ENV_NEW:-LIBXSMM_X86_GEMM_REGBLOCK=1}" \
      "${HERE}/bench.sh" "${SET}" "${PREC}" > "${OUT}/bench_${SET}_${PREC}_${TYPE}.txt" 2>&1 || true
  done
done
echo done > "${OUT}/DONE"
