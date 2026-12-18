#!/usr/bin/env bash
# Slurm job: strided BRGEMM sweep (rb_x86/br_sweep.c), F32 and F64, M x N x K = 1..100 each, NN, beta=1,
# minimal LDs, count 16 (M*N*K <= 100000) or 8; base vs. new libxsmm.so interleaved in one process per core.
# Submit: sbatch -p <partition> rb_x86/br_sweep.sh <base tree> <new tree> <result dir>
# Env: BRS_WORKERS (cores, one per L2, default 8), BRS_MMAX (default 100), BRS_TARGET_US, BRS_ROUNDS,
#      BRS_LIBXSMM_TARGET (LIBXSMM_TARGET of both builds, e.g. avx512_vl256).
# Output: <result dir>/<partition>/{F32,F64}/M<m>.txt (rerun resumes), summary.txt.
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J rb_brsweep
set -e
BASE=$(cd "$1" && pwd); NEW=$(cd "$2" && pwd)
OUT=$(mkdir -p "$3" && cd "$3" && pwd)/${SLURM_JOB_PARTITION:-local}
WORKERS=${BRS_WORKERS:-8}; MMAX=${BRS_MMAX:-100}
export BRS_TARGET_US=${BRS_TARGET_US:-500} BRS_ROUNDS=${BRS_ROUNDS:-5}
mkdir -p "${OUT}/bin" "${OUT}/F32" "${OUT}/F64"
unset $(env | grep -o '^LIBXSMM_[A-Za-z0-9_]*') || true
export LIBXSMM_VERBOSE=0
if [ "${BRS_LIBXSMM_TARGET}" ]; then export LIBXSMM_TARGET=${BRS_LIBXSMM_TARGET}; fi

gcc -O2 -DREAL=float -I"${NEW}/include" "${NEW}/rb_x86/br_sweep.c" -ldl -o "${OUT}/bin/br_sweep_F32"
gcc -O2 -DREAL=double -I"${NEW}/include" "${NEW}/rb_x86/br_sweep.c" -ldl -o "${OUT}/bin/br_sweep_F64"

# one CPU per L2 cache (no shared L2, no SMT sibling), not the L2 of CPU 0
CPUS=$(lscpu -p=CPU,CACHE | grep -v '^#' | awk -F'[,:]' 'NR == 1 { skip = $4 } $4 != skip && !($4 in seen) { seen[$4] = 1; print $1 }' | head -n "${WORKERS}")
{ hostname; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "cpus:" ${CPUS}
  echo "base: $(cat "${BASE}/COMMIT" 2>/dev/null)"; echo "new: $(cat "${NEW}/COMMIT" 2>/dev/null)"
  echo "BRS_TARGET_US=${BRS_TARGET_US} BRS_ROUNDS=${BRS_ROUNDS} LIBXSMM_TARGET=${LIBXSMM_TARGET:-auto}"; date; } > "${OUT}/info.txt"

TASKS=""
for M in $(seq "${MMAX}" -1 1); do TASKS="${TASKS} F32:${M} F64:${M}"; done
NW=$(wc -w <<< "${CPUS}")
worker() { # $1: worker index, $2: CPU
  local I=0 T PREC M F
  for T in ${TASKS}; do
    if [ "$((I % NW))" = "$1" ]; then
      PREC=${T%%:*}; M=${T#*:}; F=${OUT}/${PREC}/M${M}.txt
      if ! tail -n 1 "${F}" 2>/dev/null | grep -q DONE; then
        taskset -c "$2" "${OUT}/bin/br_sweep_${PREC}" "${BASE}/lib/libxsmm.so.2" "${NEW}/lib/libxsmm.so.2" "${M}" \
          > "${F}.tmp" 2> "${F}.err" || true
        mv "${F}.tmp" "${F}"
      fi
    fi
    I=$((I + 1))
  done
}
W=0
for CPU in ${CPUS}; do worker "${W}" "${CPU}" & W=$((W + 1)); done
wait
date >> "${OUT}/info.txt"

for PREC in F32 F64; do
  echo "== ${PREC} (new/base > 1: new faster)"
  cat "${OUT}/${PREC}"/M*.txt | awk '
    NF == 11 { n++; if ($10 != 1 || $11 != 1) { bad++; print "ERROR", $0; next }
      r = $7; s += log(r); if (r < 0.95) l95++; if (r < 0.9) l90++; if (r < 0.8) l80++; if (r > 1.05) g105++ }
    END { printf("shapes %d, errors %d, geomean %.4f, <0.95: %d, <0.90: %d, <0.80: %d, >1.05: %d\n",
      n, bad, exp(s / (n - bad)), l95, l90, l80, g105) }'
  echo "worst 30 (M N K count gf_base gf_new new/base):"
  cat "${OUT}/${PREC}"/M*.txt | awk 'NF == 11 && $10 == 1 && $11 == 1' | sort -k7,7g | head -n 30 | cut -d' ' -f1-7
done > "${OUT}/summary.txt"
echo done > "${OUT}/DONE"
