#!/usr/bin/env bash
# Usage: bench.sh <shape-file|shape-set> <SP|DP> [transA transB beta]
# Runs gemm_kernel (file mode, hot L1) built against the baseline (RB_BASE) and this tree,
# prints "m n k lda ldb ldc gflops_base gflops_new new/base" and the geometric mean speedup.
# Env: RB_BASE (baseline tree), RB_CPU (pin core, default 0), RB_REPS (default 20000),
#      RB_ENV_BASE / RB_ENV_NEW (extra env, e.g. "LIBXSMM_X86_GEMM_REGBLOCK=1"), LIBXSMM_TARGET,
#      RB_NOMAKE=1 (do not touch the builds, e.g. concurrent jobs on a shared file system), RB_RAW (dir for raw lines).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${HERE}/.." && pwd)
BASE=${RB_BASE:-/tmp/rb_x86_base}
SHAPES=$1; PREC=${2:-SP}; TA=${3:-0}; TB=${4:-0}; BETA=${5:-1}
REPS=${RB_REPS:-20000}; CPU=${RB_CPU:-0}
if [ ! -f "${SHAPES}" ]; then SHAPES="${HERE}/shapes/${SHAPES}.txt"; fi
case ${PREC} in SP) DT=F32;; DP) DT=F64;; *) echo "unknown precision ${PREC}"; exit 1;; esac

if [ -z "${RB_NOMAKE}" ]; then
  for D in "${BASE}" "${ROOT}"; do
    make -s -C "${D}/samples/xgemm" gemm_kernel > /dev/null
  done
fi

TMP=$(mktemp -d)
ROUNDS=${RB_ROUNDS:-3}
FAIL=0
run() { # $1: tree, $2: env, $3: shape file, $4: result file; fails unless the run gives one finite, correct result
  local OUT RC=0
  OUT=$(set -o pipefail; env $2 taskset -c "${CPU}" "$1/samples/xgemm/gemm_kernel" ${DT} ${DT} ${DT} ${DT} "$3" 1 "${BETA}" 0 0 "${TA}" "${TB}" 0 0 0 \
    nobr 1 0 "${REPS}" 1 2>&1 | tee -a "${TMP}/raw.txt") || RC=$?
  echo "${OUT}" | awk -v dt=${DT} '$1==dt && NF>=16 { print $5,$6,$7,$8,$9,$10,$14,$16 }' > "${TMP}/run.txt"
  if [ "${RC}" != "0" ] || [ "$(wc -l < "${TMP}/run.txt")" != "1" ] || \
     ! awk '($7+0) > 0 && $7 !~ /inf|nan/ && $8 !~ /inf|nan/ && ($8+0) <= 1e-3 { ok = 1 } END { exit !ok }' "${TMP}/run.txt"; then
    return 1
  fi
  cat "${TMP}/run.txt" >> "$4"
}
# per shape, alternate base/new for ROUNDS rounds and keep the best of each (laptops throttle, WSL migrates vCPUs)
while read -r LINE; do
  [ -z "${LINE}" ] && continue
  echo "${LINE}" > "${TMP}/shape.txt"
  : > "${TMP}/b.txt"; : > "${TMP}/n.txt"
  OK=1
  for R in $(seq 1 "${ROUNDS}"); do
    run "${BASE}" "${RB_ENV_BASE}" "${TMP}/shape.txt" "${TMP}/b.txt" || OK=0
    run "${ROOT}" "${RB_ENV_NEW}" "${TMP}/shape.txt" "${TMP}/n.txt" || OK=0
  done
  B=$(sort -k7,7gr "${TMP}/b.txt" | head -1); N=$(sort -k7,7gr "${TMP}/n.txt" | head -1)
  if [ "${OK}" = "1" ] && [ -n "${B}" ] && [ -n "${N}" ]; then
    echo "${B} ${N}" >> "${TMP}/pairs.txt"
  else
    echo "${LINE} FAILED (a run failed, gave no/several results or a wrong result; best base: ${B:-none}, new: ${N:-none})" >> "${TMP}/failed.txt"
    FAIL=1
  fi
done < "${SHAPES}"
if [ -n "${RB_RAW}" ]; then cp "${TMP}/raw.txt" "${RB_RAW}"; fi
if [ -f "${TMP}/failed.txt" ]; then cat "${TMP}/failed.txt"; fi
touch "${TMP}/pairs.txt"
awk '
  { err = ($8 > $16) ? $8 : $16; r = $15/$7; s += log(r); n++;
    if (err > 1e-3) bad++;
    printf("%5i %5i %5i %5i %5i %5i %9.2f %9.2f %6.3f%s\n", $1,$2,$3,$4,$5,$6,$7,$15,r,(err > 1e-3) ? "  ERROR" : "") }
  END { if (n > 0) printf("geomean new/base: %.4f over %i shapes, errors: %i\n", exp(s/n), n, bad); exit (bad > 0) }' "${TMP}/pairs.txt" || FAIL=1
rm -rf "${TMP}"
exit ${FAIL}
