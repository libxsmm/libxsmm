#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: bench.sh <shape-file|shape-set> <SP|DP|A,B,COMP,C[,VNNI_A]> [transA transB beta]
# gemm_kernel (file mode, hot caches) of the baseline (PRF_BASE) and this tree, alternating per shape, best of
# PRF_ROUNDS each; every run is validated (exit status, one finite result, max. error <= PRF_TOL).
# Prints "m n k lda ldb ldc gflops_base gflops_new new/base" and the geometric mean; nonzero exit on any failure.
# Env: PRF_BASE (required), PRF_CPU (default 0), PRF_REPS (default 20000), PRF_ROUNDS (default 3), PRF_TOL (1e-3),
#      PRF_ENV_BASE / PRF_ENV_NEW (extra env, e.g. "LIBXSMM_X86_GEMM_REGBLOCK=0"), LIBXSMM_TARGET,
#      PRF_NOMAKE=1 (keep the builds, e.g. concurrent jobs on a shared file system), PRF_RAW (file for raw output),
#      PRF_BR (nobr addrbr offsbr strdbr; default nobr), PRF_BRCOUNT (batches, default 16 for batch-reduce).
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "${HERE}/common.sh"
prf_need_base
SHAPES=$1; PREC=${2:-SP}; TA=${3:-0}; TB=${4:-0}; BETA=${5:-1}
REPS=${PRF_REPS:-20000}; CPU=${PRF_CPU:-0}; TOL=${PRF_TOL:-1e-3}
BR=${PRF_BR:-nobr}; if [ "${BR}" = "nobr" ]; then BRCOUNT=1; else BRCOUNT=${PRF_BRCOUNT:-16}; fi
if [ ! -f "${SHAPES}" ]; then SHAPES="${HERE}/shapes/${SHAPES}.txt"; fi
case ${PREC} in SP) TYPES="F32 F32 F32 F32";; DP) TYPES="F64 F64 F64 F64";; *,*,*,*) TYPES=$(echo "${PREC}" | cut -d, -f1-4 | tr , ' ');;
  *) echo "unknown precision ${PREC}"; exit 1;; esac
# optional fifth field: A in VNNI format
VNNIA=$(echo "${PREC}," | cut -d, -f5); VNNIA=${VNNIA:-0}
DT=${TYPES%% *}

if [ -z "${PRF_NOMAKE}" ]; then
  for D in "${PRF_BASE}" "${PRF_ROOT}"; do
    make -s -C "${D}/samples/xgemm" gemm_kernel > /dev/null
  done
fi

TMP=$(mktemp -d)
ROUNDS=${PRF_ROUNDS:-3}
FAIL=0
run() { # $1: tree, $2: env, $3: shape file, $4: result file; fails unless the run gives one finite, correct result
  local OUT RC=0
  OUT=$(set -o pipefail; env $2 taskset -c "${CPU}" "$1/samples/xgemm/gemm_kernel" ${TYPES} "$3" 1 "${BETA}" 0 0 "${TA}" "${TB}" "${VNNIA}" 0 0 \
    "${BR}" "${BRCOUNT}" 0 "${REPS}" 1 2>&1 | tee -a "${TMP}/raw.txt") || RC=$?
  echo "${OUT}" | awk -v dt="${DT}" '$1==dt && NF>=16 { print $5,$6,$7,$8,$9,$10,$14,$16 }' > "${TMP}/run.txt"
  if [ "${RC}" != "0" ] || [ "$(wc -l < "${TMP}/run.txt")" != "1" ] || \
     ! awk -v tol="${TOL}" '($7+0) > 0 && $7 !~ /inf|nan/ && $8 !~ /inf|nan/ && ($8+0) <= tol { ok = 1 } END { exit !ok }' "${TMP}/run.txt"; then
    return 1
  fi
  cat "${TMP}/run.txt" >> "$4"
}
# per shape, alternate base/new and keep the best of each (frequency changes, OS noise)
while read -r LINE; do
  [ -z "${LINE}" ] && continue
  echo "${LINE}" > "${TMP}/shape.txt"
  : > "${TMP}/b.txt"; : > "${TMP}/n.txt"
  OK=1
  for R in $(seq 1 "${ROUNDS}"); do
    run "${PRF_BASE}" "${PRF_ENV_BASE}" "${TMP}/shape.txt" "${TMP}/b.txt" || OK=0
    run "${PRF_ROOT}" "${PRF_ENV_NEW}" "${TMP}/shape.txt" "${TMP}/n.txt" || OK=0
  done
  B=$(sort -k7,7gr "${TMP}/b.txt" | head -1); N=$(sort -k7,7gr "${TMP}/n.txt" | head -1)
  if [ "${OK}" = "1" ] && [ -n "${B}" ] && [ -n "${N}" ]; then
    echo "${B} ${N}" >> "${TMP}/pairs.txt"
  else
    echo "${LINE} FAILED (a run failed, gave no/several results or a wrong result; best base: ${B:-none}, new: ${N:-none})" >> "${TMP}/failed.txt"
    FAIL=1
  fi
done < "${SHAPES}"
if [ -n "${PRF_RAW}" ]; then cp "${TMP}/raw.txt" "${PRF_RAW}"; fi
if [ -f "${TMP}/failed.txt" ]; then cat "${TMP}/failed.txt"; fi
touch "${TMP}/pairs.txt"
awk -v tol="${TOL}" '
  { err = ($8 > $16) ? $8 : $16; r = $15/$7; s += log(r); n++;
    if (err > tol) bad++;
    printf("%5i %5i %5i %5i %5i %5i %9.2f %9.2f %6.3f%s\n", $1,$2,$3,$4,$5,$6,$7,$15,r,(err > tol) ? "  ERROR" : "") }
  END { if (n > 0) printf("geomean new/base: %.4f over %i shapes, errors: %i\n", exp(s/n), n, bad); exit (bad > 0) }' "${TMP}/pairs.txt" || FAIL=1
rm -rf "${TMP}"
exit ${FAIL}
