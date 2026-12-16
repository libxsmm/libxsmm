#!/usr/bin/env bash
# x86 register blocking: forced plans with two M strips of different N widths (split-M pointer rewinds),
# F32 NT, strided batch-reduce, padded ldc; gemm_kernel compares every output against its reference
# (run by kernel_test.sh). Elsewhere the variables are ignored and the plain kernel is tested.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
OUTFILE=$(mktemp)
ERRFILE=$(mktemp)
trap 'rm -f "${TESTFILE}" "${OUTFILE}" "${ERRFILE}"' EXIT

for M in 21 37 45; do
  for N in 5 13 24; do
    for K in 7 32; do
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done

export LIBXSMM_X86_GEMM_REGBLOCK=1
export LIBXSMM_X86_GEMM_RB_VERBOSE=1
RESULT=0
for PLAN in "16x4,7" "8x2,5" "24x3,1"; do
  for BETA in 0 1; do
    # separate files: verbose stderr (LIBXSMM_VERBOSE) can land inside the buffered stdout result lines
    LIBXSMM_X86_GEMM_RB_PLAN=${PLAN} ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F32 F32 F32 F32 "${TESTFILE}" 1 ${BETA} 0 0 0 1 0 0 0 strdbr 5 ${BETA} 1 1 0 > "${OUTFILE}" 2> "${ERRFILE}"
    RC=$?
    cat "${OUTFILE}" "${ERRFILE}"
    # 254: correct results from the reference kernel (no JIT kernel on this platform), reported as REFER by tool_pexec
    if [ "254" = "${RC}" ]; then RESULT=254; elif [ "0" != "${RC}" ]; then exit ${RC}; else
      # JIT: exactly one result per shape within the F32 tolerance (a retried case reports its shape twice)
      if ! awk -v n="$(wc -l < "${TESTFILE}")" 'NF == 16 && $1 == "F32" && $2 == "F32" && $3 == "F32" && $4 == "F32" && $11 == "5" {
             key = $5" "$6" "$7; ++count[key]; ++lines; if ($16 !~ /^[0-9.]+$/ || ($16 + 0) >= 0.000012) bad = 1 }
           END { for (key in count) if (1 != count[key]) bad = 1; exit (bad || lines != n) }' "${OUTFILE}"; then
        echo "ERROR: plan ${PLAN} beta=${BETA}: missing, repeated, or inaccurate results"
        exit 1
      fi
      # x86 prints the plans: at least one kernel must have M strips with different N blocks ("[n off+range/block: m off+...")
      if grep -q "^LIBXSMM_X86_GEMM_RB:" "${ERRFILE}" && ! awk '/^LIBXSMM_X86_GEMM_RB:/ {
             np = split($0, p, "\\[n "); split("", nb)
             for (i = 2; i <= np; ++i) { split(p[i], a, "[/:]"); split(p[i], b, "m "); split(b[2], c, "+"); nb[c[1]] = a[2] }
             for (x in nb) for (y in nb) if (x != y && nb[x] != nb[y]) found = 1 }
           END { exit !found }' "${ERRFILE}"; then
        echo "ERROR: plan ${PLAN} beta=${BETA}: no kernel with M strips of different N blocks"
        exit 1
      fi
    fi
  done
done
exit ${RESULT}
