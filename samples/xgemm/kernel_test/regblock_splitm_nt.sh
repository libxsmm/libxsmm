#!/usr/bin/env bash
# x86 register blocking: forced plans with two M strips of different N widths (split-M pointer rewinds),
# F32 NT, strided batch-reduce, padded ldc; gemm_kernel compares every output against its reference
# (run by kernel_test.sh). Elsewhere the variables are ignored and the plain kernel is tested.

HERE=$(cd "$(dirname "$0")" && pwd -P)
TESTFILE=$(mktemp)
OUTFILE=$(mktemp)
ERRFILE=$(mktemp)
PROBE=$(mktemp)
trap 'rm -f "${TESTFILE}" "${OUTFILE}" "${ERRFILE}" "${PROBE}"' EXIT

for M in 21 37 45; do
  for N in 5 13 24; do
    for K in 7 32; do
      echo "${M} ${N} ${K} 100 100 100" >> "${TESTFILE}"
    done
  done
done
NSHAPES=$(wc -l < "${TESTFILE}")

export LIBXSMM_X86_GEMM_REGBLOCK=1
export LIBXSMM_X86_GEMM_RB_VERBOSE=1

# JIT target of the x86 GEMM generator (it prints its plans) for this kind of kernel, independent of the test runs below
echo "45 24 32 100 100 100" > "${PROBE}"
ARCH=$(${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F32 F32 F32 F32 "${PROBE}" 1 1 0 0 0 1 0 0 0 strdbr 5 1 1 1 0 2>&1 >/dev/null \
  | sed -n 's/^LIBXSMM_X86_GEMM_RB: arch=\([0-9][0-9]*\).*/\1/p' | head -n 1)
# planner targets (libxsmm_cpuid.h, see libxsmm_generator_gemm_x86_rb_is_applicable): SSE3..AVX2_SRF, AVX512_VL256_SKX..NVL,
# AVX512_SKX..ACE2; not VL128 and not ACE2_HPC (F32/F64 outer products)
ELIGIBLE=0
if [ "${ARCH}" ] && { { [ "${ARCH}" -ge 1003 ] && [ "${ARCH}" -le 1008 ]; } || { [ "${ARCH}" -ge 1051 ] && [ "${ARCH}" -le 1054 ]; } || \
                      { [ "${ARCH}" -ge 1101 ] && [ "${ARCH}" -le 1110 ]; }; }; then
  ELIGIBLE=1
fi
echo "x86 GEMM target: ${ARCH:-none}, register blocking planner: $([ "1" = "${ELIGIBLE}" ] && echo yes || echo no)"

RESULT=0
# plans "<rows>x<n main>,<n tail>" within the N limits of all planner targets (SSE: 3 for 16 rows, 2 for 24 rows)
for PLAN in "16x3,2" "8x2,5" "24x2,1"; do
  for BETA in 0 1; do
    # separate files: verbose stderr (LIBXSMM_VERBOSE) can land inside the buffered stdout result lines
    LIBXSMM_X86_GEMM_RB_PLAN=${PLAN} ${BIN_INSTR_TOOL} "${HERE}/../gemm_kernel" F32 F32 F32 F32 "${TESTFILE}" 1 ${BETA} 0 0 0 1 0 0 0 strdbr 5 ${BETA} 1 1 0 > "${OUTFILE}" 2> "${ERRFILE}"
    RC=$?
    cat "${OUTFILE}" "${ERRFILE}"
    # 254: correct results from the reference kernel, reported as REFER by tool_pexec (a failure on planner targets)
    if [ "254" = "${RC}" ] && [ "1" = "${ELIGIBLE}" ]; then
      echo "ERROR: plan ${PLAN} beta=${BETA}: reference kernel instead of a JIT kernel on target ${ARCH}"
      exit 1
    elif [ "254" = "${RC}" ]; then RESULT=254; elif [ "0" != "${RC}" ]; then exit ${RC}; else
      # JIT: exactly one result per shape within the F32 tolerance (a retried case reports its shape twice)
      if ! awk -v n="${NSHAPES}" 'NF == 16 && $1 == "F32" && $2 == "F32" && $3 == "F32" && $4 == "F32" && $11 == "5" {
             key = $5" "$6" "$7; ++count[key]; ++lines; if ($16 !~ /^[0-9.]+$/ || ($16 + 0) >= 0.000012) bad = 1 }
           END { for (key in count) if (1 != count[key]) bad = 1; exit (bad || lines != n) }' "${OUTFILE}"; then
        echo "ERROR: plan ${PLAN} beta=${BETA}: missing, repeated, or inaccurate results"
        exit 1
      fi
      # planner targets: per kernel exactly the requested plan ("[n off+range/block: m off+range/block<flags>]"), i.e., strips
      # of <rows> rows plus the remainder, each covering N with the equalized blocks of its N cap; at least one split-M kernel
      if [ "1" = "${ELIGIBLE}" ] && ! awk -v n="${NSHAPES}" -v plan="${PLAN}" '
           function lo(N, cap) { return int(N / (int((N - 1) / cap) + 1)) }
           function hi(N, cap,  ch) { ch = int((N - 1) / cap) + 1; return (N % ch) ? lo(N, cap) + 1 : lo(N, cap) }
           BEGIN { split(plan, q, /[x,]/); R = q[1] + 0; C0 = q[2] + 0; C1 = q[3] + 0 }
           /^LIBXSMM_X86_GEMM_RB:/ {
             ++plans; match($0, /M=[0-9]+/); M = substr($0, RSTART + 2, RLENGTH - 2) + 0
             match($0, /N=[0-9]+/); N = substr($0, RSTART + 2, RLENGTH - 2) + 0
             split("", off); split("", rng); split("", hgt); split("", cap); split("", cover); split("", wmax); ok = 1
             full = int(M / R) * R; ns = 0
             if (full > 0) { off[++ns] = 0; rng[ns] = full; hgt[ns] = R; cap[ns] = C0 }
             if (M > full) { off[++ns] = full; rng[ns] = M - full; hgt[ns] = M - full; cap[ns] = C1 }
             np = split($0, p, "\\[n ")
             for (i = 2; i <= np; ++i) {
               if (2 != split(p[i], t, " m ")) ok = 0
               split(p[i], d, /[^0-9]+/); s = 0
               for (j = 1; j <= ns; ++j) if (off[j] == d[4] + 0) s = j
               if (0 == s || d[5] + 0 != rng[s] || d[6] + 0 != hgt[s]) ok = 0
               if (0 != s) {
                 b = d[3] + 0; cover[s] += d[2]; if (b > wmax[s]) wmax[s] = b
                 if ((b != lo(N, cap[s]) && b != hi(N, cap[s])) || (d[2] % b)) ok = 0
               }
             }
             for (j = 1; j <= ns; ++j) if (cover[j] != N || wmax[j] != hi(N, cap[j])) ok = 0
             if (!ok) { print "unexpected plan: " $0; bad = 1 }
             if (2 == ns && wmax[1] != wmax[2]) found = 1 }
           END { exit (bad || !found || plans != n) }' "${ERRFILE}"; then
        echo "ERROR: plan ${PLAN} beta=${BETA}: kernels do not use the requested plan (or no split-M kernel)"
        exit 1
      fi
    fi
  done
done
exit ${RESULT}
