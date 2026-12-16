#!/usr/bin/env bash
# Usage: codegen_check.sh [arch-filter]
# Builds codegen_dump against the baseline tree (RB_BASE, default /tmp/rb_x86_base at the
# fork commit) and against this worktree, then diffs the per-kernel code hashes.
# The dumps ignore LIBXSMM_X86_GEMM_REGBLOCK of the calling shell: RB_REGBLOCK=0 (default) checks that the planner-off
# code is IDENTICAL to the baseline, RB_REGBLOCK=default runs with the switch unset (planner on), 1 forces it on.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${HERE}/.." && pwd)
BASE=${RB_BASE:-/tmp/rb_x86_base}
OUT=${RB_OUT:-/tmp/rb_x86_codegen}
MODE=${RB_REGBLOCK:-0}
unset LIBXSMM_X86_GEMM_REGBLOCK
if [ "${MODE}" != "default" ]; then export LIBXSMM_X86_GEMM_REGBLOCK=${MODE}; fi
echo "LIBXSMM_X86_GEMM_REGBLOCK=${LIBXSMM_X86_GEMM_REGBLOCK:-<unset>}"
mkdir -p "${OUT}"
for T in base:"${BASE}" new:"${ROOT}"; do
  NAME=${T%%:*}; DIR=${T#*:}
  cc -O1 -I"${DIR}/include" -I"${DIR}/src" "${HERE}/codegen_dump.c" -o "${OUT}/dump_${NAME}" \
    "${DIR}/lib/libxsmm.a" -lpthread -lm -ldl
  "${OUT}/dump_${NAME}" "$@" > "${OUT}/${NAME}.txt"
done
echo "kernels: $(wc -l < "${OUT}/new.txt")  errors(new): $(grep -vc 'err=0' "${OUT}/new.txt" || true)"
if diff -q "${OUT}/base.txt" "${OUT}/new.txt" > /dev/null; then
  echo "IDENTICAL"
else
  echo "DIFFERENT: $(diff "${OUT}/base.txt" "${OUT}/new.txt" | grep -c '^>') lines"
  diff "${OUT}/base.txt" "${OUT}/new.txt" | head -${RB_DIFF_LINES:-20}
  exit 1
fi
