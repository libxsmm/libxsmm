#!/usr/bin/env bash
# Usage: codegen_check.sh [arch-filter]
# Builds codegen_dump against the baseline tree (RB_BASE, default /tmp/rb_x86_base at the
# fork commit) and against this worktree, then diffs the per-kernel code hashes.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "${HERE}/.." && pwd)
BASE=${RB_BASE:-/tmp/rb_x86_base}
OUT=${RB_OUT:-/tmp/rb_x86_codegen}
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
