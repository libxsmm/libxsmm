#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: codegen_check.sh [arch-filter [allprec|a64]]
# Builds codegen_dump against the baseline (PRF_BASE) and this tree and diffs the per-kernel code hashes
# (~700k kernels: x86 archs x F32/F64/BF16/I8 x NN/TN/NT/beta=0/BR x shapes; "a64": AArch64 archs). A
# refactoring must report IDENTICAL.
# The dumps ignore LIBXSMM_X86_GEMM_REGBLOCK/LIBXSMM_AARCH64_GEMM_REGBLOCK of the calling shell: PRF_REGBLOCK=0
# (default) compares the planner-off code, PRF_REGBLOCK=default runs with the switches unset (planner on); other
# LIBXSMM_*_GEMM_RB_* stay as set.
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
. "${HERE}/common.sh"
prf_need_base
OUT=${PRF_OUT:-$(mktemp -d)}
MODE=${PRF_REGBLOCK:-0}
unset LIBXSMM_X86_GEMM_REGBLOCK LIBXSMM_AARCH64_GEMM_REGBLOCK
if [ "${MODE}" != "default" ]; then export LIBXSMM_X86_GEMM_REGBLOCK=${MODE} LIBXSMM_AARCH64_GEMM_REGBLOCK=${MODE}; fi
echo "LIBXSMM_X86_GEMM_REGBLOCK=${LIBXSMM_X86_GEMM_REGBLOCK:-<unset>} LIBXSMM_AARCH64_GEMM_REGBLOCK=${LIBXSMM_AARCH64_GEMM_REGBLOCK:-<unset>}, output in ${OUT}"
mkdir -p "${OUT}"
for T in base:"${PRF_BASE}" new:"${PRF_ROOT}"; do
  NAME=${T%%:*}; DIR=${T#*:}
  cc -O1 -I"${DIR}/include" -I"${DIR}/src" "${HERE}/codegen_dump.c" -o "${OUT}/dump_${NAME}" $(prf_link "${DIR}")
  "${OUT}/dump_${NAME}" "$@" > "${OUT}/${NAME}.txt"
done
echo "kernels: $(wc -l < "${OUT}/new.txt")  errors(new): $(grep -vc 'err=0' "${OUT}/new.txt" || true)"
if diff -q "${OUT}/base.txt" "${OUT}/new.txt" > /dev/null; then
  echo "IDENTICAL"
else
  echo "DIFFERENT: $(diff "${OUT}/base.txt" "${OUT}/new.txt" | grep -c '^>') lines"
  diff "${OUT}/base.txt" "${OUT}/new.txt" | head -"${PRF_DIFF_LINES:-20}"
  exit 1
fi
