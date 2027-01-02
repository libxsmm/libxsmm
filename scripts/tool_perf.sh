#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Performance-regression suite; cases in scripts/tool_perf.txt, see scripts/perf/README.md.
# Usage: scripts/tool_perf.sh [tool_perf.py options], or under CI:
#        .github/scripts/perf.sh (CI: all Slurm partitions in parallel)
# PERF_ROOT: tree to build and measure (default: this tree), e.g., a release
#            branch (its gemm_kernel needs the perf mode) measured with this suite.
# shellcheck disable=SC2086
HERE=$(cd "$(dirname "$0")" && pwd -P)
TOOLS=$(cd "${HERE}/.." && pwd -P)
ROOT=$(cd "${PERF_ROOT:-${TOOLS}}" && pwd -P)
PYTHON=$(command -v python3)
if [ ! "${PYTHON}" ]; then
  >&2 echo "ERROR: python3 is required!"
  exit 1
fi
if [ ! "${MAKEJ}" ]; then
  MAKEJ="-j $(nproc 2>/dev/null || echo 4)"
fi

make -C "${ROOT}" ${MAKEJ} >/dev/null || exit $?
for TARGET in "samples/xgemm gemm_kernel gemm_kernel_fused" "samples/xgemm_sparse spmm_kernel" \
              "samples/eltwise eltwise_unary_reduce eltwise_unary_gather_scatter" \
              "samples/equation equation_layernorm equation_softmax" \
              "samples/utilities/dispatch dispatch";
do
  read -ra ARGS <<<"${TARGET}"
  make -C "${ROOT}/${ARGS[0]}" ${MAKEJ} "${ARGS[@]:1}" >/dev/null || exit $?
done
if ! "${ROOT}/samples/xgemm/gemm_kernel" perf </dev/null >/dev/null 2>&1; then
  >&2 echo "ERROR: ${ROOT}/samples/xgemm/gemm_kernel has no perf mode (see scripts/perf/README.md)!"
  exit 1
fi

PERF_ROOT=${ROOT} "${PYTHON}" "${HERE}/tool_perf.py" "$@"
