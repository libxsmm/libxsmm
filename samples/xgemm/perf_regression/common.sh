#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Sourced by the perf_regression scripts (after setting HERE): repository root, baseline tree, core selection, linking.

PRF_ROOT=$(cd "${HERE}/../../.." && pwd -P)
# baseline tree (e.g., origin/main), built like this tree; required by the base-vs-new tools
PRF_BASE=${PRF_BASE:-}

prf_need_base() {
  if [ -z "${PRF_BASE}" ] || [ ! -d "${PRF_BASE}/include" ]; then
    >&2 echo "ERROR: set PRF_BASE to a built baseline tree (see README.md)"
    exit 1
  fi
  PRF_BASE=$(cd "${PRF_BASE}" && pwd -P)
}

# libxsmm link flags of a tree: static library if built, else the shared one (rpath)
prf_link() {
  if [ -f "$1/lib/libxsmm.a" ]; then
    echo "$1/lib/libxsmm.a -lpthread -lm -ldl -lrt"
  else
    echo "-L$1/lib -Wl,-rpath,$1/lib -lxsmm -lpthread -lm -ldl -lrt"
  fi
}

# "TYPE:CPU" per core type: first P core (P) and first E core (E) of a hybrid part (CPUID leaf 0x1A),
# else X:${PRF_CPU:-2}; never CPU 0 (interrupts)
prf_cores() {
  local TMP C T PCORE="" ECORE=""
  TMP=$(mktemp -d)
  printf '#include <stdio.h>\n#include <cpuid.h>\nint main(void) { unsigned int a, b, c, d;\n  __cpuid_count(0x1a, 0, a, b, c, d); printf("%%x\\n", a >> 24); return 0; }\n' > "${TMP}/t.c"
  if cc -O "${TMP}/t.c" -o "${TMP}/t" 2>/dev/null; then
    for C in $(seq 1 $(($(nproc) - 1))); do
      T=$(taskset -c "${C}" "${TMP}/t")
      if [ "${T}" = "40" ] && [ -z "${PCORE}" ]; then PCORE=${C}; fi
      if [ "${T}" = "20" ] && [ -z "${ECORE}" ]; then ECORE=${C}; fi
    done
  fi
  rm -rf "${TMP}"
  if [ "${PCORE}" ] || [ "${ECORE}" ]; then
    echo ${PCORE:+P:${PCORE}} ${ECORE:+E:${ECORE}}
  else
    echo "X:${PRF_CPU:-2}"
  fi
}

# up to $1 CPUs with an L2 cache of their own (no SMT sibling, no shared L2 module), not the L2 of CPU 0
prf_l2_cpus() {
  lscpu -p=CPU,CACHE | grep -v '^#' | awk -F'[,:]' 'NR == 1 { skip = $4 } $4 != skip && !($4 in seen) { seen[$4] = 1; print $1 }' | head -n "$1"
}

# result directory per machine: <dir>/<Slurm partition or host name>
prf_outdir() {
  echo "$1/${SLURM_JOB_PARTITION:-$(hostname -s)}"
}
