#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Summarizes the output of a failed tool_pexec.sh task.
# Usage: tool_pexec_digest.sh <logfile> [number-of-trailing-lines]
###############################################################################
LOGFILE=$1
NLINES=${2:-20}
NWORST=${PEXEC_NWORST:-5}

if [ ! -s "${LOGFILE}" ]; then exit 0; fi

# gemm_kernel (file input) prints "Command line:" followed by the case, and "max. error:" per case
WORST=$(awk '
  /^Command line:/ { if (0 < (getline line)) cmd = line; next }
  /^max\. error:/ { if ("" != cmd) { print $3 "\t" cmd; cmd = "" } }
' "${LOGFILE}" | sort -t"$(printf '\t')" -k1,1gr | head -n "${NWORST}")
if [ "${WORST}" ]; then
  echo "    largest errors:"
  echo "${WORST}" | awk -F'\t' '{ printf "      %s: %s\n", $1, $2 }'
fi

echo "    last ${NLINES} lines:"
grep -v '^[[:space:]]*$' "${LOGFILE}" | tail -n "${NLINES}" | sed 's/^/      /'
