#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Verifies that FP32/FP64 GEMMs (all transpose variants) are JIT-ed using the
# ACEv2 HPC outer products (TOP1PS/TOP1PD) instead of AVX-512 FMAs.
# Usage: kernel_test_ace_hpc_check.sh F32|F64

HERE=$(cd "$(dirname "$0")" && pwd -P)
XED=${XED:-/swtools/sde/latest/xed64}
PREC=${1:-F32}

if [ "F64" = "${PREC}" ]; then
  MNEMONIC=top1pd
else
  MNEMONIC=top1ps
fi
if [ ! -x "${XED}" ]; then
  >&2 echo "ERROR: XED not found (${XED})"
  exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "${TMPDIR}"' EXIT
cd "${TMPDIR}" || exit 1

RESULT=0
for TRA in 0 1; do
  for TRB in 0 1; do
    M=37; N=19; K=13
    if [ "0" = "${TRA}" ]; then LDA=${M}; else LDA=${K}; fi
    if [ "0" = "${TRB}" ]; then LDB=${K}; else LDB=${N}; fi
    rm -f ./*.mxm
    # shellcheck disable=SC2086
    LIBXSMM_VERBOSE=-1 LIBXSMM_DISABLE_GEMM_REFERENCE_FALLBACK=1 ${BIN_INSTR_TOOL} "${HERE}/gemm_kernel" \
      ${PREC} ${PREC} ${PREC} ${PREC} ${M} ${N} ${K} ${LDA} ${LDB} ${M} 1 1 0 0 ${TRA} ${TRB} 0 0 0 nopf nobr 1 0 1 0 >/dev/null 2>&1
    MXM=$(ls ./*.mxm 2>/dev/null | head -n1)
    if [ -z "${MXM}" ]; then
      >&2 echo "FAILED: ${PREC} TA=${TRA} TB=${TRB} no kernel dumped"
      RESULT=1; continue
    fi
    DIS=$(${XED} -64 -ir "${MXM}" 2>/dev/null)
    NACE=$(echo "${DIS}" | grep -ci "${MNEMONIC}")
    NFMA=$(echo "${DIS}" | grep -ciE "vf(n)?m(add|sub)")
    echo "${PREC} TA=${TRA} TB=${TRB}: ${NACE} x ${MNEMONIC}, ${NFMA} x FMA (${MXM})"
    if [ "0" = "${NACE}" ] || [ "0" != "${NFMA}" ]; then
      >&2 echo "FAILED: ${PREC} TA=${TRA} TB=${TRB} is not using ${MNEMONIC}"
      RESULT=1
    fi
  done
done

exit ${RESULT}
