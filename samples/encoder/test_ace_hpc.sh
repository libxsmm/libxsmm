#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Checks the encodings of the ACEv2 HPC outer products (TOP1PS/TOP1PD)
# emitted by encoder_x86 against XED.

HERE=$(cd "$(dirname "$0")" && pwd -P)
XED=${XED:-/swtools/sde/latest/xed64}

if [ ! -x "${XED}" ]; then
  >&2 echo "ERROR: XED not found (${XED})"
  exit 1
fi

cd "${HERE}" || exit 1
if [ ! -x ./encoder_x86 ]; then
  >&2 echo "ERROR: encoder_x86 not built"
  exit 1
fi
./encoder_x86 >/dev/null || exit 1

RESULT=0
check() {
  local FILE=$1 MNEMONIC=$2 FIRST=$3
  local DIS
  DIS=$(${XED} -64 -ir "${FILE}" 2>&1)
  if ! echo "${DIS}" | head -n1 | grep -q "${FIRST}"; then
    >&2 echo "FAILED: ${FILE} does not start with \"${FIRST}\""
    RESULT=1
  fi
  # every successfully decoded instruction must be the expected mnemonic
  if [ "0" != "$(echo "${DIS}" | grep "^XDIS" | grep -vc "${MNEMONIC}")" ]; then
    >&2 echo "FAILED: ${FILE} contains unexpected instructions"
    RESULT=1
  fi
  echo "${FILE}: $(echo "${DIS}" | grep -c "${MNEMONIC}") x ${MNEMONIC}"
}

check evex_reg_TOP1PS.bin top1ps "62F27C4848C0 .*top1ps tmm0, zmm0, zmm0"
check evex_reg_TOP1PD.bin top1pd "62F2FF4848C0 .*top1pd tmm0, zmm0+1, zmm0"

if [ "0" = "${RESULT}" ]; then echo "PASSED"; fi
exit ${RESULT}
