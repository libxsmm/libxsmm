#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Strided BRGEMM sweep (br_sweep.c) of two builds of libxsmm (make STATIC=0): F32/F64 (or BRS_PRECS), NN, beta=1, minimal LDs,
# count 16 (M*N*K <= BRS_SMALL) or 8; base and new run interleaved in one process per core, results validated exactly.
# Linux (x86, AArch64) and macOS (no pinning).
# Usage: [sbatch -p <partition>] br_sweep.sh <base tree> <new tree> <result dir>
#   Full cube M x N x K = 1..BRS_MMAX x 1..100 x 1..100 (resumable per M; VNNI types step K by the pack), or only the
#   shapes listed in BRS_SHAPES_<prec> ("M N K" lines, e.g., from plan_diff.sh; only listed precisions run).
# Env: BRS_PRECS (precisions with BRS_SHAPES_<prec>, else "F32 F64"; also BF16 U8I8 I8 F16 F16V, see br_sweep.c),
#      BRS_WORKERS (cores, one per L2, default 8; macOS: performance cores), BRS_MMAX (100), BRS_TARGET_US (500),
#      BRS_ROUNDS (5), BRS_SMALL, BRS_LIBXSMM_TARGET (LIBXSMM_TARGET of both builds, e.g., avx512_vl256),
#      BRS_ENV ("VAR=value ..." for both builds, e.g., LIBXSMM_AARCH64_USE_BFDOT=1),
#      BRS_CPUS (CPUs of the workers, e.g., "0 1 6 7 8 9 10 11" where lscpu reports no cache IDs).
# Output: <result dir>/<partition|host>/<prec>/M<m>.txt (cube) or L<worker>.txt (lists), info.txt, summary.txt.
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J prf_brsweep
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
if [ ! -f "${HERE}/common.sh" ] && [ "${SLURM_JOB_ID}" ]; then # sbatch runs a copy of the script
  HERE=$(dirname "$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
fi
. "${HERE}/common.sh"
if [ "3" != "$#" ]; then
  >&2 echo "Usage: $0 <base tree> <new tree> <result dir>"
  exit 1
fi
BASE=$(cd "$1" && pwd -P); NEW=$(cd "$2" && pwd -P)
OUT=$(prf_outdir "$(mkdir -p "$3" && cd "$3" && pwd -P)")
MMAX=${BRS_MMAX:-100}; PRECS=${BRS_PRECS}
if [ -z "${PRECS}" ]; then # precisions with a shape list, else F32 F64
  for X in F32 F64 BF16 U8I8 I8 F16 F16V; do L=BRS_SHAPES_${X}; if [ "${!L}" ]; then PRECS="${PRECS:+${PRECS} }${X}"; fi; done
  PRECS=${PRECS:-F32 F64}
fi
export BRS_TARGET_US=${BRS_TARGET_US:-500} BRS_ROUNDS=${BRS_ROUNDS:-5}
mkdir -p "${OUT}/bin"
for X in ${PRECS}; do mkdir -p "${OUT}/${X}"; done
unset $(env | grep -o '^LIBXSMM_[A-Za-z0-9_]*') || true
export LIBXSMM_VERBOSE=0
if [ "${BRS_LIBXSMM_TARGET}" ]; then export LIBXSMM_TARGET=${BRS_LIBXSMM_TARGET}; fi
for V in ${BRS_ENV}; do export "${V?}"; done
LIBS=""
for T in base:"${BASE}" new:"${NEW}"; do
  if [ -e "${T#*:}/lib/libxsmm.so" ]; then
    LIBS="${LIBS} ${T#*:}/lib/libxsmm.so"
  elif [ -e "${T#*:}/lib/libxsmm.dylib" ]; then # macOS: distinct install names, else dyld loads one image twice
    cp -f "${T#*:}/lib/libxsmm.dylib" "${OUT}/bin/libxsmm_${T%%:*}.dylib"
    install_name_tool -id "${OUT}/bin/libxsmm_${T%%:*}.dylib" "${OUT}/bin/libxsmm_${T%%:*}.dylib" 2>/dev/null
    codesign -f -s - "${OUT}/bin/libxsmm_${T%%:*}.dylib" 2>/dev/null || true
    LIBS="${LIBS} ${OUT}/bin/libxsmm_${T%%:*}.dylib"
  else
    >&2 echo "ERROR: ${T#*:}/lib/libxsmm.so missing (make STATIC=0)"; exit 1
  fi
done

for X in ${PRECS}; do
  ${CC:-cc} -O2 -DBRS_${X} -I"${NEW}/include" "${HERE}/br_sweep.c" -ldl -lm -o "${OUT}/bin/br_sweep_${X}"
done

if [ "Darwin" = "$(uname)" ]; then
  # no thread pinning: as many workers as performance cores (the scheduler keeps busy threads there)
  WORKERS=${BRS_WORKERS:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)}
  CPUS=$(seq 1 "${WORKERS}")
  PIN() { shift; "$@"; }
  CPUINFO="$(sysctl -n machdep.cpu.brand_string) workers ${WORKERS} (unpinned)"
else
  WORKERS=${BRS_WORKERS:-8}
  CPUS=${BRS_CPUS:-$(prf_l2_cpus "${WORKERS}")}
  if [ -z "${CPUS}" ]; then >&2 echo "ERROR: no CPUs from lscpu cache IDs, set BRS_CPUS"; exit 1; fi
  PIN() { local C=$1; shift; taskset -c "${C}" "$@"; }
  CPUINFO="$(lscpu | grep -E 'Model name|^CPU\(s\)' | tr -s ' ' | tr '\n' ' ') cpus: $(echo ${CPUS})"
fi
{ hostname; echo "${CPUINFO}"
  for T in base:"${BASE}" new:"${NEW}"; do # COMMIT file: trees copied with git archive
    echo "${T%%:*}: ${T#*:} $(git -C "${T#*:}" rev-parse HEAD 2>/dev/null || cat "${T#*:}/COMMIT" 2>/dev/null)"; done
  echo "BRS_TARGET_US=${BRS_TARGET_US} BRS_ROUNDS=${BRS_ROUNDS} LIBXSMM_TARGET=${LIBXSMM_TARGET:-auto} PRECS=${PRECS} MMAX=${MMAX} BRS_ENV=${BRS_ENV}"
  for X in ${PRECS}; do L=BRS_SHAPES_${X}; if [ "${!L}" ]; then echo "shapes: ${X} ${!L}"; fi; done; date; } > "${OUT}/info.txt"
NW=$(wc -w <<< "${CPUS}")
LISTS=""
for X in ${PRECS}; do L=BRS_SHAPES_${X}; LISTS=${LISTS}${!L}; done

if [ "${LISTS}" ]; then
  worker() { # $1: worker index, $2: CPU; every NW-th listed shape
    local X L
    for X in ${PRECS}; do
      L=BRS_SHAPES_${X}; L=${!L}
      if [ "${L}" ]; then
        awk -v w="$1" -v nw="${NW}" 'NF >= 3 && (NR - 1) % nw == w { print $1, $2, $3 }' "${L}" \
          | PIN "$2" "${OUT}/bin/br_sweep_${X}" ${LIBS} - > "${OUT}/${X}/L$1.txt" 2> "${OUT}/${X}/L$1.err" || true
      fi
    done
  }
else
  TASKS=""
  for M in $(seq "${MMAX}" -1 1); do for X in ${PRECS}; do TASKS="${TASKS} ${X}:${M}"; done; done
  worker() { # $1: worker index, $2: CPU; every NW-th (precision, M) task, skipping finished ones
    local I=0 T X M F
    for T in ${TASKS}; do
      if [ "$((I % NW))" = "$1" ]; then
        X=${T%%:*}; M=${T#*:}; F=${OUT}/${X}/M${M}.txt
        if ! tail -n 1 "${F}" 2>/dev/null | grep -q DONE; then
          PIN "$2" "${OUT}/bin/br_sweep_${X}" ${LIBS} "${M}" > "${F}.tmp" 2> "${F}.err" || true
          mv "${F}.tmp" "${F}"
        fi
      fi
      I=$((I + 1))
    done
  }
fi
W=0
for CPU in ${CPUS}; do worker "${W}" "${CPU}" & W=$((W + 1)); done
wait
date >> "${OUT}/info.txt"
python3 "${HERE}/report.py" summary "${OUT}" > "${OUT}/summary.txt" 2>&1 || true
echo done > "${OUT}/DONE"
