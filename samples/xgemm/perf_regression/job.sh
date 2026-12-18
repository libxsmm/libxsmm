#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Usage: [sbatch -p <partition>] job.sh <bench|tiles|coldc>
# One machine (Slurm job or local), pinned to one P core and one E core on hybrid parts (else one core):
#   bench  bench.sh of PRF_SETS ("set:SP|DP" pairs, default small_mnk:SP small_mnk:DP mrem:SP square:SP largek:SP)
#          -> bench_<set>_<prec>_<P|E|X>.txt (base PRF_BASE vs this tree)
#   tiles  tile_sweep.sh SP and DP for PRF_ISA (default vl512 on AVX-512 machines, else avx2) -> tiles_<prec>_<core>.txt
#   coldc  cold_c.c (C from L3/memory) of the base and this tree, plus this tree with each env of PRF_COLDC_VARIANTS
#          (default: C prefetch modes 0 1 2), PRF_PRECS (F32), PRF_MBS (16 512) -> coldc_<prec>_<MB>_<variant>_<core>.txt
# Output: ${PRF_RESULTS:-<repo>/../perf_results}/<partition|host>/; trees must be built (README.md).
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J prf_job
set -e
HERE=$(cd "$(dirname "$0")" && pwd -P)
if [ ! -f "${HERE}/common.sh" ] && [ "${SLURM_JOB_ID}" ]; then # sbatch runs a copy of the script
  HERE=$(dirname "$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
fi
. "${HERE}/common.sh"
MODE=$1
OUT=$(prf_outdir "${PRF_RESULTS:-${PRF_ROOT}/../perf_results}")
mkdir -p "${OUT}"
CORES=$(prf_cores)
{ hostname; lscpu | grep -E 'Model name|^CPU\(s\)'; echo "cores: ${CORES}"; echo "base: ${PRF_BASE}"; echo "new: ${PRF_ROOT}"
  LIBXSMM_VERBOSE=1 "${PRF_ROOT}/samples/xgemm/gemm_kernel" F32 F32 F32 F32 8 8 8 8 8 8 1 1 0 0 0 0 0 0 0 nopf nobr 1 0 1 0 2>&1 \
    | grep -iE 'target|arch' | head -3; date; } > "${OUT}/info_${MODE}.txt"

case ${MODE} in
bench)
  prf_need_base
  for CC in ${CORES}; do
    TYPE=${CC%%:*}; CPU=${CC#*:}
    for S in ${PRF_SETS:-small_mnk:SP small_mnk:DP mrem:SP square:SP largek:SP}; do
      SET=${S%%:*}; PREC=${S#*:}
      PRF_NOMAKE=1 PRF_RAW="${OUT}/raw_${SET}_${PREC}_${TYPE}.txt" PRF_CPU=${CPU} PRF_REPS=${PRF_REPS:-5000} \
        "${HERE}/bench.sh" "${SET}" "${PREC}" > "${OUT}/bench_${SET}_${PREC}_${TYPE}.txt" 2>&1 || true
    done
  done
  ;;
tiles)
  if grep -q avx512f /proc/cpuinfo; then ISA=vl512; else ISA=avx2; fi
  for CC in ${CORES}; do
    TYPE=${CC%%:*}; CPU=${CC#*:}
    for PREC in SP DP; do
      PRF_NOMAKE=1 PRF_ISA=${PRF_ISA:-${ISA}} PRF_CPU=${CPU} "${HERE}/tile_sweep.sh" ${PREC} > "${OUT}/tiles_${PREC}_${TYPE}.txt" 2>&1 || true
    done
  done
  ;;
coldc)
  prf_need_base
  TMP=$(mktemp -d)
  cc -O2 -std=c99 -I"${PRF_BASE}/include" "${HERE}/cold_c.c" $(prf_link "${PRF_BASE}") -o "${TMP}/cold_base"
  cc -O2 -std=c99 -I"${PRF_ROOT}/include" "${HERE}/cold_c.c" $(prf_link "${PRF_ROOT}") -o "${TMP}/cold_new"
  VARIANTS=${PRF_COLDC_VARIANTS:-"LIBXSMM_X86_GEMM_RB_CPF=0 LIBXSMM_X86_GEMM_RB_CPF=1 LIBXSMM_X86_GEMM_RB_CPF=2"}
  I=0; for V in ${VARIANTS}; do echo "v${I}: ${V}" >> "${OUT}/info_${MODE}.txt"; I=$((I + 1)); done
  for CC in ${CORES}; do
    TYPE=${CC%%:*}; CPU=${CC#*:}
    for PREC in ${PRF_PRECS:-F32}; do
      for MB in ${PRF_MBS:-16 512}; do
        taskset -c "${CPU}" "${TMP}/cold_base" "${HERE}/shapes/coldc.txt" ${PREC} 1 ${MB} 5 > "${OUT}/coldc_${PREC}_${MB}_base_${TYPE}.txt"
        taskset -c "${CPU}" "${TMP}/cold_new" "${HERE}/shapes/coldc.txt" ${PREC} 1 ${MB} 5 > "${OUT}/coldc_${PREC}_${MB}_new_${TYPE}.txt"
        I=0
        for V in ${VARIANTS}; do
          env ${V} taskset -c "${CPU}" "${TMP}/cold_new" "${HERE}/shapes/coldc.txt" ${PREC} 1 ${MB} 5 > "${OUT}/coldc_${PREC}_${MB}_v${I}_${TYPE}.txt"
          I=$((I + 1))
        done
      done
    done
  done
  rm -rf "${TMP}"
  ;;
*)
  >&2 echo "Usage: $0 <bench|tiles|coldc>"
  exit 1
  ;;
esac
echo done > "${OUT}/DONE_${MODE}"
