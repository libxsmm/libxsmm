#!/usr/bin/env bash
# shellcheck disable=SC2012

HERE=$(cd "$(dirname "$0")" && pwd -P)
EXEC=${HERE}/../../scripts/tool_pexec.sh

cd "${HERE}" && ls -1 ./kernel_test/f16f16f16*.slurm ./kernel_test/f16f16f32*.slurm ./kernel_test/ace_k2_*f16f16f32*.slurm ./kernel_test/bf16*.slurm ./kernel_test/[su][su]i8*.slurm | grep -v spmm | ${EXEC} -c 3- "$@"
RESULT=$?

# deterministic regression: always run, not subject to sampling options (e.g., -n) given above;
# own log directory, a second executor clears failed.txt of the first one
printf '%s\n' "bash ./kernel_test/f16_split_store_act.sh" "bash ./kernel_test/gemm_numerics_ref.sh" | PEXEC_LD=${PEXEC_LD:+${PEXEC_LD}/f16_split_store} ${EXEC} -c 3-
RESULT_ACT=$?
if [ "0" = "${RESULT}" ]; then RESULT=${RESULT_ACT}; fi

rm -f tmp.??????????
exit ${RESULT}
