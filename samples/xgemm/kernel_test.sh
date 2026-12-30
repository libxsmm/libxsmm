#!/usr/bin/env bash
# shellcheck disable=SC2012

HERE=$(cd "$(dirname "$0")" && pwd -P)
EXEC=${HERE}/../../scripts/tool_pexec.sh

cd "${HERE}" && ls -1 ./kernel_test/*.slurm | ${EXEC} -c 3- "$@"
RESULT=$?

# deterministic regressions: always run, not subject to sampling options (e.g., -n) given above;
# own log directory, a second executor clears failed.txt of the first one
printf '%s\n' "bash ./kernel_test/regblock_splitm_nt.sh" "bash ./kernel_test/f16_split_store_act.sh" "bash ./kernel_test/gemm_numerics_ref.sh" | PEXEC_LD=${PEXEC_LD:+${PEXEC_LD}/regblock_splitm} ${EXEC} -c 3-
RESULT_SPLITM=$?
if [ "0" = "${RESULT}" ]; then RESULT=${RESULT_SPLITM}; fi

rm -f tmp.??????????
exit ${RESULT}
