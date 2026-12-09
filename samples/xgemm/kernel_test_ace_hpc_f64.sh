#!/usr/bin/env bash
# shellcheck disable=SC2012

HERE=$(cd "$(dirname "$0")" && pwd -P)
EXEC=${HERE}/../../scripts/tool_pexec.sh

"${HERE}/kernel_test_ace_hpc_check.sh" F64 || exit 1

cd "${HERE}" && ls -1 ./kernel_test/dgemm_{nn,nt,tn,tt}_{eqld,gtld}.slurm | ${EXEC} -c 3- "$@"
RESULT=$?

rm -f tmp.??????????
exit ${RESULT}
