#!/usr/bin/env bash
# shellcheck disable=SC2012

HERE=$(cd "$(dirname "$0")" && pwd -P)
EXEC=${HERE}/../../scripts/tool_pexec.sh

# all TN shapes (incl. M beyond the heuristic's choice) take the inner-product kernel
export LIBXSMM_X86_GEMM_INNER_PRODUCT=1

cd "${HERE}" && { ls -1 ./kernel_test/{sgemm,dgemm}_tn_{eqld,gtld}.slurm \
    ./kernel_test/{bf16f32,f16f16f32f32}_flatgemm_tn_{eqld,gtld}.slurm; \
  printf "bash ./kernel_test/inner_product_tn.sh %s\n" F32 F64 BF16 F16 BF8 HF8 BF8:HF8 HF8:BF8; } | ${EXEC} -c 3- "$@"
RESULT=$?

rm -f tmp.??????????
exit ${RESULT}
