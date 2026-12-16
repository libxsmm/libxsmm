#!/usr/bin/env bash
# x86 register blocking with forced plans (split M strips); see kernel_test/regblock_splitm_nt.sh

HERE=$(cd "$(dirname "$0")" && pwd -P)

cd "${HERE}" && bash ./kernel_test/regblock_splitm_nt.sh "$@"
