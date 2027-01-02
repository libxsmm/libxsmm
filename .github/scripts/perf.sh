#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Runs scripts/tool_perf.sh on all Slurm partitions in parallel (one exclusive
# node each) from a per-run clone on the shared file system; the records and
# logs are collected in perf-results/ of the current checkout.
# Environment: PERF_PARTITIONS (partition[:node] list; a fixed node keeps the
#              baseline comparable), PERF_WORKDIR (shared by login and compute nodes),
#              PERF_TIME (Slurm time limit in minutes; short limits help backfill),
#              PERF_SRUN_FLAGS, PERF_REF (commit/tag to measure with the suite of
#              the checkout; needs gemm_kernel's perf mode), PERF_LABEL (e.g., 2.1.0; kept forever).
###############################################################################
set -o pipefail

TARGETS=${PERF_PARTITIONS:-"arl rpl:pcl-adl01 cwf:pcl-srfap01 emr:pcl-sprh16 gnrap:pcl-gnrap01 zen5:pcl-zen4 gb300:pcl-gb300b"}
PARTITIONS=$(for T in ${TARGETS}; do echo "${T%%:*}"; done)
SRC=$(git rev-parse --show-toplevel)
TOOLSHA=$(git -C "${SRC}" rev-parse HEAD)
if ! SHA=$(git -C "${SRC}" rev-parse --verify --quiet "${PERF_REF:-HEAD}^{commit}" || \
           git -C "${SRC}" rev-parse --verify --quiet "origin/${PERF_REF}^{commit}"); then
  1>&2 echo "ERROR: cannot resolve ${PERF_REF}!"
  exit 1
fi
RUNID=${GITHUB_RUN_ID:-local}-${GITHUB_RUN_ATTEMPT:-0}
BASE=${PERF_WORKDIR:-${HOME}/libxsmm-perf-ci}
WORK=${BASE}/${RUNID}
OUT=${SRC}/perf-results
JOB=libxsmm-perf-${RUNID}

if ! command -v srun >/dev/null; then
  1>&2 echo "ERROR: srun not found on $(hostname)!"
  exit 1
fi
MARK=.libxsmm-perf-ci
# leftovers of cancelled runs: only run directories marked by this script (PERF_WORKDIR may be shared)
if [ -d "${BASE}" ]; then
  find "${BASE}" -mindepth 2 -maxdepth 2 -name "${MARK}" -type f -mtime +2 -printf '%h\0' \
  | xargs -0 -r rm -rf --
fi
mkdir -p "${WORK}" "${OUT}"
touch "${WORK}/${MARK}"
trap 'scancel --name="${JOB}" 2>/dev/null; rm -rf "${WORK}"' EXIT
trap 'exit 130' INT TERM

git clone --quiet --no-checkout "${SRC}" "${WORK}/repo"
# tool_perf.py records the merge base with main (upstream/main); other branches, e.g., a measured release branch
git -C "${WORK}/repo" fetch --quiet origin "+refs/remotes/origin/*:refs/remotes/upstream/*" || true
# scripts and suite of the checkout, also when measuring another ref
git -C "${WORK}/repo" worktree add --quiet --detach "${WORK}/tools" "${TOOLSHA}"
if [ "${PERF_REF}" ]; then
  BRANCH=${PERF_LABEL:-${PERF_REF}}
else
  BRANCH=${GITHUB_REF_NAME:-$(git -C "${SRC}" rev-parse --abbrev-ref HEAD)}
fi

declare -A PIDS
for T in ${TARGETS}; do
  P=${T%%:*}
  NODE=""
  if [[ ${T} == *:* ]]; then NODE=${T#*:}; fi
  git -C "${WORK}/repo" worktree add --quiet --detach "${WORK}/${P}" "${SHA}"
  # tool_perf.py pins its workers, hence no Slurm binding
  # shellcheck disable=SC2086
  srun --partition="${P}" ${NODE:+--nodelist="${NODE}"} --exclusive --nodes=1 --ntasks=1 --cpu-bind=none \
    --time="${PERF_TIME:-30}" --job-name="${JOB}" --chdir="${WORK}/${P}" ${PERF_SRUN_FLAGS} \
    env PERF_PARTITION="${P}" PERF_OUTPUT="${WORK}/${P}/perf-${P}.json" PERF_MAIN_REF=upstream/main \
    PERF_ROOT="${WORK}/${P}" PERF_BRANCH="${BRANCH}" PERF_LABEL="${PERF_LABEL}" \
    "${WORK}/tools/scripts/tool_perf.sh" >"${OUT}/${P}.log" 2>&1 &
  PIDS[${P}]=$!
done

MISSING=0
for P in ${PARTITIONS}; do
  wait "${PIDS[${P}]}"
  RESULT=$?
  echo "::group::${P} (exit ${RESULT})"
  cat "${OUT}/${P}.log"
  echo "::endgroup::"
  if [ -f "${WORK}/${P}/perf-${P}.json" ]; then
    cp "${WORK}/${P}/perf-${P}.json" "${OUT}/"
  else
    echo "::warning title=Performance::no results from partition ${P}"
    MISSING=$((MISSING+1))
  fi
done

NPARTS=$(wc -w <<<"${PARTITIONS}")
echo "perf: results from $((NPARTS-MISSING)) of ${NPARTS} partitions"
if [ "${MISSING}" = "${NPARTS}" ]; then exit 1; fi
