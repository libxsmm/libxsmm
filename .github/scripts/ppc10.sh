#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Runs a command on the PPC10 host inside a per-run git worktree.
#   ppc10.sh run <command...>  : run command (worktree created on demand)
#   ppc10.sh cleanup           : remove this run's worktree
# Environment: PPC10_RUNID, PPC10_SHA (required); PPC10_HOST, PPC10_RETRY,
#              PPC10_REPO (remote clone used as object store), PPC10_ROOT.
###############################################################################
set -o pipefail

HOST=${PPC10_HOST:-ppc10}
RETRY=${PPC10_RETRY:-10}
REPO=${PPC10_REPO:-libxsmm}
ROOT=${PPC10_ROOT:-libxsmm-ci}

if [ ! "${PPC10_RUNID}" ] || [ ! "${PPC10_SHA}" ] || [ ! "$1" ]; then
  1>&2 echo "ERROR: PPC10_RUNID, PPC10_SHA, and an action (run|cleanup) are required!"
  exit 1
fi
ACTION=$1; shift

# executed remotely (bash -s); positional args: action repo root runid sha cmd...
read -r -d '' REMOTE <<'EOF'
set -eo pipefail
# the caller treats 255 as an ssh failure (and retries)
trap '[ "255" != "$?" ] || exit 1' EXIT
ACTION=$1; REPO=$2; ROOT=$3; RUNID=$4; SHA=$5; shift 5
cd "${HOME}"; mkdir -p "${ROOT}"
ROOT=$(cd "${ROOT}" && pwd -P); WT=${ROOT}/${RUNID}
# serializes all runs (small host); also guards the shared clone and worktrees,
# incl. against a test surviving its cancelled job (no tty, hence no SIGHUP)
exec 9>"${ROOT}/.run.lock"
if ! flock -n 9; then echo "Waiting for other CI runs on $(hostname)..."; flock 9; fi
if [ "cleanup" = "${ACTION}" ]; then
  git -C "${REPO}" worktree remove --force "${WT}" 2>/dev/null || rm -rf "${WT}"
  # drop worktrees of runs that were cancelled before their cleanup job
  find "${ROOT}" -mindepth 1 -maxdepth 1 -type d -mtime +2 -exec rm -rf {} +
  git -C "${REPO}" worktree prune
  exit 0
fi
if [ ! -d "${WT}" ]; then
  git -C "${REPO}" worktree prune
  git -C "${REPO}" fetch --all --tags --force -q
  git -C "${REPO}" worktree add --detach --force "${WT}" "${SHA}"
fi
cd "${WT}"
eval "$*"
EOF

ARGS=$(printf '%q ' "${ACTION}" "${REPO}" "${ROOT}" "${PPC10_RUNID}" "${PPC10_SHA}" "$@")
DELAY=15
for ATTEMPT in $(seq 1 "${RETRY}"); do
  ssh -o ConnectTimeout=30 -o ServerAliveInterval=60 -o ServerAliveCountMax=10 \
    "${HOST}" "bash -s -- ${ARGS}" <<<"${REMOTE}"
  RESULT=$?
  # 255: ssh itself failed (DNS, connect, dropped link); anything else is the remote result
  if [ "255" != "${RESULT}" ]; then exit ${RESULT}; fi
  if [ "${ATTEMPT}" -lt "${RETRY}" ]; then
    1>&2 echo "WARNING: ssh ${HOST} failed (attempt ${ATTEMPT}/${RETRY}), retrying in ${DELAY}s..."
    sleep ${DELAY}; DELAY=$((DELAY<240?2*DELAY:240))
  fi
done
1>&2 echo "ERROR: ssh ${HOST} failed after ${RETRY} attempts!"
exit 255
