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
#              PPC10_PROXY (SOCKS5 host:port, empty for direct connection),
#              PPC10_REPO (remote clone used as object store), PPC10_ROOT.
###############################################################################
set -o pipefail

HOST=${PPC10_HOST:-140.211.11.137}
PROXY=${PPC10_PROXY-proxy-us.intel.com:1080}
RETRY=${PPC10_RETRY:-10}
REPO=${PPC10_REPO:-libxsmm}
ROOT=${PPC10_ROOT:-libxsmm-ci}

if [ ! "${PPC10_RUNID}" ] || [ ! "${PPC10_SHA}" ] || [ ! "$1" ]; then
  1>&2 echo "ERROR: PPC10_RUNID, PPC10_SHA, and an action (run|cleanup) are required!"
  exit 1
fi
ACTION=$1; shift
# shared by the automatic retries of this invocation, new for every job (re-)run
INVID=$(date +%s%N)-$$-${RANDOM}

# executed remotely (bash -s); positional args: invid action repo root runid sha cmd...
read -r -d '' REMOTE <<'EOF'
set -eo pipefail
INVID=$1; ACTION=$2; REPO=$3; ROOT=$4; RUNID=$5; SHA=$6; shift 6
cd "${HOME}"; mkdir -p "${ROOT}"
ROOT=$(cd "${ROOT}" && pwd -P); WT=${ROOT}/${RUNID}; STATE=${WT}.state
# serializes all runs (small host); also guards the shared clone and worktrees,
# incl. against a test surviving its cancelled job (no tty, hence no SIGHUP)
exec 9>"${ROOT}/.run.lock"
# bounded wait (1d) keeps orphaned waiters from outliving the tombstone (swept after 3d)
if ! flock -n 9; then
  echo "Waiting for other CI runs on $(hostname)..."
  if ! flock -w 86400 9; then 1>&2 echo "ERROR: timed out waiting for other CI runs!"; exit 1; fi
fi
if [ "cleanup" = "${ACTION}" ]; then
  git -C "${REPO}" worktree remove --force "${WT}" 2>/dev/null || rm -rf "${WT}"
  rm -rf "${STATE}"
  # drop worktrees of runs that were cancelled before their cleanup job
  find "${ROOT}" -mindepth 1 -maxdepth 1 ! -name .run.lock -mtime +2 -exec rm -rf {} +
  # tombstone: a retry still queued on the lock must not recreate and rerun
  touch "${WT}.done"
  git -C "${REPO}" worktree prune
  exit 0
fi
if [ -e "${WT}.done" ]; then
  1>&2 echo "ERROR: run ${RUNID} was already cleaned up; not rerun!"
  exit 1
fi
# an earlier attempt of this invocation started the command: never run it twice
if [ -e "${STATE}/${INVID}" ]; then
  1>&2 echo "ERROR: command already started by an earlier attempt (connection lost, killed, or exit 255); not rerun!"
  exit 1
fi
mkdir -p "${STATE}"
# setup may be cut short by a dropped connection: redo unless it completed
if [ ! -e "${STATE}/ok" ] || [ ! -d "${WT}" ]; then
  rm -rf "${WT}" "${STATE}/ok"
  git -C "${REPO}" worktree prune
  git -C "${REPO}" fetch --all --tags --force -q
  git -C "${REPO}" worktree add --detach --force "${WT}" "${SHA}"
  touch "${STATE}/ok"
fi
cd "${WT}"
touch "${STATE}/${INVID}"
eval "$*"
EOF

ARGS=$(printf '%q ' "${INVID}" "${ACTION}" "${REPO}" "${ROOT}" "${PPC10_RUNID}" "${PPC10_SHA}" "$@")
SSHOPTS=(-o ConnectTimeout=30 -o ServerAliveInterval=60 -o ServerAliveCountMax=10)
if [ "${PROXY}" ]; then
  # runners differ: nmap's ncat (also installed as nc) or OpenBSD nc
  if command -v ncat >/dev/null; then
    PROXYCMD="ncat --proxy ${PROXY} --proxy-type socks5 %h %p"
  elif nc -h 2>&1 | grep -q -- "--proxy-type"; then
    PROXYCMD="nc --proxy ${PROXY} --proxy-type socks5 %h %p"
  elif nc -h 2>&1 | grep -q "SOCKS"; then
    PROXYCMD="nc -X 5 -x ${PROXY} %h %p"
  else
    # not retried: ssh would report a missing ProxyCommand as 255
    1>&2 echo "ERROR: SOCKS5 proxy ${PROXY} requires ncat or nc on $(hostname)!"
    exit 1
  fi
  SSHOPTS+=(-o "ProxyCommand=${PROXYCMD}")
fi
for ATTEMPT in $(seq 1 "${RETRY}"); do
  ssh "${SSHOPTS[@]}" "${HOST}" "bash -s -- ${ARGS}" <<<"${REMOTE}"
  RESULT=$?
  # 255: ssh failed or remote 255; a retry is safe as the host refuses to rerun a started command
  if [ "255" != "${RESULT}" ]; then exit ${RESULT}; fi
  if [ "${ATTEMPT}" -lt "${RETRY}" ]; then
    1>&2 echo "WARNING: ssh ${HOST} failed (attempt ${ATTEMPT}/${RETRY}), retrying in 15s..."
    sleep 15
  fi
done
1>&2 echo "ERROR: ssh ${HOST} failed after ${RETRY} attempts!"
exit 255
