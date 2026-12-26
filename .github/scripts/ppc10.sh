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
# Environment: PPC10_RUNID, PPC10_SHA (required); PPC10_HOST,
#              PPC10_PROXY (SOCKS5 host:port, empty for direct connection),
#              PPC10_REPO (remote clone used as object store), PPC10_ROOT.
###############################################################################
set -o pipefail

HOST=${PPC10_HOST:-140.211.11.137}
PROXY=${PPC10_PROXY-proxy-us.intel.com:1080}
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
ACTION=$1; REPO=$2; ROOT=$3; RUNID=$4; SHA=$5; shift 5
cd "${HOME}"; mkdir -p "${ROOT}"
ROOT=$(cd "${ROOT}" && pwd -P); WT=${ROOT}/${RUNID}
# serializes all runs (small host); also guards the shared clone and worktrees
exec 9>"${ROOT}/.run.lock"
if ! flock -n 9; then
  echo "Waiting for other CI runs on $(hostname)..."
  flock 9
fi
if [ "cleanup" = "${ACTION}" ]; then
  git -C "${REPO}" worktree remove --force "${WT}" 2>/dev/null || rm -rf "${WT}"
  # drop worktrees of runs that were cancelled before their cleanup job
  find "${ROOT}" -mindepth 1 -maxdepth 1 ! -name .run.lock -mtime +2 -exec rm -rf {} +
  git -C "${REPO}" worktree prune
  exit 0
fi
if [ ! -d "${WT}" ]; then
  git -C "${REPO}" worktree prune
  # prune first: stale refs (e.g., origin/release) block origin/release/* (D/F conflict)
  git -C "${REPO}" fetch --all --tags --force --prune -q
  git -C "${REPO}" worktree add --detach --force "${WT}" "${SHA}"
fi
cd "${WT}"
eval "$*"
EOF

ARGS=$(printf '%q ' "${ACTION}" "${REPO}" "${ROOT}" "${PPC10_RUNID}" "${PPC10_SHA}" "$@")
SSHOPTS=()
if [ "${PROXY}" ]; then
  # runners differ: nmap's ncat (also installed as nc) or OpenBSD nc
  if command -v ncat >/dev/null; then
    PROXYCMD="ncat --proxy ${PROXY} --proxy-type socks5 %h %p"
  elif nc -h 2>&1 | grep -q -- "--proxy-type"; then
    PROXYCMD="nc --proxy ${PROXY} --proxy-type socks5 %h %p"
  elif nc -h 2>&1 | grep -q "SOCKS"; then
    PROXYCMD="nc -X 5 -x ${PROXY} %h %p"
  else
    1>&2 echo "ERROR: SOCKS5 proxy ${PROXY} requires ncat or nc on $(hostname)!"
    exit 1
  fi
  SSHOPTS+=(-o "ProxyCommand=${PROXYCMD}")
fi
exec ssh "${SSHOPTS[@]}" "${HOST}" "bash -s -- ${ARGS}" <<<"${REMOTE}"
