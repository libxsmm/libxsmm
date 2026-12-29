#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Runs a command on the Apple Mac mini inside a per-run git worktree.
#   macmini.sh run <command...>  : run command (worktree created on demand)
#   macmini.sh cleanup           : remove this run's worktree
# Environment: MACMINI_RUNID, MACMINI_SHA (required); MACMINI_HOST,
#              MACMINI_PROXY (SOCKS5 host:port, empty for direct connection),
#              MACMINI_HTTP_PROXY (remote HTTP(S) proxy URL, empty for none),
#              MACMINI_REPO (remote clone used as object store), MACMINI_ROOT.
###############################################################################
set -o pipefail

HOST=${MACMINI_HOST:-buildkite@pcl-macminim1.sc.intel.com}
PROXY=${MACMINI_PROXY-}
HTTP_PROXY_URL=${MACMINI_HTTP_PROXY-http://proxy-us.intel.com:912}
REPO=${MACMINI_REPO:-libxsmm}
ROOT=${MACMINI_ROOT:-libxsmm-ci}

if [ ! "${MACMINI_RUNID}" ] || [ ! "${MACMINI_SHA}" ] || [ ! "$1" ]; then
  1>&2 echo "ERROR: MACMINI_RUNID, MACMINI_SHA, and an action (run|cleanup) are required!"
  exit 1
fi
ACTION=$1; shift

# executed remotely (bash -s); positional args: action repo root runid sha httpproxy cmd...
read -r -d '' REMOTE <<'EOF'
set -eo pipefail
ACTION=$1; REPO=$2; ROOT=$3; RUNID=$4; SHA=$5; HTTPPROXY=$6; shift 6
# non-login shell: Homebrew (GNU tools, recent Bash) is not on the PATH
export PATH=/opt/homebrew/bin:/usr/local/bin:${PATH}
if [ "${HTTPPROXY}" ]; then
  export http_proxy=${HTTPPROXY} https_proxy=${HTTPPROXY} HTTP_PROXY=${HTTPPROXY} HTTPS_PROXY=${HTTPPROXY}
  export no_proxy=localhost,127.0.0.1,.intel.com NO_PROXY=localhost,127.0.0.1,.intel.com
fi
cd "${HOME}"; mkdir -p "${ROOT}"
ROOT=$(cd "${ROOT}" && pwd -P); WT=${ROOT}/${RUNID}
# serializes all runs (small host); also guards the shared clone and worktrees
LOCK=${ROOT}/.run.lock
if command -v flock >/dev/null; then
  exec 9>"${LOCK}"
  if ! flock -n 9; then
    echo "Waiting for other CI runs on $(hostname)..."
    flock 9
  fi
elif command -v shlock >/dev/null; then # macOS: detects stale locks by PID
  if ! shlock -f "${LOCK}" -p $$; then
    echo "Waiting for other CI runs on $(hostname)..."
    until shlock -f "${LOCK}" -p $$; do sleep 10; done
  fi
  trap 'rm -f "${LOCK}"' EXIT
  trap 'exit 1' HUP INT TERM
else
  1>&2 echo "ERROR: flock or shlock is required on $(hostname)!"
  exit 1
fi
if [ "cleanup" = "${ACTION}" ]; then
  git -C "${REPO}" worktree remove --force "${WT}" 2>/dev/null || rm -rf "${WT}"
  # drop worktrees of runs that were cancelled before their cleanup job
  find "${ROOT}" -mindepth 1 -maxdepth 1 ! -name .run.lock -mtime +2 -exec rm -rf {} +
  if [ -d "${REPO}" ]; then git -C "${REPO}" worktree prune; fi
  exit 0
fi
if [ ! -d "${REPO}" ]; then
  git clone -q https://github.com/libxsmm/libxsmm.git "${REPO}"
fi
if [ ! -d "${WT}" ]; then
  git -C "${REPO}" worktree prune
  # prune first: stale refs (e.g., origin/release) block origin/release/* (D/F conflict)
  git -C "${REPO}" fetch --all --tags --force --prune -q
  # fork PR heads are not on any branch of the shared clone
  git -C "${REPO}" cat-file -e "${SHA}^{commit}" 2>/dev/null || git -C "${REPO}" fetch -q origin "${SHA}"
  git -C "${REPO}" worktree add --detach --force "${WT}" "${SHA}"
fi
cd "${WT}"
eval "$*"
EOF

ARGS=$(printf '%q ' "${ACTION}" "${REPO}" "${ROOT}" "${MACMINI_RUNID}" "${MACMINI_SHA}" "${HTTP_PROXY_URL}" "$@")
SSHOPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new)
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
