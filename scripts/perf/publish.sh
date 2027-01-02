#!/usr/bin/env bash
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
# Publish perf records (scripts/tool_perf.py) to the results repository, which
# hosts data/ and the dashboard (GitHub Pages). The repository keeps a single
# commit (history is replaced on every publish): its size is the size of data/.
# Usage: publish.sh perf-*.json
# Environment: PERF_REPO (push URL), PERF_REPO_BRANCH, PERF_DEPLOY_KEY (SSH key
#              with write access), PERF_PAGES_URL (dashboard link in the report),
#              PERF_RESET=1 (drop all published results first).
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd -P)
PERF_REPO=${PERF_REPO:-git@github.com:libxsmm/libxsmm-perf.git}
PERF_REPO_BRANCH=${PERF_REPO_BRANCH:-main}
PERF_PAGES_URL=${PERF_PAGES_URL:-https://libxsmm.github.io/libxsmm-perf/}
PYTHON=$(command -v python3)
WORKDIR=$(mktemp -d)
trap 'rm -rf "${WORKDIR}"' EXIT

RECORDS=()
for RECORD in "$@"; do
  if [ -f "${RECORD}" ]; then RECORDS+=("$(cd "$(dirname "${RECORD}")" && pwd -P)/$(basename "${RECORD}")"); fi
done
if [ "0" = "${#RECORDS[@]}" ] && [ "1" != "${PERF_RESET}" ]; then
  echo "publish: no perf records found"
  exit 0
fi
SHA=${GITHUB_SHA:-}
if [ "${RECORDS[0]}" ]; then
  SHA=$("${PYTHON}" -c "import json,sys; print(json.load(open(sys.argv[1]))['sha'])" "${RECORDS[0]}")
fi

if [ "${PERF_DEPLOY_KEY}" ]; then
  (umask 077 && printf '%s\n' "${PERF_DEPLOY_KEY}" >"${WORKDIR}/key")
  export GIT_SSH_COMMAND="ssh -i ${WORKDIR}/key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
fi

REPO=${WORKDIR}/repo
git clone --quiet --depth 1 --branch "${PERF_REPO_BRANCH}" "${PERF_REPO}" "${REPO}"
for ATTEMPT in 1 2 3 4 5; do
  OLD=$(git -C "${REPO}" rev-parse HEAD)
  if [ "1" = "${PERF_RESET}" ]; then
    git -C "${REPO}" rm -r -q --ignore-unmatch data
    rm -rf "${REPO}/data"
  fi
  # older layouts (schema 2: data/raw, data/agg) are not carried over
  rm -rf "${REPO}/data/raw" "${REPO}/data/agg"
  mkdir -p "${REPO}/data"
  "${PYTHON}" "${HERE}/aggregate.py" --data "${REPO}/data" --ingest "${RECORDS[@]}" \
    ${SHA:+--report "${SHA}"} --dashboard "${PERF_PAGES_URL}" >"${WORKDIR}/report.md"
  cp "${HERE}"/site/* "${REPO}/"
  touch "${REPO}/.nojekyll"
  git -C "${REPO}" add -A
  # single commit without parent: force-push only over the state this run started from
  TREE=$(git -C "${REPO}" write-tree)
  NEW=$(git -C "${REPO}" -c user.name="LIBXSMM CI" -c user.email="libxsmm@users.noreply.github.com" \
    commit-tree "${TREE}" -m "perf: ${SHA:0:12} ${GITHUB_REF_NAME:-local} (${#RECORDS[@]} records)")
  if git -C "${REPO}" push --quiet --force-with-lease="${PERF_REPO_BRANCH}:${OLD}" origin "${NEW}:refs/heads/${PERF_REPO_BRANCH}"; then
    echo "publish: pushed ${#RECORDS[@]} records for ${SHA:0:12} (attempt ${ATTEMPT})"
    break
  fi
  # concurrent publisher won: start over from the remote state
  git -C "${REPO}" fetch --quiet --depth 1 origin "${PERF_REPO_BRANCH}"
  git -C "${REPO}" reset --quiet --hard FETCH_HEAD
  git -C "${REPO}" clean --quiet -ffdx
  if [ "5" = "${ATTEMPT}" ]; then
    >&2 echo "publish: push failed"
    exit 1
  fi
done

sed -n '/^aggregate:/p' "${WORKDIR}/report.md"
REPORT=$(sed '/^aggregate:/d' "${WORKDIR}/report.md")
echo "${REPORT}"
if [ "${GITHUB_STEP_SUMMARY}" ]; then
  echo "${REPORT}" >>"${GITHUB_STEP_SUMMARY}"
fi
if [[ ${REPORT} == *"regression(s)"* ]]; then
  echo "::warning title=Performance::$(head -n1 <<<"${REPORT}")"
fi
