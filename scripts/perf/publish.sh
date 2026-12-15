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
# hosts data/ and the dashboard (GitHub Pages).
# Usage: publish.sh perf-*.json
# Environment: PERF_REPO (push URL), PERF_REPO_BRANCH, PERF_DEPLOY_KEY (SSH key
#              with write access), PERF_PAGES_URL (dashboard link in the report).
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd -P)
PERF_REPO=${PERF_REPO:-git@github.com:libxsmm/libxsmm-perf.git}
PERF_REPO_BRANCH=${PERF_REPO_BRANCH:-main}
PERF_PAGES_URL=${PERF_PAGES_URL:-https://libxsmm.github.io/libxsmm-perf/}
PYTHON=$(command -v python3)
# history of all branches: aggregate.py adds the ancestry of records that lack it
export PERF_GIT_DIR=${PERF_GIT_DIR:-$(git -C "${HERE}" rev-parse --show-toplevel 2>/dev/null || true)}
WORKDIR=$(mktemp -d)
trap 'rm -rf "${WORKDIR}"' EXIT

RECORDS=()
for RECORD in "$@"; do
  if [ -f "${RECORD}" ]; then RECORDS+=("$(cd "$(dirname "${RECORD}")" && pwd -P)/$(basename "${RECORD}")"); fi
done
if [ "0" = "${#RECORDS[@]}" ]; then
  echo "publish: no perf records found"
  exit 0
fi
SHA=${GITHUB_SHA:-$("${PYTHON}" -c "import json,sys; print(json.load(open(sys.argv[1]))['sha'])" "${RECORDS[0]}")}

if [ "${PERF_DEPLOY_KEY}" ]; then
  (umask 077 && printf '%s\n' "${PERF_DEPLOY_KEY}" >"${WORKDIR}/key")
  export GIT_SSH_COMMAND="ssh -i ${WORKDIR}/key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
fi

REPO=${WORKDIR}/repo
git clone --quiet --depth 1 --branch "${PERF_REPO_BRANCH}" "${PERF_REPO}" "${REPO}"
for ATTEMPT in 1 2 3 4 5; do
  "${PYTHON}" "${HERE}/aggregate.py" --data "${REPO}/data" --ingest "${RECORDS[@]}"
  cp "${HERE}"/site/* "${REPO}/"
  touch "${REPO}/.nojekyll"
  git -C "${REPO}" add -A
  if git -C "${REPO}" diff --cached --quiet; then
    echo "publish: nothing to commit"
    break
  fi
  git -C "${REPO}" -c user.name="LIBXSMM CI" -c user.email="libxsmm@users.noreply.github.com" \
    commit --quiet -m "perf: ${SHA:0:12} ${GITHUB_REF_NAME:-local} (${#RECORDS[@]} records)"
  if git -C "${REPO}" push --quiet origin "HEAD:${PERF_REPO_BRANCH}"; then
    echo "publish: pushed ${#RECORDS[@]} records for ${SHA:0:12} (attempt ${ATTEMPT})"
    break
  fi
  # concurrent publisher won: start over from the remote state
  git -C "${REPO}" fetch --quiet --depth 1 origin "${PERF_REPO_BRANCH}"
  git -C "${REPO}" reset --quiet --hard FETCH_HEAD
  if [ "5" = "${ATTEMPT}" ]; then
    >&2 echo "publish: push failed"
    exit 1
  fi
done

REPORT=$("${PYTHON}" "${HERE}/aggregate.py" --data "${REPO}/data" --report "${SHA}" --dashboard "${PERF_PAGES_URL}")
echo "${REPORT}"
if [ "${GITHUB_STEP_SUMMARY}" ]; then
  echo "${REPORT}" >>"${GITHUB_STEP_SUMMARY}"
fi
if [[ ${REPORT} == *"regression(s)"* ]]; then
  echo "::warning title=Performance::$(head -n1 <<<"${REPORT}")"
fi
