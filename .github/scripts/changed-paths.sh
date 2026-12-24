#!/usr/bin/env bash
# Decide which CI jobs a pull request needs, from the files it changes.
#
# Usage: changed-paths.sh NAME=INCLUDE_REGEX[@@EXCLUDE_REGEX] ...   (PCRE, matched against repo-relative paths)
# Writes NAME=true|false to $GITHUB_OUTPUT. A file counts for NAME when it matches INCLUDE and not EXCLUDE.
# Everything is true when the event is not a pull request (workflow_dispatch, push to main), when a workflow or
# this script changed, or when the diff cannot be computed. Only the base commit's trees are fetched (no blobs),
# so this costs a few hundred KB instead of a checkout.
set -euo pipefail

out="${GITHUB_OUTPUT:-/dev/stdout}"
all_true() {
  for spec in "$@"; do echo "${spec%%=*}=true" >>"$out"; done
  exit 0
}

[ "${GITHUB_EVENT_NAME:-}" = "pull_request" ] || all_true "$@"
[ -n "${BASE_SHA:-}" ] || all_true "$@"

if ! git fetch --quiet --no-tags --depth=1 --filter=blob:none origin "$BASE_SHA" ||
  ! files="$(git diff --name-only --no-renames "$BASE_SHA" HEAD)"; then
  echo "::warning::could not diff against $BASE_SHA; running every job"
  all_true "$@"
fi

echo "changed files: $(printf '%s\n' "$files" | grep -c . || true)"
if printf '%s\n' "$files" | grep -qE '^\.github/(workflows|scripts)/'; then
  echo "workflow or CI script changed; running every job"
  all_true "$@"
fi

for spec in "$@"; do
  name="${spec%%=*}"
  rule="${spec#*=}"
  include="${rule%%@@*}"
  exclude=""
  [ "$include" = "$rule" ] || exclude="${rule#*@@}"
  if printf '%s\n' "$files" | grep -P "$include" | { [ -n "$exclude" ] && grep -vP "$exclude" || cat; } | grep -q .; then
    echo "$name=true" >>"$out"
  else
    echo "$name=false" >>"$out"
  fi
done
