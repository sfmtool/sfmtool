#!/usr/bin/env bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# Decide whether a CI run passed, for the `ci-ok` job of
# .github/workflows/ci.yml, whose comment says why it reads the job list.
#
# Usage: ci_ok.sh RUN_ID ATTEMPT EVENT
#
# Reads every job of the run attempt, matrix legs included, leaving out `ci-ok`
# and `prune-caches`. It exits 0 when each one succeeded or was skipped, and 1
# otherwise, or when a call to the API fails.
#
# When EVENT is `pull_request`, a macOS job that GitHub never gave a runner
# (ci_no_runner.sh holds the rule) is accepted too, and a warning names it, so
# a reader of the pull request sees that its tests did not run. A macOS job is
# one whose `runs-on` label starts with `macos-`. The label decides where the
# job runs, so renaming a job cannot make a job of another platform count as
# macOS, as it could if the job's name were tested. On any other event such a
# job fails the run.
#
# The API can lag behind the jobs. So while it lists no jobs, or the only jobs
# that did not succeed are ones it may not show in full yet, the list is read
# up to 7 times, 10 s apart. Those jobs are ones with no conclusion, and on a
# pull request a macOS job that was cancelled before any step ran and has no
# annotation saying that it never got a runner.
#
# Needs GH_TOKEN with `actions: read` and `checks: read`, and REPO
# (owner/name).
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "usage: ci_ok.sh RUN_ID ATTEMPT EVENT" >&2
  exit 2
fi
run_id=$1
attempt=$2
event=$3

# shellcheck source=scripts/ci_no_runner.sh
. "$(dirname "${BASH_SOURCE[0]}")/ci_no_runner.sh"

tries=7
for ((try = 1; try <= tries; try++)); do
  jobs=$(read_run_jobs "$run_id" "$attempt")
  failed=""
  unsettled=""
  accepted=""
  # The list holds at least the ci-ok job that runs this script.
  if [ -z "$jobs" ]; then
    unsettled="  (the API lists no jobs)"$'\n'
  fi
  while IFS=$'\t' read -r id conclusion steps_ran labels name; do
    [ -n "$id" ] || continue
    if is_ignored_job "$name"; then
      continue
    fi
    case "$conclusion" in
      success | skipped) continue ;;
      none)
        unsettled+="  $name: not finished"$'\n'
        continue
        ;;
    esac
    classify_job "$id" "$conclusion" "$steps_ran"
    may_accept=0
    if [ "$event" = "pull_request" ]; then
      case ",$labels" in
        *,macos-*) may_accept=1 ;;
      esac
    fi
    case "$may_accept $verdict" in
      "1 no_runner") accepted+="${accepted:+, }$name" ;;
      "1 no_annotation") unsettled+="  $name: $reason"$'\n' ;;
      *) failed+="  $name: $reason"$'\n' ;;
    esac
  done <<< "$jobs"

  if [ -n "$failed" ]; then
    echo "These jobs did not succeed:"
    printf '%s' "$failed"
    exit 1
  fi
  if [ -z "$unsettled" ]; then
    if [ -n "$accepted" ]; then
      echo "::warning title=macOS tests did not run::GitHub never gave these macOS jobs a runner, so their tests did not run for this pull request: $accepted. CI on main runs them after the merge."
    fi
    echo "CI passed"
    exit 0
  fi
  if [ "$try" -lt "$tries" ]; then
    echo "The API may not show these jobs in full yet; reading the list again in 10 s:"
    printf '%s' "$unsettled"
    sleep 10
  fi
done
echo "These jobs had still not succeeded after $(((tries - 1) * 10)) s:"
printf '%s' "$unsettled"
exit 1
