#!/usr/bin/env bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# Re-run the jobs of a CI run that failed only because GitHub never gave some
# of its jobs a runner (see .github/workflows/rerun-no-runner.yml).
#
# Usage: ci_rerun_no_runner.sh RUN_ID [--dry-run]
#
# When hosted runners are short, most often the macOS ones, GitHub cancels a
# queued job it could not place, with the annotation "The job was not acquired
# by Runner of type hosted even after multiple attempts", and the run fails
# though no test did. This script reads the run's latest attempt and re-runs
# its failed jobs when all of these hold:
#
#   1. The run's conclusion is `failure`.
#   2. Leaving out `ci-ok` and `prune-caches`, at least one job concluded with
#      something other than success, skipped or neutral.
#   3. Every such job never started: its conclusion is `cancelled`, none of
#      its steps ran (a step ran when its status is `in_progress` or its
#      conclusion is `success` or `failure`; a job that reached a runner always
#      has a "Set up job" step that ran), and one of its check-run annotations
#      says "not acquired by Runner". A job missing any of the three counts as
#      a real failure, and the run is left alone.
#   4. The run's attempt number is below 3, so a long outage gets at most two
#      automatic re-runs rather than a loop.
#
# `ci-ok` and `prune-caches` are left out of rule 2 because they only report
# on the other jobs, and "Re-run failed jobs" re-runs them anyway as
# dependents of the jobs it re-runs.
#
# It prints one line per job it examines and then its decision. Deciding not to
# re-run is not an error: the exit status is 0 unless a call fails.
#
# Needs GH_TOKEN with `actions: write` (read is enough for --dry-run), and REPO
# (owner/name).
set -euo pipefail

usage="usage: ci_rerun_no_runner.sh RUN_ID [--dry-run]"
run_id=""
dry_run=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    *)
      if [ -n "$run_id" ]; then
        echo "$usage" >&2
        exit 2
      fi
      run_id=$arg
      ;;
  esac
done
case "$run_id" in
  '' | *[!0-9]*)
    echo "$usage" >&2
    exit 2
    ;;
esac

max_attempt=3
ignored_jobs="ci-ok prune-caches"
marker="not acquired by Runner"

run=$(gh api "repos/$REPO/actions/runs/$run_id" \
  --jq '[(.conclusion // "none"), .run_attempt] | @tsv')
read -r conclusion attempt <<< "$run"
echo "run $run_id attempt $attempt: conclusion $conclusion"

if [ "$conclusion" != "failure" ]; then
  echo "decision: leave it (the run did not fail)"
  exit 0
fi

# One line per job: id, conclusion, the number of steps that ran, and name
# (last, since a name holds spaces).
jobs=$(gh api --paginate \
  "repos/$REPO/actions/runs/$run_id/attempts/$attempt/jobs?per_page=100" \
  --jq '.jobs[] | [
      .id,
      (.conclusion // "none"),
      ([.steps[]? | select(.status == "in_progress"
          or .conclusion == "success" or .conclusion == "failure")] | length),
      .name
    ] | @tsv')

bad=0
no_runner=0
while IFS=$'\t' read -r id job_conclusion steps_ran name; do
  [ -n "$id" ] || continue
  case " $ignored_jobs " in
    *" $name "*) continue ;;
  esac
  case "$job_conclusion" in
    success | skipped | neutral) continue ;;
  esac
  bad=$((bad + 1))
  if [ "$job_conclusion" != "cancelled" ]; then
    echo "  $name: $job_conclusion -> real failure"
    continue
  fi
  if [ "$steps_ran" -ne 0 ]; then
    echo "  $name: cancelled after $steps_ran step(s) ran -> real failure"
    continue
  fi
  # A job's id is also its check run's id. stdin is the job list this loop
  # reads, so keep gh away from it.
  annotations=$(gh api "repos/$REPO/check-runs/$id/annotations" \
    --jq '.[].message' < /dev/null)
  if grep -qF "$marker" <<< "$annotations"; then
    echo "  $name: cancelled, never got a runner"
    no_runner=$((no_runner + 1))
  else
    echo "  $name: cancelled before any step ran, no \"$marker\" annotation -> real failure"
  fi
done <<< "$jobs"

if [ "$bad" -eq 0 ]; then
  echo "decision: leave it (no job other than ci-ok and prune-caches failed)"
  exit 0
fi
if [ "$no_runner" -ne "$bad" ]; then
  echo "decision: leave it ($((bad - no_runner)) of $bad failed job(s) did not fail for want of a runner)"
  exit 0
fi
if [ "$attempt" -ge "$max_attempt" ]; then
  echo "decision: leave it (attempt $attempt; automatic re-runs stop at attempt $max_attempt)"
  exit 0
fi

if [ "$dry_run" -eq 1 ]; then
  echo "decision: re-run (dry run: would run gh run rerun $run_id --failed --repo $REPO)"
else
  echo "decision: re-run ($no_runner job(s) never got a runner)"
  gh run rerun "$run_id" --failed --repo "$REPO"
fi
