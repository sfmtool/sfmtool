#!/usr/bin/env bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# Re-run the jobs of a CI run that failed only because GitHub never gave some
# of its jobs a runner (see .github/workflows/rerun-no-runner.yml).
#
# Usage: ci_rerun_no_runner.sh RUN_ID [--dry-run]
#
# Such a run fails though no test did. This script reads the run's latest
# attempt and re-runs its failed jobs when all of these hold:
#
#   1. The run's conclusion is `failure`.
#   2. Leaving out `ci-ok` and `prune-caches`, at least one job concluded with
#      something other than success, skipped or neutral.
#   3. Every such job never got a runner, by the rule in ci_no_runner.sh. Any
#      other job counts as a real failure, and the run is left alone.
#   4. `ci-ok` did not pass. It passes on a pull request whose only
#      unsuccessful jobs are macOS ones that never got a runner (ci_ok.sh), and
#      GitHub still concludes that run as `failure`. A re-run would run `ci-ok`
#      again and leave the pull request waiting on macOS runners.
#   5. The run's attempt number is below 3, so a long outage gets at most two
#      automatic re-runs rather than a loop.
#
# `ci-ok` and `prune-caches` are left out of rule 2 because they only report
# on the other jobs, and "Re-run failed jobs" re-runs them anyway as
# dependents of the jobs it re-runs.
#
# It prints one line per job it examines and then its decision. Deciding not to
# re-run is not an error: the exit status is 0 unless a call fails.
#
# Needs GH_TOKEN with `actions: write` (read is enough for --dry-run) and
# `checks: read`, and REPO (owner/name).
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

# shellcheck source=scripts/ci_no_runner.sh
. "$(dirname "${BASH_SOURCE[0]}")/ci_no_runner.sh"

max_attempt=3

run=$(gh api "repos/$REPO/actions/runs/$run_id" \
  --jq '[(.conclusion // "none"), .run_attempt] | @tsv')
read -r conclusion attempt <<< "$run"
echo "run $run_id attempt $attempt: conclusion $conclusion"

if [ "$conclusion" != "failure" ]; then
  echo "decision: leave it (the run did not fail)"
  exit 0
fi

jobs=$(read_run_jobs "$run_id" "$attempt")

bad=0
no_runner=0
ci_ok=none
while IFS=$'\t' read -r id job_conclusion steps_ran _ name; do
  [ -n "$id" ] || continue
  if [ "$name" = "ci-ok" ]; then
    ci_ok=$job_conclusion
  fi
  if is_ignored_job "$name"; then
    continue
  fi
  case "$job_conclusion" in
    success | skipped | neutral) continue ;;
  esac
  bad=$((bad + 1))
  classify_job "$id" "$job_conclusion" "$steps_ran"
  if [ "$verdict" = "no_runner" ]; then
    echo "  $name: $reason"
    no_runner=$((no_runner + 1))
  else
    echo "  $name: $reason -> real failure"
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
if [ "$ci_ok" = "success" ]; then
  echo "decision: leave it (ci-ok passed without these jobs)"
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
