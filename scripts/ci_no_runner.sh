# shellcheck shell=bash
# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0
#
# How the CI scripts read a run's jobs and recognize a job that GitHub never
# gave a runner. ci_ok.sh and ci_rerun_no_runner.sh source this file, so the
# rule has one definition. It is not run on its own.
#
# When hosted runners are short, most often the macOS ones, GitHub cancels a
# queued job it could not place, with the annotation "The job was not acquired
# by Runner of type hosted even after multiple attempts". A job never got a
# runner when all three of these hold:
#
#   1. Its conclusion is `cancelled`.
#   2. None of its steps ran. A step ran when its status is `in_progress` or
#      its conclusion is `success` or `failure`; a job that reached a runner
#      always has a "Set up job" step that ran.
#   3. One of its check-run annotations says "not acquired by Runner". A
#      queued job that is cancelled with its run meets the first two and has a
#      different annotation.
#
# Needs GH_TOKEN with `actions: read` and `checks: read`, and REPO
# (owner/name).

# Jobs that only report on the other jobs or clean up after them.
ignored_jobs="ci-ok prune-caches"
marker="not acquired by Runner"

is_ignored_job() {
  case " $ignored_jobs " in
    *" $1 "*) return 0 ;;
  esac
  return 1
}

# read_run_jobs RUN_ID ATTEMPT: print one line per job of the attempt, its
# fields separated by tabs: id, conclusion ("none" while it has none), the
# number of steps that ran, its `runs-on` labels joined by commas, and its name
# (last, since a name holds spaces). No field is empty, since `read` would
# merge the tabs around it.
read_run_jobs() {
  gh api --paginate \
    "repos/$REPO/actions/runs/$1/attempts/$2/jobs?per_page=100" \
    --jq '.jobs[] | [
        .id,
        (.conclusion // "none"),
        ([.steps[]? | select(.status == "in_progress"
            or .conclusion == "success" or .conclusion == "failure")] | length),
        ((.labels // []) | join(",") | if . == "" then "none" else . end),
        .name
      ] | @tsv'
}

# classify_job ID CONCLUSION STEPS_RAN: classify a job that did not succeed.
# Sets `verdict` to `no_runner`, `no_annotation` (the first two conditions
# hold, the third does not) or `other`, and `reason` to a description. Exits
# the script with status 1 if the annotations cannot be read.
classify_job() {
  local annotations
  verdict=other
  reason=$2
  [ "$2" = "cancelled" ] || return 0
  if [ "$3" -ne 0 ]; then
    reason="cancelled after $3 step(s) ran"
    return 0
  fi
  # A job's id is also its check run's id. stdin may be the job list the
  # caller reads, so keep gh away from it.
  if ! annotations=$(gh api "repos/$REPO/check-runs/$1/annotations" \
    --jq '.[].message' < /dev/null); then
    echo "could not read the annotations of job $1" >&2
    exit 1
  fi
  if grep -qF "$marker" <<< "$annotations"; then
    verdict=no_runner
    reason="cancelled, never got a runner"
  else
    verdict=no_annotation
    reason="cancelled before any step ran, no \"$marker\" annotation"
  fi
}
