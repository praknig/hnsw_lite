#!/usr/bin/env bash
# Runs a job again if GitHub never found a machine for it ("The job was not acquired by
# Runner"), which happens to macOS jobs when ARM Macs run short. Used by
# rerun-unstarted.yml after every run of CI and Wheels.
#
# Nothing is run again if any job really failed or was stopped (that needs a person),
# after MAX_ATTEMPTS attempts, or if the branch has a newer run (running the old one
# again would cancel it).
#
# Usage: rerun_unstarted.sh <run id>        needs gh, GH_TOKEN and GITHUB_REPOSITORY
#        DRY_RUN=1 rerun_unstarted.sh <run id> [attempt]   only says what it would do
set -euo pipefail
run="$1"
api="repos/$GITHUB_REPOSITORY/actions"
IFS=$'\t' read -r attempt workflow branch event < <(
    gh api "$api/runs/$run" --jq '[.run_attempt, .workflow_id, .head_branch, .event] | @tsv')
[ -n "${DRY_RUN:-}" ] && attempt="${2:-$attempt}"
if [ "$attempt" -ge "${MAX_ATTEMPTS:-4}" ]; then
    echo "Attempt $attempt was the last one: re-run the job by hand when there are machines."
    exit 0
fi

# "CI passed" only sums up the others, and runs again with them.
bad=$(gh api --paginate "$api/runs/$run/attempts/$attempt/jobs?per_page=100" \
    --jq '.jobs[] | select(.name != "CI passed" and .conclusion != "success" and .conclusion != "skipped" and .conclusion != "neutral")
          | [.id, .name] | @tsv')
if [ -z "$bad" ]; then
    echo "Nothing to run again."
    exit 0
fi
ids=()
while IFS=$'\t' read -r id name; do
    # A job cancelled by a newer push has no machine either: only this message tells them apart.
    if gh api "repos/$GITHUB_REPOSITORY/check-runs/$id/annotations" --jq '.[].message' | grep -q "was not acquired by Runner"; then
        echo "Never started, for want of a machine: $name"
        ids+=("$id")
    else
        echo "Failed or was stopped, so nothing is run again: $name"
        exit 0
    fi
done <<< "$bad"

newest=$(gh api -X GET "$api/workflows/$workflow/runs" -f branch="$branch" -f event="$event" -F per_page=1 --jq '.workflow_runs[0].id')
if [ "$newest" != "$run" ]; then
    echo "The branch has a newer run ($newest): not run again."
    exit 0
fi

if [ "${#ids[@]}" -eq 1 ]; then path="$api/jobs/${ids[0]}/rerun"; else path="$api/runs/$run/rerun-failed-jobs"; fi
echo "Running again, attempt $((attempt + 1)): $path"
[ -n "${DRY_RUN:-}" ] || gh api -X POST "$path" --silent
