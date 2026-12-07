#!/usr/bin/env bash
# Called only for a main push or its successful CI completion.
set -euo pipefail
sha=$(git rev-parse HEAD)
gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/commits/$sha/pulls" |
  jq -r --arg sha "$sha" --arg repo "$GITHUB_REPOSITORY" '
    any(.[][]; .merged_at and .merge_commit_sha == $sha and .base.ref == "main"
        and .head.repo.full_name == $repo and (.head.ref | startswith("release-plz-")))'
