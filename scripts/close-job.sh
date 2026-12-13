#!/usr/bin/env bash
# Check the main checkout after a merge. Leave cleanup to the branch owner.
set -euo pipefail

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

cd "$(git rev-parse --show-toplevel)"
[[ $(git branch --show-current) == main ]] || fail "Run this check from main."
changes=$(git status --porcelain)
[[ -z $changes ]] || fail "Uncommitted changes on main:
$changes"

heads=$(git ls-remote --heads origin)
remote_main=$(awk '$2 == "refs/heads/main" {print $1}' <<< "$heads")
[[ $(git rev-parse HEAD) == "$remote_main" ]] || fail "Local main differs from origin/main."

worktrees=$(git worktree list --porcelain)
if [[ $(grep -c '^worktree ' <<< "$worktrees") -gt 1 ]]; then
    git worktree list
    fail "Extra worktrees found. Check with their owners before removing them."
fi

merged=$(git for-each-ref --merged=HEAD --format='%(refname)' refs/heads)
leftovers=$(awk '$0 != "refs/heads/main"' <<< "$merged")
while read -r sha ref; do
    [[ $ref != refs/heads/main ]] || continue
    if git cat-file -e "$sha" 2>/dev/null && git merge-base --is-ancestor "$sha" HEAD; then
        leftovers+="${leftovers:+ }origin/${ref#refs/heads/}"
    fi
done <<< "$heads"
[[ -z $leftovers ]] || fail "Merged branches still present: $leftovers"

echo "Clean checkout. Local main matches origin/main. No extra worktrees or merged branches."
