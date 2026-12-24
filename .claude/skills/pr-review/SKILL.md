---
name: pr-review
description: Use to review a branch, pull request or commit range of sim-evals before merging (e.g. kempner-isaac6 into main). Builds the change summary, runs the quick checks, gets a verified bug review from the code-reviewer subagent, checks the science-facing side (experiment log, regression check, which results the change touches), and returns a merge verdict. Works without the GitHub CLI.
argument-hint: "[branch | PR number | base..head]"
---

# PR review for sim-evals

Target: `$ARGUMENTS` (default: the current branch against `main`).

## 1. Resolve the range

- Branch: `base=$(git merge-base main <branch>)`, `head=<branch>`.
- PR number: if `gh` is installed, `gh pr view <n> --json baseRefName,headRefName,title,body` and
  `gh pr diff <n>`; otherwise ask for the branch name (gh is not installed on this laptop).
- `A..B`: use as given.

Fetch first if the branch may be stale: `git fetch -q origin`. Then:

```bash
git log --format='%h %ad %s' --date=short $base..$head
git diff --stat $base...$head
```

A very large range (dozens of commits): review in slices by area (server, sim/tasks/features,
sweep/results, scripts, infra, docs) rather than one pass.

## 2. Quick checks (local, seconds)

- Compile/parse every changed file that still exists (deleted files are skipped):
  ```bash
  for f in $(git diff --name-only $base...$head); do [ -f "$f" ] || continue; case "$f" in
    *.py) python3 -m py_compile "$f" ;; *.sh|*.sbatch) bash -n "$f" ;;
    *.toml) python3 -c "import tomllib,sys; tomllib.load(open(sys.argv[1],'rb'))" "$f" ;;
  esac || echo "FAIL $f"; done
  ```
- Nothing private or large in the range:
  `git diff --name-only $base...$head | grep -E "thesis.txt|\.env|settings.local.json|^runs/|^assets/|\.npz$|\.mp4$|checkpoints/"`
  and the secret grep from the commit skill over `git diff $base...$head`.

## 3. Bug review

Launch the **code-reviewer** subagent with the range (invoking this skill counts as asking for
it). For a large range, one reviewer per area slice, at most 3 at once. Pass the base and head
revisions and the area to focus on. Do not repeat its work; verify any finding you will report as
important by reading the code yourself.

## 4. Science-facing checks (do these yourself)

- **Pipeline changes vs results.** For each change to a metric, success rule, task geometry,
  sampler, server control, pairing or spec structure: is there an entry in `docs/experiment_log.md`
  saying which existing results it affects, and are those marked current / superseded / needs
  rerun correctly?
- **Regression check.** Server or control changes need a passing bit-exact regression check
  (`sweeps/check_controls.toml`) at or after the change; find its job id in the log or commit
  messages, or flag it as missing.
- **Tested vs untested.** Commit messages and the log should say what ran on GPU and what is
  untested. Flag code that results depend on but that has never run.
- **Citations.** Papers mentioned in docs, comments or messages carry full citations.

## 5. Verdict

```
## PR review: <range> (<n> commits, <files> files)
Summary: <3-5 lines: what the change does>
Verdict: MERGE / MERGE AFTER FIXES / DO NOT MERGE
Blocking: <numbered findings with file:line, failure scenario, fix>
Non-blocking: <nits, pre-existing bugs>
Results affected: <which logged results need rerun or a note>
Not checked: <e.g. needs GPU run or regression check>
```

Do not merge, push, or post anything yourself; merging is the user's decision. If they ask for
fixes, make them as normal commits (see the commit skill) after the review.
