---
name: commit
description: Use when committing (and, where allowed, pushing) changes in sim-evals. Stages only the intended files, keeps private and large files out, runs the quick checks, makes sure the experiment log records what the change touches, and writes a commit message in the repo's style. General Git practice is in the collaborative-code-development skill.
---

# Committing in sim-evals

## 1. Look before staging

```bash
git status --short && git branch --show-current && git diff --stat && git diff --cached --stat
```

- Never commit on `main`: work happens on the current feature branch (e.g. `kempner-isaac6`). If
  on `main`, stop and ask which branch to use.
- Read the diff of every file you will stage. Unrelated changes (someone else's edits, stray
  experiments) are left unstaged and mentioned to the user.

## 2. Stage by path, never `git add -A` / `git add .`

Never stage, even if asked casually (warn and ask first):
- `thesis.txt` (the user's private proposal; gitignored, keep it that way);
- secrets or credentials: `.env`, tokens, keys, `.claude/settings.local.json`, anything with a
  password, and the user's email address;
- data and outputs: `runs/`, `assets/`, `checkpoints/`, `dz_logs/`, `data/`, videos, `.npz`, large
  binaries (results live on the cluster and in `$RESULTS`, not in git);
- `.claude/worktrees/`.

```bash
git add <path> <path> ...
git diff --cached --name-only   # confirm the list is exactly what you meant
```

Quick secret scan of what is staged:

```bash
git diff --cached | grep -n -i -E "password|passwd|secret|token|api[_-]?key|BEGIN [A-Z ]*PRIVATE KEY|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}" || echo "no secrets matched"
```

Read every match: most are harmless (a variable named `token`, an email in a licence header), but a
personal email address, password or key must not be committed.


## 3. Quick checks (seconds, run locally)

- Every staged `.py` compiles: `python3 -m py_compile <files>`.
- If the change has a self-test or synthetic check (many analysis scripts do), run it on synthetic
  data in the scratchpad. Never run Isaac Sim or GPU code on the laptop.
- Shell scripts: `bash -n <file>`.
- TOML specs parse: `python3 -c "import tomllib,sys; [tomllib.load(open(f,'rb')) for f in sys.argv[1:]]" <files>`.
- Server changes (`server/dreamzero_instrumented.py`, `ChunkControl`, samplers, clamp modes): say in
  the message that the cluster regression check (`sweeps/check_controls.toml`, bit-exact) must be
  run or was run, with its job id.

## 4. Record what the change touches

If the change alters a metric, success rule, task geometry, sampler, server control or pairing,
`docs/experiment_log.md` must say which results it affects (the log's rule: a result is only as
good as the pipeline version that made it). New hypotheses or runs get an entry. Papers mentioned
anywhere get full citations (title, authors, arXiv id or venue). If the log needs an update, make
it part of the same commit.

## 5. Message

Match the repo's style (`git log --format=%s -10`):
- Summary line: what changed, as a semicolon-separated list of components when several, imperative,
  no trailing period, roughly under 100 characters if possible.
- Body (when not obvious): why; the bug and its symptom; what was tested (job ids, synthetic tests)
  and what is untested; which results need revisiting.
- End with the attribution trailer the session's system reminder specifies.

```bash
git commit -q -F - <<'EOF'
<summary line>

<body>

<trailer>
EOF
```

## 6. Push

Push only when the user has allowed it for this branch (they have for `kempner-isaac6`), with
`git push -q`; never force-push and never push `main`. After pushing, report the short hash. If the
cluster runs this code, `infra/kempner/kctl.sh sync` is a separate step that the user's workflow
decides on; it is not part of committing.
