#!/usr/bin/env bash
# Laptop-side control for sim-evals on the Kempner AI cluster. Every command goes through the SSH
# master connection (`ssh -fN kempner` in a terminal first: password + 2FA, lasts 12 h).
#
#   infra/kempner/kctl.sh check                    # is the master connection up?
#   infra/kempner/kctl.sh sync                     # rsync this repo to $REPO on lab storage
#   infra/kempner/kctl.sh submit <job> [K=V ...] [-- <sbatch args>]
#                                                  # sbatch infra/kempner/jobs/<job>.sbatch
#   infra/kempner/kctl.sh status                   # your queue + jobs of the last 24 h
#   infra/kempner/kctl.sh log <jobid> [lines]      # tail of the job's stdout/stderr
#   infra/kempner/kctl.sh cancel <jobid>...        # scancel (asks first)
#   infra/kempner/kctl.sh pull <remote path under $SCR or $LAB> <local dir>
#   (submit sweep also queues jobs/archive.sbatch for that sweep, to copy it to $RESULTS on lab storage)
#
# K=V pairs are exported into the job (e.g. IMAGES_TO_BUILD=sim). Extra sbatch args after `--`
# override the script's #SBATCH lines (e.g. -- --dependency=afterok:123 --time=0-00:30:00).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
HOST=${KEMPNER_HOST:-kempner}
# Remote paths: read from env.sh so there is a single source of truth.
REPO_REMOTE=$(sed -n 's/^export LAB=//p' "$HERE/env.sh")/sim-evals

remote() { ssh -o BatchMode=yes "$HOST" "source $REPO_REMOTE/infra/kempner/env.sh && $*"; }

need_master() {
  ssh -O check "$HOST" 2>/dev/null || {
    echo "No SSH master connection. In a terminal run:  ssh -fN $HOST   (password + 2FA)" >&2; exit 2; }
}

cmd=${1:-}; shift || true
case $cmd in
  check) need_master; ssh "$HOST" hostname ;;
  sync)
    need_master
    ssh "$HOST" "mkdir -p $REPO_REMOTE"
    # the cluster copy has no .git: record which commit (and whether uncommitted edits) it is
    printf '{"sha": "%s", "dirty": %s, "synced": "%s"}\n' "$(git -C "$ROOT" rev-parse HEAD)" \
      "$([ -n "$(git -C "$ROOT" status --porcelain)" ] && echo true || echo false)" "$(date -u +%FT%TZ)" \
      > "$ROOT/.sync_info.json"
    rsync -az --delete \
      --exclude .venv --exclude assets --exclude runs --exclude dz_logs --exclude checkpoints \
      --exclude __pycache__ --exclude thesis.txt --exclude .git --exclude infra/.sim_box \
      --exclude .claude/worktrees --exclude .claude/settings.local.json --exclude .worktrees \
      --exclude '*.mp4' \
      "$ROOT/" "$HOST:$REPO_REMOTE/"
    remote 'ln -sfn "$ASSETS" "$REPO/assets"; echo "synced to $REPO"' ;;
  submit)
    need_master
    job=${1:?usage: submit <job> [K=V ...] [-- sbatch args]}; shift
    exports="ALL"; extra=()
    while [ $# -gt 0 ]; do
      case $1 in --) shift; extra=("$@"); break ;; *=*) exports+=",$1" ;; *) echo "bad arg $1" >&2; exit 2 ;; esac
      shift
    done
    [ -f "$HERE/jobs/$job.sbatch" ] || { echo "no infra/kempner/jobs/$job.sbatch" >&2; exit 2; }
    # array tasks log as NAME-JOBID_TASK.out, matching squeue's JOBID_TASK ids
    out='%x-%j.out'; [[ " ${extra[*]:-} " == *--array* ]] && out='%x-%A_%a.out'
    id=$(remote "mkdir -p \"\$LOGS\" && cd \"\$REPO\" && sbatch --parsable --account=\"\$KEMPNER_ACCOUNT\" \
      --output=\"\$LOGS/$out\" --export=$exports ${extra[*]:-} infra/kempner/jobs/$job.sbatch")
    echo "$id"
    # Every sweep is copied to lab storage when it ends (netscratch purges after 60 days).
    # Reported on stderr so `id=$(kctl.sh submit sweep ...)` still captures only the sweep's id.
    spec=$(tr ',' '\n' <<< "$exports" | sed -n 's/^SPEC=//p')
    if [ "$job" = sweep ] && [ -n "$spec" ] && [ -f "$ROOT/$spec" ]; then
      name=$(sed -n 's/^name *= *"\(.*\)"/\1/p' "$ROOT/$spec" | head -1)
      if [ -n "$name" ]; then
        if aid=$(remote "cd \"\$REPO\" && sbatch --parsable --account=\"\$KEMPNER_ACCOUNT\" \
            --output=\"\$LOGS/%x-%j.out\" --export=ALL,NAMES=$name --dependency=afterany:${id%%;*} \
            infra/kempner/jobs/archive.sbatch"); then echo "archive of $name after $id: job $aid" >&2
        else echo "warning: archive job for $name not queued (run: kctl.sh submit archive NAMES=$name)" >&2; fi
      fi
    fi ;;
  status)
    need_master
    remote 'squeue --me -o "%.10i %.14j %.13P %.8T %.10M %.10l %.4D %.12b %R"; echo;
            sacct -X -S now-24hours -o JobID,JobName%14,Partition%13,State%11,Elapsed,AllocTRES%40,ExitCode' ;;
  log)
    need_master
    id=${1:?usage: log <jobid> [lines]}; n=${2:-40}
    remote "f=\$(ls \"\$LOGS\"/*-$id.out 2>/dev/null | head -1); [ -n \"\$f\" ] && { echo \"== \$f\"; tail -n $n \"\$f\"; } || echo 'no log yet'" ;;
  cancel)
    need_master
    [ $# -gt 0 ] || { echo "usage: cancel <jobid>..." >&2; exit 2; }
    read -r -p "scancel $*? [y/N] " ok; [ "$ok" = y ] && remote "scancel $*" ;;
  pull)
    need_master
    src=${1:?usage: pull <remote path> <local dir>}; dst=${2:?}
    mkdir -p "$dst"; rsync -az "$HOST:$src" "$dst/" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
