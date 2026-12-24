#!/bin/bash
# Copy run outputs from netscratch (purged after 60 days) to lab storage (kept):
#   $RUNS/<name>/  ->  $RESULTS/runs/<name>/
#   kctl.sh submit archive                 # every folder under $RUNS
#   kctl.sh submit archive NAMES=a:b       # just these
# Incremental (rsync): rerun any time; only new or changed files are copied. Never deletes from the
# archive, so it keeps everything after netscratch purges its copy. Unfinished episodes
# (*.partial-*) are skipped. kctl.sh chains one of these after every sweep (afterany).
# Not copied: $DZ_LOGS (per-chunk activation records, hundreds of GB); archive derived probe
# datasets instead (scripts/probe_blocks.py writes them under $RUNS, so they are covered here).
#SBATCH --job-name=se-archive
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-04:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
mkdir -p "$RESULTS/runs"
if [ -n "${NAMES:-}" ]; then names=${NAMES//:/ }
else names=$(ls --color=never "$RUNS"); fi
for n in $names; do
  [ -d "$RUNS/$n" ] || { echo "skip $n (no $RUNS/$n)"; continue; }
  echo "== $n"
  rsync -rlt --exclude '*.partial-*' --stats "$RUNS/$n/" "$RESULTS/runs/$n/" \
    | grep -E "Number of regular files transferred|Total transferred file size|Total file size"
done
echo ARCHIVE OK
