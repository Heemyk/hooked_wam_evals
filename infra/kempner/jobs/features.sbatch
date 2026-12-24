#!/bin/bash
# Recompute features.json + summary for a sweep from its recorded steps (CPU only), e.g. after
# changing sim_evals.features or the placement rule:  kctl.sh submit features NAME=e1e3-closed-loop
#SBATCH --job-name=se-features
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
: "${NAME:?pass NAME=<sweep name>}"
cd "$REPO"
apptainer exec "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/aggregate_sweep.py \
  "$RUNS/$NAME" --recompute
