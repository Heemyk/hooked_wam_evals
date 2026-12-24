#!/bin/bash
# Build the sim's uv environment inside sim.sif and fetch the DROID scene assets.
#SBATCH --job-name=se-simenv
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
mkdir -p "$ENVS" "$UV_CACHE_DIR" "$ASSETS"
cd "$REPO"
apptainer exec "$IMAGES/sim.sif" uv sync --locked
if [ ! -e "$ASSETS/.complete" ]; then
  apptainer exec "$IMAGES/sim.sif" uv run --no-sync hf download owhan/DROID-sim-environments \
    --repo-type dataset --local-dir "$ASSETS"
  touch "$ASSETS/.complete"
fi
ln -sfn "$ASSETS" "$REPO/assets"
echo SIMENV OK
