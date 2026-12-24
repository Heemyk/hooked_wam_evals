#!/bin/bash
# Run an analysis script over a run directory on the cluster, where the server records live (CPU only):
#   kctl.sh submit analyze SCRIPT=analyze_inversion NAME=e6-inversion
#   kctl.sh submit analyze SCRIPT=analyze_swap NAME=x18-donor-swap
# Writes the script's summary.md / summary.json into $RUNS/$NAME (archived with the run).
#SBATCH --job-name=se-analyze
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
: "${SCRIPT:?pass SCRIPT=<scripts/ name without .py>}" "${NAME:?pass NAME=<run name under \$RUNS>}"
cd "$REPO"
apptainer exec "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python" "scripts/$SCRIPT.py" "$RUNS/$NAME"
echo "ANALYZE OK $SCRIPT $NAME"
