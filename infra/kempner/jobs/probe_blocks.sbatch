#!/bin/bash
# E5a stage 0: block/step probe map from pooled activations already recorded (CPU only).
#   kctl.sh submit probe_blocks SWEEPS=e1-strength:x8-e4-closed-loop OUT=e5a-stage0
#SBATCH --job-name=se-probe
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=0-06:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
: "${SWEEPS:?pass SWEEPS=a:b}" "${OUT:?pass OUT=<name under RUNS>}"
cd "$REPO"
PY=(apptainer exec "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python")
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
[ -f "$RUNS/$OUT/dataset.npz" ] || "${PY[@]}" scripts/probe_blocks.py extract --sweeps ${SWEEPS//:/ } \
  --out "$RUNS/$OUT" --runs "$RUNS" --workers "$SLURM_CPUS_PER_TASK" --every "${EVERY:-3}"
# placed is re-read from the cells' current features.json, so a changed success rule needs no re-extract
"${PY[@]}" scripts/probe_blocks.py fit --out "$RUNS/$OUT" --relabel-runs "$RUNS"
