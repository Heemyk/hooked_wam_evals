#!/bin/bash
# Feasibility: driver, Vulkan inside sim.sif, then the 30-step Isaac smoke test on 1 RTX PRO 6000.
# SCENES=1:2:3 runs the smoke test per scene (default 1); it prints object AABBs too.
# PROBE=render runs scripts/render_determinism.py instead (same pixels on repeated resets?).
# PROBE=layouts LAYOUTS=0:1:...:16 runs scripts/preview_layouts.py (contact sheets in $SCR/layouts).
#SBATCH --job-name=se-probe
#SBATCH --partition=kempner_rtx
#SBATCH --exclude=holygpu7c2313  # uncorrectable ECC (2026-12-23); remove when FASRC fixes it
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-00:45:00
set -uo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
apptainer exec --nv "$IMAGES/sim.sif" bash -c 'ls /.singularity.d/libs | grep -iE "glx|vulkan|glvk|gpucomp" | tr "\n" " "; echo'
apptainer exec --nv "$IMAGES/sim.sif" vulkaninfo --summary 2>&1 | head -30
cd "$REPO"
SCENES=${SCENES:-1}
mkdir -p "$SCR/smoke"
# Isaac hangs rather than exits on some failures: cap it so the GPU isn't held idle.
for sc in ${SCENES//:/ }; do
  LOG="$SCR/smoke/probe-$SLURM_JOB_ID-s$sc.log"
  if [ "${PROBE:-smoke}" = render ]; then ARGS=(scripts/render_determinism.py --scene "$sc")
  elif [ "${PROBE:-smoke}" = layouts ]; then
    ARGS=(scripts/preview_layouts.py --scene "$sc" --layouts ${LAYOUTS//:/ } --out-dir "$SCR/layouts")
  else ARGS=(scripts/sim_smoke.py --scene "$sc" --out-dir "$SCR/smoke/s$sc"); fi
  timeout 900 apptainer exec --nv "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python" "${ARGS[@]}" > "$LOG" 2>&1
  echo "smoke scene $sc exit $?"
  grep -E "^SMOKE|^RENDER|^LAYOUT|Error|error:|Traceback" "$LOG" | head -60
done
