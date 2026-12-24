#!/bin/bash
# Build the Apptainer images on node-local disk, then copy them to lab storage.
#   kctl.sh submit build_images [IMAGES_TO_BUILD="sim dreamzero"]
#SBATCH --job-name=se-build
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}
mkdir -p "$JOBDIR" "$IMAGES" "$APPTAINER_CACHEDIR" && trap 'rm -rf "$JOBDIR"' EXIT
export APPTAINER_TMPDIR=$JOBDIR
df -h /scratch | tail -1
for name in ${IMAGES_TO_BUILD:-sim dreamzero}; do
  echo "== building $name.sif ($(date))"
  # the cluster presets SINGULARITY_BIND (slurm, munge); its mount points don't exist mid-build
  SINGULARITY_BIND= APPTAINER_BIND= apptainer build --fakeroot --force "$JOBDIR/$name.sif" \
    "$SLURM_SUBMIT_DIR/infra/kempner/$name.def"
  cp "$JOBDIR/$name.sif" "$IMAGES/$name.sif.partial" && mv -f "$IMAGES/$name.sif.partial" "$IMAGES/$name.sif"
  ls -lh "$IMAGES/$name.sif"
done
echo BUILD OK
