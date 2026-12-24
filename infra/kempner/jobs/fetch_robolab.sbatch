#!/bin/bash
# Fetch NVlabs/RoboLab (Apache-2.0) and the LFS assets of the scenes we port, to lab storage:
#   kctl.sh submit fetch_robolab [SCENES=banana_bowl:two_bin:...]
# Clones without LFS content, pulls the chosen scene files, then every object/fixture/material
# file those scenes reference (followed recursively through .usda, binary .usd and .mdl references).
#SBATCH --job-name=se-fetch
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-01:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
DEST="$LAB/assets/robolab"
EXTRA=assets/backgrounds/default/home_office.exr
SCENES=${SCENES:-banana_bowl:rubiks_cube_bowl:rubiks_cube_banana_bowl:rubiks_cube_banana_bowl_mug_bin:two_bin:bowls_2_table:butter_raisin_box:mustard_raisin_box:bin_mug_mustard_marker_bowl:bin_condiments:workdesk_bin:breakfast_table}
if [ ! -d "$DEST/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVlabs/RoboLab "$DEST"
fi
cd "$DEST"
git log -1 --format='RoboLab commit %H %cd'
INC=$(echo "$SCENES" | tr ':' '\n' | sed 's|^|assets/scenes/|; s|$|.usda|' | paste -sd, -)
git lfs pull --include="$INC,$EXTRA"
# Follow references: pull what the pulled files point at, until nothing new appears.
for round in 1 2 3 4 5 6 7 8; do
  NEED=$(apptainer exec "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python" \
    "$REPO/scripts/usd_deps.py" "$DEST" $(echo "$SCENES" | tr ':' '\n' | sed 's|^|assets/scenes/|; s|$|.usda|'))
  [ -z "$NEED" ] && break
  echo "round $round: $(echo "$NEED" | tr ',' '\n' | wc -l) files"
  git lfs pull --include="$NEED"
done
du -sh assets
echo FETCH OK
