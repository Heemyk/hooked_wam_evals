#!/bin/bash
# Fetch NVlabs/RoboLab (Apache-2.0) and the LFS assets of the scenes we port, to lab storage:
#   kctl.sh submit fetch_robolab [SCENES=banana_bowl:two_bin:...]
# Clones without LFS content, pulls the chosen scene files, then every object/fixture/material
# file those scenes reference: whole fixture/material/robot folders, each referenced object's folder,
# then any remaining references found by scanning (scripts/usd_deps.py).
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
# Binary .usd files compress their path tables, so references can't all be found by scanning
# text: pull whole folders instead. All fixtures, materials and robots (~210 MB), and for each
# object a scene references, its folder (objects/<cat>/<name>/) or, for objects stored directly in
# a category (objects/ycb/banana.usd), the whole category (all small except vomp, ~3.5 GB, whose
# objects each have their own folder).
DIRS=$(for s in $(echo "$SCENES" | tr ':' ' '); do grep -ohE "@\.\./objects/[^@]+@" "assets/scenes/$s.usda"; done \
  | sed -E 's|^@\.\./||; s|@$||' | awk -F/ '{ if (NF >= 4) print "assets/" $1 "/" $2 "/" $3 "/**"; else print "assets/" $1 "/" $2 "/**" }' \
  | sort -u | paste -sd, -)
echo "object folders: $(echo "$DIRS" | tr ',' '\n' | wc -l)"
git lfs pull --include="assets/fixtures/**,assets/materials/**,assets/robots/**,$DIRS"
# Follow references: pull what the pulled files point at, until nothing new appears.
for round in 1 2 3 4 5 6 7 8; do
  NEED=$(apptainer exec "$IMAGES/sim.sif" "$UV_PROJECT_ENVIRONMENT/bin/python" \
    "$REPO/scripts/usd_deps.py" "$DEST" $(echo "$SCENES" | tr ':' '\n' | sed 's|^|assets/scenes/|; s|$|.usda|'))
  [ -z "$NEED" ] && break
  echo "round $round: $(echo "$NEED" | tr ',' '\n' | wc -l) files"
  git lfs pull --include="$NEED"
  NEED=""
done
# usd_deps.py can't read compressed path tables in binary .usd files, so an empty NEED doesn't prove
# every reference resolves; a non-empty one after 8 rounds proves something is still missing.
[ -z "$NEED" ] || { echo "FETCH INCOMPLETE: still missing after 8 rounds: $NEED"; exit 1; }
du -sh assets
echo FETCH OK
