# Cluster paths for sim-evals on the Kempner AI cluster. Sourced by every job script and by
# infra/kempner/kctl.sh's remote commands; nothing here is added to ~/.bashrc.
#
#   lab storage (VAST, persistent, 4 TB/lab): code, environments, container images, checkpoints
#   netscratch (VAST, files >60 days old are deleted): run outputs, caches
export KEMPNER_ACCOUNT=kempner_ba_lab
export LAB=/n/holylabs/LABS/kempner_ba_lab/Lab/akalam
export SCR=/n/netscratch/kempner_ba_lab/Lab/akalam

export REPO=$LAB/sim-evals                  # synced from the laptop (kctl.sh sync), not a git clone
export IMAGES=$LAB/images                   # *.sif
export ENVS=$LAB/envs                       # uv environment for the sim (built inside sim.sif)
export CKPT=$LAB/checkpoints                # DreamZero-DROID + Wan2.1 parts
export RUNS=$SCR/runs                       # rollout outputs (copy keepers to $LAB/results)
export RESULTS=$LAB/results                 # archived run outputs (jobs/archive.sbatch; kept, not purged)
export DZ_LOGS=$SCR/dz_logs                 # server-side per-chunk records (activations)

export UV_CACHE_DIR=$LAB/cache/uv           # same filesystem as $ENVS so uv hard-links
export UV_PYTHON_INSTALL_DIR=$LAB/uv-python
export UV_COMPILE_BYTECODE=1
export HF_HOME=$SCR/cache/huggingface
export PIP_CACHE_DIR=$SCR/cache/pip
export APPTAINER_CACHEDIR=$SCR/cache/apptainer
export UV_PROJECT_ENVIRONMENT=$ENVS/sim-evals   # the sim's uv env (only valid inside sim.sif)
export LOGS=$SCR/logs                       # SLURM stdout/stderr (%x-%j.out)
export ASSETS=$LAB/assets                   # DROID-sim-environments; $REPO/assets links here
# The host exports REQUESTS_CA_BUNDLE etc. pointing at Rocky's /etc/ssl/certs/ca-bundle.crt, which
# doesn't exist in the Debian/Ubuntu images; APPTAINERENV_* overrides them inside containers.
for v in REQUESTS_CA_BUNDLE SSL_CERT_FILE CURL_CA_BUNDLE; do
  export APPTAINERENV_$v=/etc/ssl/certs/ca-certificates.crt
done
# Vulkan inside containers: the host's NVIDIA ICD names /usr/lib64/libGLX_nvidia.so.0, which
# doesn't exist in the image (--nv mounts the driver libs under /.singularity.d/libs, on the
# library path). This ICD names the library bare so the loader finds the mounted copy.
export APPTAINERENV_VK_ICD_FILENAMES=$REPO/infra/kempner/nvidia_icd.json
export APPTAINERENV_VK_DRIVER_FILES=$REPO/infra/kempner/nvidia_icd.json
# --nv mounts the driver libraries but not the driver's data files: libnvoptix (used by Isaac's
# RTX renderer) loads /usr/share/nvidia/nvoptix.bin. Only GPU nodes have it.
if [ -d /usr/share/nvidia ]; then
  export APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}/usr/share/nvidia"
fi
