#!/bin/bash
# Diagnose GPU-driver visibility inside sim.sif: which host NVIDIA libs --nv mounts vs which exist,
# and whether the Vulkan device exposes ray tracing (needed by Isaac's RTX renderer).
#SBATCH --job-name=se-diag
#SBATCH --partition=kempner_rtx
#SBATCH --exclude=holygpu7c2313  # uncorrectable ECC (2026-12-23); remove when FASRC fixes it
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-00:10:00
set -uo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
echo "== host nvidia libs"; ls /usr/lib64 | grep -E "^lib(nvidia|nvoptix|GLX_nvidia|EGL_nvidia|cuda)" | sed 's/\.so.*//' | sort -u | tr "\n" " "; echo
echo "== host icd/egl/layers"; ls /usr/share/vulkan/icd.d /usr/share/vulkan/implicit_layer.d /etc/vulkan/* /usr/share/glvnd/egl_vendor.d /usr/share/nvidia 2>&1 | tr "\n" " "; echo
cat /usr/share/vulkan/icd.d/nvidia_icd*.json /etc/vulkan/icd.d/nvidia_icd*.json 2>/dev/null
echo "== mounted in container"; apptainer exec --nv "$IMAGES/sim.sif" bash -c 'ls /.singularity.d/libs | sed "s/\.so.*//" | sort -u | tr "\n" " "'; echo
echo "== vulkan device"
apptainer exec --nv "$IMAGES/sim.sif" vulkaninfo 2>/dev/null | grep -E "deviceName|apiVersion|driverVersion|ray_tracing|acceleration_structure|ray_query" | sort -u
