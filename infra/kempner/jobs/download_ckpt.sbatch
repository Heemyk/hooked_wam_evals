#!/bin/bash
# DreamZero-DROID + the Wan2.1 parts upstream reads at init (same files as modal_app.py download).
#SBATCH --job-name=se-ckpt
#SBATCH --partition=kempner_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
set -euo pipefail
source "$SLURM_SUBMIT_DIR/infra/kempner/env.sh"
mkdir -p "$CKPT/hf"
export HF_HOME=$CKPT/hf   # the server reads the Wan2.1 files from this cache: keep it persistent
apptainer exec "$IMAGES/dreamzero.sif" python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("GEAR-Dreams/DreamZero-DROID", local_dir="$CKPT/DreamZero-DROID",
                  ignore_patterns=["tensorrt/*", "*.onnx*", "*.trt"], max_workers=8)
snapshot_download("Wan-AI/Wan2.1-I2V-14B-480P", allow_patterns=[
    "diffusion_pytorch_model*", "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", "Wan2.1_VAE.pth", "config.json"], max_workers=8)
snapshot_download("google/umt5-xxl", allow_patterns=["*.json", "*.model", "*.txt"])
PY
du -sh "$CKPT/DreamZero-DROID" "$CKPT/hf"
echo CKPT OK
