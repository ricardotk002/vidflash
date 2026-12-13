#!/bin/bash
#SBATCH --job-name=vidflash-diag
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --output=vidflash-diag-%j.out

# Phase 1a (PLAN.md): offline tau, attention mass and embedding geometry for every
# way of feeding LLaVA's image embeddings to text-K8 and vision-K8, on 16 dev and 8
# calibration prompts per benchmark taken past the rows eval_metrics.py evaluates.
# Submit from the repo root:
#   sbatch --account=<account> diagnose.sbatch
# Extra arguments go to diagnose.py, e.g. --num-samples 8 --maps raw verb22.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
DATASETS=${DATASETS:-/scratch/mom8702/finalproject_effai/DREAM/dream/datasets $WORK/bench}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python diagnose.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
  --datasets-dir $DATASETS \
  --out "results/diagnose-$SLURM_JOB_ID.json" \
  "$@"
