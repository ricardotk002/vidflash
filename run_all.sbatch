#!/bin/bash
#SBATCH --job-name=vidflash-all
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=vidflash-all-%j.out

# Full run on the prompts DREAM's run_all.sbatch measured: 50 samples from each
# of the six benchmarks, greedy, 256 new tokens. Settings: text-K8 and vision-K8
# as trained, and text-K8 with image positions visible. Writes
# results/vidflash-all-<job>/summary.json in DREAM's format. Submit from the repo
# root after smoke_test.sbatch passes:
#   sbatch --account=<account> run_all.sbatch
# Extra arguments go to eval_metrics.py and win over the ones below, e.g.
# --benchmarks scienceqa mmt, or --steps 1 4.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Offline, and no Hub kernels: transformers 5 would otherwise fetch activation
# kernels from the Hub; plain torch also keeps the AR baseline like DREAM's.
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
DATASETS=${DATASETS:-/scratch/mom8702/finalproject_effai/DREAM/dream/datasets $WORK/bench}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python eval_metrics.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
  --image-positions trained visible \
  --datasets-dir $DATASETS \
  --num-samples 50 \
  --out-dir "results/vidflash-all-$SLURM_JOB_ID" \
  "$@"
