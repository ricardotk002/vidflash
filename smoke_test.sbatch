#!/bin/bash
#SBATCH --job-name=vidflash-smoke
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=00:45:00
#SBATCH --output=vidflash-smoke-%j.out

# Quick check before the full run: 2 short samples per DREAM benchmark, both
# released drafters (text-K8, vision-K8), each as trained and with every prompt
# position visible. Run setup_env.sbatch once first. Submit from the repo root:
#   sbatch --account=<account> smoke_test.sbatch
# Expect "match" at or near 100%: greedy speculative decoding reproduces AR.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Offline, and no Hub kernels: transformers 5 would otherwise fetch activation
# kernels from the Hub; plain torch also keeps the AR baseline like DREAM's.
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
# Same folders as DREAM's jobs: the shared datasets folder (ScienceQA, ChartQA,
# MathVista, OCRBench-v2), then MMT-Bench and SEED-Bench-2 from DREAM's prepare_benchmarks.sbatch.
DATASETS=${DATASETS:-/scratch/mom8702/finalproject_effai/DREAM/dream/datasets $WORK/bench}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python eval_metrics.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
  --image-positions trained visible \
  --datasets-dir $DATASETS \
  --num-samples 2 --warmup 1 --max-new-tokens 64 \
  --out-dir "results/smoke-$SLURM_JOB_ID" \
  "$@"
