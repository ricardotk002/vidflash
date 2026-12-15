#!/bin/bash
#SBATCH --job-name=vidflash-eval5
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=vidflash-eval5-%j.out

# The plan's evaluation (PLAN_VISION_ENCODER.md) on the shared splits: every row of
# SPLIT (default dev.jsonl; SPLIT=.../test.jsonl for final numbers), one table per
# dataset, greedy, 256 new tokens, drafters as trained. NUM_SAMPLES=N keeps the first
# N rows of each dataset (file order). summary.json also has per-slot
# acceptance, the accepted-count histogram and a bootstrap 95% CI of tau.
# Run smoke_eval5.sbatch first. Submit from the repo root:
#   sbatch --account=csci_ga_3033-2026fa run_eval5.sbatch
# Drafters and inference-time K' (Experiment 1a/1c) through the environment, e.g.
#   CKPTS="ricardotk002/vidflash-text-K8" VERIFY_K="1 2 4 6" sbatch --account=... run_eval5.sbatch
# Each K' adds one setting per drafter (label .../s1/vK'); K' above a drafter's
# block size is skipped. Settings x benchmarks x 50 prompts add up: split long
# lists over several jobs. Extra arguments go to eval_metrics.py and win over
# the ones below, e.g. --image-positions trained visible, or --benchmarks llava_wild.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Offline, and no Hub kernels: transformers 5 would otherwise fetch activation
# kernels from the Hub; plain torch also keeps the AR baseline like DREAM's.
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
# Shared splits v1 (SHARED_SPLITS_HANDOFF.md): dev.jsonl (300 rows: mix665k 100, four benchmarks
# 50 each) for tuning and checkpoint choice; test.jsonl (2,060: four benchmarks 500 each, wild 60)
# for final comparisons only. Every row as released; the sha256 goes into summary.json.
SPLIT=${SPLIT:-/scratch/ka3658/vidflash/splits/v1/dev.jsonl}
CKPTS=${CKPTS:-ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8}
VERIFY_K=${VERIFY_K:-}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python eval_metrics.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt $CKPTS \
  ${VERIFY_K:+--verify-k $VERIFY_K} \
  --split "$SPLIT" \
  ${NUM_SAMPLES:+--num-samples $NUM_SAMPLES} \
  --out-dir "results/vidflash-eval5-$SLURM_JOB_ID" \
  "$@"
