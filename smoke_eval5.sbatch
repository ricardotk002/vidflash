#!/bin/bash
#SBATCH --job-name=vidflash-smoke5
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=00:45:00
#SBATCH --output=vidflash-smoke5-%j.out

# GPU check before run_eval5.sbatch: same split (default dev.jsonl), drafters and
# VERIFY_K, 2 short samples per dataset. Checks that the split's checksum and images
# load, that the CUDA-graph Drafter runs with --verify-k,
# and that exact match is 100% (the log ends with "exact match: 100% for every
# setting", else an EXACT MATCH FAILED line). Submit from the repo root:
#   VERIFY_K="4" sbatch --account=csci_ga_3033-2026fa smoke_eval5.sbatch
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
VERIFY_K=${VERIFY_K:-4}

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python eval_metrics.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt $CKPTS \
  ${VERIFY_K:+--verify-k $VERIFY_K} \
  --split "$SPLIT" \
  --num-samples 2 --warmup 1 --max-new-tokens 64 \
  --out-dir "results/smoke5-$SLURM_JOB_ID" \
  "$@"
