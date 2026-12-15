#!/bin/bash
#SBATCH --job-name=vidflash-gen
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=12:00:00
#SBATCH --output=vidflash-gen-%j.out

# Regenerates the responses of the 15k mix with the target (data.py: greedy, 512
# new tokens): reads $WORK/mix15k/mix.json from build_mix.sbatch and writes
# data/mix15k.jsonl (train rows) and data/mix15k.val.jsonl (the 64 val rows).
# Submit from the repo root:
#   sbatch --account=csci_ga_3033-2026fa gen_mix.sbatch
# Resumable: rows already in the outputs are skipped, so resubmit after a timeout.
# SMOKE=1 generates the first 8 rows only, into data/mix15k.smoke.jsonl.
# To split over several GPUs, give each job its own rows and output and cat them:
#   START=0 END=7500 OUT=data/mix15k.part0.jsonl sbatch ... gen_mix.sbatch
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${SMOKE:-}" ]; then
  START=0 END=8 OUT=${OUT:-data/mix15k.smoke.jsonl}
fi

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python data.py "$@"
' _ \
  --json "${MIX:-$WORK/mix15k}/mix.json" \
  --out "${OUT:-data/mix15k.jsonl}" \
  --model "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --start "${START:-0}" --end "${END:-100000}" \
  --batch "${BATCH:-8}" \
  "$@"
