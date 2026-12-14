#!/bin/bash
#SBATCH --job-name=vidflash-vfe
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=vidflash-vfe-%j.out

# Same experiments as run_all.sbatch (text-K8 and vision-K8 as trained, and
# text-K8 with image positions visible; greedy, 256 new tokens, 50 samples per
# benchmark), but on the VidFlash_Eval set (MoiMohamed/VidFlash_Eval) instead of
# the DREAM benchmark folders. Run download_vfe.sbatch once first. Submit from
# the repo root:
#   sbatch --account=csci_ga_3033-2026fa run_all_vfe.sbatch
# Writes results/vidflash-vfe-<job>/summary.json, with one entry per benchmark
# (ScienceQA, ChartQA, MathVista, OCRBench, MMT-Bench, seed).
# Pick benchmarks with BENCHMARKS, e.g.
#   BENCHMARKS="ScienceQA ChartQA" sbatch --account=... run_all_vfe.sbatch
# Extra arguments go to eval_metrics.py and win over the ones below, e.g.
# --num-samples 100 or --steps 1 4.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
VFE=${VFE:-$WORK/VidFlash_Eval}
# all.jsonl is left out: it is a copy of seed.jsonl.
DATA_FILES=()
for b in ${BENCHMARKS:-ScienceQA ChartQA MathVista OCRBench MMT-Bench seed}; do
  [ -f "$VFE/$b.jsonl" ] || { echo "Missing $VFE/$b.jsonl: run download_vfe.sbatch" >&2; exit 1; }
  DATA_FILES+=("$VFE/$b.jsonl")
done

# --data-file reads image paths (images/<Benchmark>/NNNNNN.png) relative to the
# JSONL's folder, and names each benchmark after its file.
singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python eval_metrics.py "$@"
' _ \
  --base-model-path "$WORK/models/llava-v1.6-vicuna-7b-hf" \
  --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
  --image-positions trained visible \
  --data-file "${DATA_FILES[@]}" \
  --num-samples 50 \
  --out-dir "results/vidflash-vfe-$SLURM_JOB_ID" \
  "$@"
