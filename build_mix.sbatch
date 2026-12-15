#!/bin/bash
#SBATCH --job-name=vidflash-mix
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=16
#SBATCH --mem=20GB
#SBATCH --time=08:00:00
#SBATCH --output=vidflash-mix-%j.out

# Builds the 15k E1/E2 training mix (build_mix.py) in $WORK/mix15k: samples
# mix665k (12k, images fetched one by one: COCO per file, GQA/TextVQA/VG/OCR-VQA
# out of their zips with HTTP range requests), MMT-Bench (DREAM's train jsonl),
# ScienceQA, ChartQA and OCRBench-v2 (750 each), drops rows whose image matches
# an eval row, and writes mix.json and leakage.json. CPU only, needs internet
# (about 2 GB of mix665k images, the 1 GB mix665k json, 6 GB of parquet in
# $WORK/hf_cache). Submit from the repo root:
#   sbatch --account=csci_ga_3033-2026fa build_mix.sbatch
# Rerunning resumes: images already on disk are skipped. STAGE=b reruns only the
# leakage check. Extra arguments go to build_mix.py, e.g. --sources coco gqa
# textvqa vg mmt scienceqa chartqa ocrbench to leave OCR-VQA out.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Plain HTTP downloads: the Xet storage backend failed mid-download on this cluster.
export HF_HOME=$WORK/hf_cache HF_HUB_DISABLE_XET=1
DATASETS=${DATASETS:-/scratch/mom8702/finalproject_effai/DREAM/dream/datasets $WORK/bench}

singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python build_mix.py "$@"
' _ \
  --stage "${STAGE:-all}" \
  --out "${MIX:-$WORK/mix15k}" \
  --datasets-dir $DATASETS \
  --workers 16 \
  "$@"
