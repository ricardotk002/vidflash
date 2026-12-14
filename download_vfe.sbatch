#!/bin/bash
#SBATCH --job-name=vfe-download
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=01:00:00
#SBATCH --output=vfe-download-%j.out

# Downloads the VidFlash_Eval benchmark set (MoiMohamed/VidFlash_Eval) to
# /scratch/$USER/VidFlash_Eval, which run_all_vfe.sbatch in both repos reads:
# the six JSONL files, and the images of the first MAX_SAMPLES rows (default 100)
# of each benchmark in the order the evals sample them, so any run with
# --num-samples up to MAX_SAMPLES - 3 (warmup) has its images. ALL=1 fetches all
# 5,910 images instead (hours without an HF_TOKEN). CPU only, needs internet.
# Run once from the vidflash repo root:
#   sbatch --account=csci_ga_3033-2026fa download_vfe.sbatch
# Rerunning resumes and skips files already there.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Plain HTTP downloads: the Xet storage backend failed mid-download on this cluster.
export HF_HOME=$WORK/hf_cache HF_HUB_DISABLE_XET=1
VFE=${VFE:-$WORK/VidFlash_Eval}

singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python download_vfe.py "$@"
' _ "$VFE" --max-samples "${MAX_SAMPLES:-100}" ${ALL:+--all}
