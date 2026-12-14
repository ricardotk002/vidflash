#!/bin/bash
#SBATCH --job-name=vfe-download
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=01:00:00
#SBATCH --output=vfe-download-%j.out

# Downloads the VidFlash_Eval benchmark set (MoiMohamed/VidFlash_Eval, ~3.6 GB:
# six JSONL files plus images/<Benchmark>/NNNNNN.png) to /scratch/$USER/VidFlash_Eval,
# which run_all_vfe.sbatch in both repos reads. CPU only, needs internet; uses the
# vidflash overlay for huggingface_hub. Run once from the vidflash repo root:
#   sbatch --account=csci_ga_3033-2026fa download_vfe.sbatch
# Rerunning resumes and skips files already there.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache
VFE=${VFE:-$WORK/VidFlash_Eval}

singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python -c "
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(\"MoiMohamed/VidFlash_Eval\", repo_type=\"dataset\", local_dir=sys.argv[1], max_workers=8))
" "$1"
' _ "$VFE"

# Sanity check: every benchmark has its JSONL and as many images as rows.
for b in ScienceQA ChartQA MathVista OCRBench MMT-Bench seed; do
  echo "$b: $(wc -l < "$VFE/$b.jsonl") rows, $(ls "$VFE/images/$b" | wc -l) images"
done
