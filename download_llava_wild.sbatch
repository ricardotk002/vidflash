#!/bin/bash
#SBATCH --job-name=llava-wild-download
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
#SBATCH --output=llava-wild-download-%j.out

# Downloads LLaVA-Bench-in-the-Wild (lmms-lab/llava-bench-in-the-wild, 60 rows,
# images inside the parquet) to /scratch/$USER/bench/llava-bench-in-the-wild,
# where eval_metrics.py's llava_wild pattern finds it under --datasets-dir
# $WORK/bench. CPU only, needs internet. Run once from the repo root:
#   sbatch --account=csci_ga_3033-2026fa download_llava_wild.sbatch
# Rerunning skips files already there.
set -euo pipefail

WORK=/scratch/$USER
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
# Plain HTTP downloads: the Xet storage backend failed mid-download on this cluster.
export HF_HOME=$WORK/hf_cache HF_HUB_DISABLE_XET=1
OUT=$WORK/bench/llava-bench-in-the-wild

singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
source /ext3/env.sh
python - "$1" <<PY
import glob, sys
from datasets import load_dataset
from huggingface_hub import snapshot_download
out = sys.argv[1]
snapshot_download("lmms-lab/llava-bench-in-the-wild", repo_type="dataset", local_dir=out,
                  allow_patterns=["*.parquet", "README.md"])
files = sorted(glob.glob(f"{out}/**/*.parquet", recursive=True))
ds = load_dataset("parquet", data_files=files, split="train")
print(files, ds)
assert len(ds) == 60 and {"question", "image"} <= set(ds.column_names), "unexpected LLaVA-Bench-Wild layout"
PY
' _ "$OUT"
