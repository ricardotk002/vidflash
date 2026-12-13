#!/bin/bash
#SBATCH --job-name=vidflash-env
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=01:30:00
#SBATCH --output=vidflash-env-%j.out

# Builds the vidflash environment as its own overlay, $WORK/vidflash-env/vidflash.ext3
# (Miniforge, torch for CUDA 12.6, transformers 5.27, flashmap), apart from
# dream.ext3: the released drafters were saved with transformers 5.27, newer than
# DREAM's code supports. Also downloads both drafters into $WORK/hf_cache so GPU
# jobs can run offline. CPU only, needs internet. Run once from the repo root:
#   sbatch --account=<account> setup_env.sbatch
# Rerunning reuses the overlay and Miniforge and only reinstalls packages, into a
# Python 3.12 conda env "vidflash" that /ext3/env.sh activates. If your singularity
# has no "overlay create", start from an empty-overlay template instead:
#   TEMPLATE=/path/to/overlay-25GB-500K.ext3.gz sbatch --account=<account> setup_env.sbatch
set -euo pipefail

WORK=/scratch/$USER
DIR=$WORK/vidflash-env
OVERLAY=$DIR/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache
mkdir -p "$DIR" "$HF_HOME"

if [ ! -e "$OVERLAY" ]; then
  if [ -n "${TEMPLATE:-}" ]; then
    cp "$TEMPLATE" "$OVERLAY.gz" && gunzip "$OVERLAY.gz"
  else
    singularity overlay create --size 25600 "$OVERLAY"
  fi
fi
# The CUDA image may lack wget/curl, so fetch the installer on the host.
[ -e "$DIR/miniforge.sh" ] || curl -sSL -o "$DIR/miniforge.sh" \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh

singularity exec --overlay "$OVERLAY:rw" "$SIF" /bin/bash -c '
set -eo pipefail
[ -d /ext3/miniforge3 ] || bash "$1/miniforge.sh" -b -p /ext3/miniforge3
# Miniforge ships the newest Python; torch wheels for CUDA 12.6 need an older one.
source /ext3/miniforge3/etc/profile.d/conda.sh
[ -d /ext3/miniforge3/envs/vidflash ] || conda create -y -q -n vidflash python=3.12
printf "%s\n" "#!/bin/bash" "source /ext3/miniforge3/etc/profile.d/conda.sh" \
  "conda activate vidflash" > /ext3/env.sh
source /ext3/env.sh
python --version
pip install --progress-bar off torch --index-url https://download.pytorch.org/whl/cu126
pip install --progress-bar off -r requirements.txt "transformers==5.27.0" pandas pyarrow
python -c "import torch, transformers, flashmap; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)"
python -c "
from huggingface_hub import snapshot_download
for repo in (\"ricardotk002/vidflash-text-K8\", \"ricardotk002/vidflash-vision-K8\"):
    print(snapshot_download(repo))
"
' _ "$DIR"
