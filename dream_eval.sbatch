#!/bin/bash
#SBATCH --job-name=dream-eval
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root: OVERLAY=... SIF=... sbatch dream_eval.sbatch [extra dream_eval.py args]
# OVERLAY / SIF are the overlay .ext3 and container image from the NYU apptainer+conda setup.
set -euo pipefail
: "${OVERLAY:?set OVERLAY to your conda overlay .ext3}" "${SIF:?set SIF to the singularity image}"
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}

singularity exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
  source /ext3/env.sh
  cd $PWD
  PYTHONPATH=third_party/dream conda run --no-capture-output -n dream python dream_eval.py --n 50 $*
"
