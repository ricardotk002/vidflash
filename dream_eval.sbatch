#!/bin/bash
#SBATCH --job-name=dream-eval
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root: sbatch dream_eval.sbatch [extra dream_eval.py args]
# If conda lives in an apptainer overlay, also set OVERLAY (the .ext3) and SIF (the image).
set -euo pipefail
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
# conda activate, not conda run: conda run mistakes the script's --n for its own --name.
CMD="conda activate dream && PYTHONPATH=third_party/dream python dream_eval.py --n 50 $*"

if [ -n "${OVERLAY:-}" ]; then
  : "${SIF:?set SIF to the apptainer image used with your overlay}"
  apptainer exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "source /ext3/env.sh && cd $PWD && $CMD"
else
  eval "$(conda shell.bash hook)"
  eval "$CMD"
fi
