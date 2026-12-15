#!/bin/bash
#SBATCH --job-name=vidflash-smoke-train
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=01:00:00
#SBATCH --output=vidflash-smoke-train-%j.out

# GPU check of the training code before the long runs: real LLaVA-1.6 and the released
# text-K8 drafter (offline, from $HF_HOME), 20 steps of train_bridge.py with the drafter
# frozen / fully trained / LoRA (fork 4 CLIP layers, keep ratios, on-the-fly KL weights),
# one alignment arm per loss, and 20 steps of train.py --init_ckpt (the C-data control).
# Its metrics.jsonl files give step time and peak memory (train/step_time,
# train/max_mem_gb) for the timing estimates. Run setup_env.sbatch once first. Submit:
#   sbatch --account=<account> smoke_train.sbatch
# DATA (default: the shared train_ablation answers, first 24 rows) must point at images that exist;
# extra arguments go to every train_bridge.py run, e.g. --pool 2x2.
set -euo pipefail

WORK=/scratch/$USER
cd "$WORK/vidflash"
OVERLAY=$WORK/vidflash-env/vidflash.ext3
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO WANDB_MODE=disabled
OUT=$WORK/smoke-train-$SLURM_JOB_ID
mkdir -p "$OUT"
head -n 24 "${DATA:-/scratch/ka3658/vidflash/data/shared/v1/train_ablation-llava.jsonl}" > "$OUT/data.jsonl"

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c '
set -euo pipefail
source /ext3/env.sh
MODEL=$1 OUT=$2
shift 2
COMMON="--data $OUT/data.jsonl --model $MODEL --drafter ricardotk002/vidflash-text-K8 --n_val 4 --steps 20
  --eval_every 10 --save_every 20 --workers 2 --no_wandb --out $OUT --fork_layers 4"
for MODE in none full lora; do
  python train_bridge.py $COMMON --train_drafter $MODE --keep_ratio 1 0.75 0.5 --kl_weight 1 --run_name bridge-$MODE "$@"
done
for ALIGN in verb dist con; do
  python train_bridge.py $COMMON --align $ALIGN --run_name align-$ALIGN "$@"
done
python train_bridge.py $COMMON --steps 25 --run_name bridge-none --resume --train_drafter none "$@"
python train_bridge.py $COMMON --fork_layers 4 --train_drafter full --init_bridge $OUT/bridge-none/bridge --run_name e3 "$@"
python train.py --data $OUT/data.jsonl --model $MODEL --init_ckpt ricardotk002/vidflash-text-K8 --steps 20 --bs 1 \
  --anchors 16 --n_val 4 --eval_every 10 --save_every 20 --workers 2 --out $OUT --run_name cdata
for f in $OUT/*/metrics.jsonl; do
  python -c "import json, sys; r = [json.loads(l) for l in open(sys.argv[1])]; t = sorted(x[\"train/step_time\"] for x in r)
print(sys.argv[1], \"median step %.3fs\" % t[len(t) // 2], \"peak %.1f GB\" % max(x.get(\"train/max_mem_gb\", 0) for x in r))" "$f"
done
' _ "$WORK/models/llava-v1.6-vicuna-7b-hf" "$OUT" "$@"
