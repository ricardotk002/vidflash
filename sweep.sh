#!/usr/bin/env bash
set -euo pipefail
DATA=${DATA:-data/train.jsonl}
STEPS=${STEPS:-15000}
TRAIN_ARGS=${TRAIN_ARGS:---hidden_size 1024 --layers 4 --bs 1 --anchors 16}
EVAL_ARGS=${EVAL_ARGS:---n 50}
for K in 4 8 16; do
  for VARIANT in vision text; do
    python train.py --data "$DATA" --block_size $K --variant $VARIANT --steps $STEPS --resume $TRAIN_ARGS
    python evaluate.py --ckpt checkpoints/$VARIANT-K$K --steps 1 16 $EVAL_ARGS
  done
done
