#!/usr/bin/env bash
set -euo pipefail
DATA=${DATA:-data/train.jsonl}
STEPS=${STEPS:-20000}
for K in 4 8 16; do
  for VARIANT in vision text; do
    python train.py --data "$DATA" --block_size $K --variant $VARIANT --steps $STEPS
    python evaluate.py --ckpt checkpoints/$VARIANT-K$K --steps 1 16
  done
done
