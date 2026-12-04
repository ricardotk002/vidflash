#!/usr/bin/env bash
# One-time setup for dream_eval.py. Run inside the Singularity container with the conda overlay
# mounted read-write (:rw) and /ext3/env.sh sourced. DREAM's modeling code targets transformers 4.49,
# so it gets its own env instead of sharing vidflash's (which needs transformers>=4.56).
set -euo pipefail
DREAM_COMMIT=c578195bef0138f00edfe0b98c6d149f3b103316

if [ ! -d third_party/dream ]; then
  git clone https://github.com/sai-lab-nyu/dream.git third_party/dream
fi
git -C third_party/dream checkout -q $DREAM_COMMIT

conda env list | grep -q '^dream ' || conda create -y -n dream python=3.11
# DREAM's setup.py pulls fschat/gradio/openai pins the eval path never imports; install only what it uses.
conda run -n dream pip install torch "transformers==4.49.0" accelerate safetensors sentencepiece protobuf \
  huggingface_hub datasets pillow wandb
