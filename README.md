## Setup

```
git clone https://github.com/ricardotk002/vidflash.git
cd vidflash
pip install -r requirements.txt
```

## Generate data/train.jsonl

```
wget https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/main/llava_instruct_150k.json
mkdir -p coco && cd coco && wget http://images.cocodataset.org/zips/train2017.zip
unzip -q train2017.zip && rm train2017.zip

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python data.py --json llava_instruct_150k.json --image_dir coco/train2017 --out data/train.jsonl --start 5000 --end 15000 --batch 4
```

## Train

```
python train.py --data data/train.jsonl --block_size 8 --variant vision --steps 15000 --hidden_size 1024 --layers 4 --bs 1 --anchors 16 --save_every 1000 --resume
```

## Eval

```
python evaluate.py --ckpt checkpoints/vision-K8 --steps 1 16 --n 50

# or a single benchmark

python evaluate.py --ckpt checkpoints/vision-K8 --bench val --n 50 --steps 1
```

## Evaluate on the DREAM benchmarks

The research plan (visual tokens for the drafter, compression, comparison with DREAM) is in [PLAN.md](PLAN.md).

`eval_metrics.py` runs the drafters on the same prompts as DREAM's `dream/evaluation/eval_metrics.py` (same benchmarks, sampling, prompts and AR baseline) and reports the same metrics in the same `summary.json` format. On the cluster, from the repo root:

```
sbatch --account=<account> setup_env.sbatch   # once: vidflash.ext3 overlay + both drafters
sbatch --account=<account> smoke_test.sbatch  # 2 samples per benchmark
sbatch --account=<account> run_all.sbatch     # 50 samples per benchmark
```
