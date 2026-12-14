"""Download the part of MoiMohamed/VidFlash_Eval that the evals read.

eval_metrics.py (here and in DREAM) loads each benchmark JSONL, drops rows without
an image, shuffles with seed 42 and takes the first --num-samples (+ warmup).
This fetches the JSONL files, repeats that selection for the first
--max-samples rows of each benchmark, and downloads only those images, so any run
with --num-samples + warmup <= --max-samples finds all its images. --all fetches
every image instead (5,910 files, slow without an HF_TOKEN).

    python download_vfe.py /scratch/$USER/VidFlash_Eval --max-samples 100
"""
import argparse
import os
import time

from datasets import load_dataset
from huggingface_hub import snapshot_download

REPO = "MoiMohamed/VidFlash_Eval"
BENCHMARKS = ["ScienceQA", "ChartQA", "MathVista", "OCRBench", "MMT-Bench", "seed"]


def fetch(out_dir, patterns, attempts=6):
    """snapshot_download with retries: files already on disk are skipped on resume."""
    for attempt in range(1, attempts + 1):
        try:
            return snapshot_download(REPO, repo_type="dataset", local_dir=out_dir,
                                     allow_patterns=patterns, max_workers=8)
        except Exception as e:  # network errors from the Hub or its CDN
            if attempt == attempts:
                raise
            wait = 30 * attempt
            print(f"attempt {attempt} failed ({type(e).__name__}: {e}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--max-samples", type=int, default=100,
                   help="Rows per benchmark to fetch images for, in eval order")
    p.add_argument("--all", action="store_true", help="Fetch every image")
    args = p.parse_args()

    fetch(args.out_dir, [f"{b}.jsonl" for b in BENCHMARKS])
    if args.all:
        fetch(args.out_dir, ["images/**"])
        return

    images = []
    for b in BENCHMARKS:
        # Same selection as load_samples() in eval_metrics.py.
        ds = load_dataset("json", data_files=os.path.join(args.out_dir, f"{b}.jsonl"), split="train")
        ds = ds.filter(lambda image: image is not None, input_columns="image")
        ds = ds.shuffle(seed=42)
        images += ds.select(range(min(args.max_samples, len(ds))))["image"]
    print(f"fetching {len(images)} images", flush=True)
    fetch(args.out_dir, images)

    missing = [i for i in images if not os.path.exists(os.path.join(args.out_dir, i))]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, e.g. {missing[:3]}")
    print(f"all {len(images)} images present under {args.out_dir}")


if __name__ == "__main__":
    main()
