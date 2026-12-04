import json
import time

import torch
from PIL import Image

from data import chat_prompt

BENCH = {
    "llava_wild": ("lmms-lab/llava-bench-in-the-wild", None, "train", lambda r: r["question"]),
    "textvqa": ("lmms-lab/textvqa", None, "validation", lambda r: r["question"]),
    "chartqa": ("lmms-lab/ChartQA", None, "test", lambda r: r["question"]),
    "scienceqa": (
        "lmms-lab/ScienceQA",
        "ScienceQA-IMG",
        "test",
        lambda r: r["question"] + "\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(r["choices"])),
    ),
}


def load_pairs(bench, processor, n, val_data):
    if bench == "val":
        rows = [json.loads(line) for line, _ in zip(open(val_data), range(n))]
        return [(Image.open(r["image"]), r["prompt"]) for r in rows]
    from datasets import load_dataset

    path, config, split, question = BENCH[bench]
    return [(r["image"], chat_prompt(processor, question(r))) for r in load_dataset(path, config, split=f"{split}[:{n}]")]


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t
