"""Build CPU-sized fixtures for the smoke tests: a tiny random LLaVA-1.6 (the real
processor, image/patch geometry and vocabulary; a 64-d, 4-layer LLM and a 32-d,
2-layer CLIP), tiny vidflash drafters (text/vision x K in 4, 8, 16), a 4-row
benchmark parquet (question + image bytes, like the DREAM/LLaVA-Bench-Wild files),
and a 6-row train.jsonl with images on disk.

    python tests/build_tiny.py [OUT]       # default: $VIDFLASH_TINY or ~/.cache/vidflash-tiny

Needs the Hub once (config + processor of llava-v1.6-vicuna-7b-hf); later runs
reuse OUT and skip what exists.
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaNextConfig, LlavaNextForConditionalGeneration

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from model import make_config, new_drafter  # noqa: E402
from data import chat_prompt  # noqa: E402

REPO = "llava-hf/llava-v1.6-vicuna-7b-hf"
SIZES = [(336, 336), (500, 300), (300, 640), (800, 600)]


def default_out():
    return os.environ.get("VIDFLASH_TINY", os.path.expanduser("~/.cache/vidflash-tiny"))


def build(out):
    torch.manual_seed(0)
    if not os.path.exists(f"{out}/target/config.json"):
        cfg = LlavaNextConfig.from_pretrained(REPO)
        t = cfg.text_config
        t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
        t.num_attention_heads = t.num_key_value_heads = 4
        t.head_dim = 16
        v = cfg.vision_config
        v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads, v.projection_dim = 32, 64, 2, 2, 32
        target = LlavaNextForConditionalGeneration(cfg).eval()
        target.config._name_or_path = REPO
        target.save_pretrained(f"{out}/target")
        AutoProcessor.from_pretrained(REPO).save_pretrained(f"{out}/target")
    target = LlavaNextForConditionalGeneration.from_pretrained(f"{out}/target", dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(f"{out}/target")

    for K in (4, 8, 16):
        for variant in ("text", "vision"):
            path = f"{out}/vidflash-{variant}-K{K}"
            if os.path.exists(f"{path}/config.json"):
                continue
            m = new_drafter(make_config(target, K, hidden_size=64, layers=2, heads=4, layer_ids=(0, 1, 2), variant=variant))
            for p in m.parameters():  # random, not zero, AdaLN: the drafter is not trivially constant
                if p.dim() > 0 and p.abs().sum() == 0:
                    torch.nn.init.normal_(p, std=0.02)
            m.save_pretrained(path)

    rng = np.random.default_rng(0)
    images = []
    os.makedirs(f"{out}/images", exist_ok=True)
    for i, (w, h) in enumerate(SIZES):
        img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        img.save(f"{out}/images/{i}.png")
        images.append(img)
    if not os.path.exists(f"{out}/bench.parquet"):
        rows = []
        for i, img in enumerate(images):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            rows.append({"question": f"What is in picture {i}?", "image": buf.getvalue(), "text_first": i % 2 == 1})
        pd.DataFrame(rows).to_parquet(f"{out}/bench.parquet")
    if not os.path.exists(f"{out}/train.jsonl"):
        with open(f"{out}/train.jsonl", "w") as f:
            for i in range(6):
                prompt = chat_prompt(processor, f"Describe picture {i % 4}.")
                ids = rng.integers(3, 32000, 12 + 3 * i).tolist() + [2]
                f.write(json.dumps(dict(image=f"{out}/images/{i % 4}.png", prompt=prompt, response="",
                                        response_ids=ids, source=["mix665k", "chartqa"][i % 2])) + "\n")
    print("built", out)
    return out


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else default_out())
