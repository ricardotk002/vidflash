"""CPU smoke test for build_mix.py and data.py, offline, on fake local sources.

Builds tiny stand-ins for every source (mix665k json + image folders, ScienceQA,
ChartQA, OCRBench-v2 parquet shards, MMT-Bench jsonl) and for the five eval
benchmarks, with planted leaks: an exact image copy (ChartQA, OCRBench-v2 across
shards, MMT base64 vs path), a resized JPEG re-encode (mix665k/gqa vs
LLaVA-Bench-Wild, dHash) and a same-image same-question row (ScienceQA). Checks
they are dropped and reported, the per-source counts and val split, determinism,
--sources renormalisation, then runs data.py on 3 mix rows and 1 LLaVA-json row
with the tiny target and loads the output through LlavaJsonl + collate.

    VIDFLASH_TINY=/path/to/tiny python tests/smoke_data.py
"""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
from build_mix import image_hashes, min_hamming  # noqa: E402
from build_tiny import build, default_out  # noqa: E402

rng = np.random.default_rng(0)
ENV = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def smooth_image(w=320, h=240):
    """Low-frequency random image, so a resized copy keeps its dHash."""
    return Image.fromarray(rng.integers(0, 255, (5, 6, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC)


def png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    return path


def parquet(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)


def jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def run(args, **kw):
    print("$", " ".join(args), flush=True)
    r = subprocess.run(args, cwd=HERE, env=ENV, capture_output=True, text=True, **kw)
    print(r.stdout[-4000:], r.stderr[-4000:], sep="\n")
    assert r.returncode == 0, f"exit {r.returncode}"
    return r.stdout


def make_sources(tmp):
    D = f"{tmp}/datasets"
    # Eval benchmarks (the full test files).
    sqa_test = [smooth_image() for _ in range(5)]
    parquet(f"{D}/ScienceQA/data/test-00000-of-00001.parquet",
            [dict(question=f"Which animal is shown in figure {i}?", choices=["a", "b"], image={"bytes": png(im), "path": None})
             for i, im in enumerate(sqa_test)] + [dict(question="No image here?", choices=["a"], image=None)])
    chart_test = [smooth_image() for _ in range(5)]
    parquet(f"{D}/ChartQA/data/test-00000-of-00001.parquet",
            [dict(query=f"What is the value of bar {i}?", image=png(im)) for i, im in enumerate(chart_test)])
    ocr_eval = [smooth_image() for _ in range(5)]
    parquet(f"{D}/OCRBench-v2/data/test-00000-of-00011.parquet",
            [dict(question=f"eval ocr q{i}", image={"bytes": png(im), "path": None}) for i, im in enumerate(ocr_eval)])
    mmt_eval = [smooth_image() for _ in range(5)]
    for i, im in enumerate(mmt_eval):
        save(im, f"{D}/mmt_images/e{i}.png")
    conv = lambda q: [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    jsonl(f"{D}/processed_data/test.jsonl",
          [dict(conversation=conv(f"MMT eval question {i}?"), image=f"mmt_images/e{i}.png") for i in range(5)])
    wild = [smooth_image() for _ in range(4)]
    parquet(f"{D}/llava-bench-in-the-wild/data/train-00000-of-00001.parquet",
            [dict(question=f"Describe wild image {i}.", image={"bytes": png(im), "path": None}) for i, im in enumerate(wild)])

    # Training sources, with planted leaks (row 0 of each).
    sqa_train = [dict(question="Which animal is shown in figure 0?", choices=["a", "b"],
                      image={"bytes": png(sqa_test[0]), "path": None})]  # same image, same question
    sqa_train += [dict(question="Which is heavier?", choices=["x", "y"], image=None)]
    sqa_train += [dict(question=f"Train science q{i}?", choices=["x", "y"], image={"bytes": png(smooth_image()), "path": None})
                  for i in range(8)]
    parquet(f"{D}/ScienceQA/data/train-00000-of-00001.parquet", sqa_train)
    parquet(f"{D}/ChartQA/data/train-00000-of-00001.parquet",
            [dict(query="A different chart question?", image=png(chart_test[2]))]  # exact image copy
            + [dict(query=f"Train chart q{i}?", image=png(smooth_image())) for i in range(9)])
    parquet(f"{D}/OCRBench-v2/data/test-00001-of-00011.parquet",
            [dict(question="train ocr leak", image={"bytes": png(ocr_eval[1]), "path": None})]  # exact, across shards
            + [dict(question=f"train ocr a{i}", image={"bytes": png(smooth_image()), "path": None}) for i in range(5)])
    parquet(f"{D}/OCRBench-v2/data/test-00002-of-00011.parquet",
            [dict(question=f"train ocr b{i}", image={"bytes": png(smooth_image()), "path": None}) for i in range(6)])
    mmt_train = [dict(question="MMT train leak?", image=base64.b64encode(png(mmt_eval[3])).decode())]  # base64 vs path
    for i in range(9):
        if i % 2:
            mmt_train.append(dict(question=f"MMT train q{i}?", image=base64.b64encode(png(smooth_image())).decode()))
        else:
            save(smooth_image(), f"{D}/mmt_images/t{i}.png")
            mmt_train.append(dict(conversation=conv(f"MMT train conv q{i}?"), image=f"mmt_images/t{i}.png"))
    jsonl(f"{D}/processed_data/train.jsonl", mmt_train)

    # mix665k: 40 coco, 10 gqa, 10 ocr_vqa, 5 textvqa, 15 vg image rows + 5 text-only rows.
    L = f"{tmp}/llava"
    folders = {"coco/train2017": 40, "gqa/images": 10, "ocr_vqa/images": 10, "textvqa/train_images": 5,
               "vg/VG_100K": 8, "vg/VG_100K_2": 7}
    rows = []
    for folder, n in folders.items():
        for i in range(n):
            rel = f"{folder}/{i}.jpg"
            img = smooth_image()
            if rel == "gqa/images/0.jpg":  # resized, re-encoded copy of a LLaVA-Bench-Wild image
                img = wild[0].resize((288, 216), Image.BILINEAR)
            os.makedirs(os.path.dirname(f"{L}/{rel}"), exist_ok=True)
            img.save(f"{L}/{rel}", quality=85)
            rows.append(dict(id=f"{folder}-{i}", image=rel, conversations=[
                dict(**{"from": "human", "value": f"<image>\nWhat is in {rel}?"}), dict(**{"from": "gpt", "value": "x"})]))
    rows += [dict(id=f"text-{i}", conversations=[dict(**{"from": "human", "value": "Hi"})]) for i in range(5)]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    json.dump(rows, open(f"{tmp}/mix665k.json", "w"))
    # The near-copy must be near in dHash and not exact, or the test proves nothing.
    s0, d0 = image_hashes(wild[0])
    s1, d1 = image_hashes(Image.open(f"{L}/gqa/images/0.jpg"))
    assert s0 != s1 and min_hamming(d1, np.array([d0], np.uint64)) <= 4, "planted near-copy is not dHash-near"
    return D, L


def build_mix(tmp, D, L, out, *extra):
    return run([sys.executable, "build_mix.py", "--out", out, "--datasets-dir", D, "--mix665k", f"{tmp}/mix665k.json",
                "--mix665k_image_dir", L, "--n_mix665k", "20", "--n_mmt", "4", "--n_scienceqa", "4",
                "--n_chartqa", "4", "--n_ocrbench", "4", "--n_val", "10", "--workers", "2", *extra])


def check_mix(tmp, D, L):
    out = f"{tmp}/mix"
    build_mix(tmp, D, L, out)
    mix = json.load(open(f"{out}/mix.json"))
    rep = json.load(open(f"{out}/leakage.json"))
    src = rep["sources"]
    count = lambda s, split=None: sum(r["source"] == s and (split is None or r["split"] == split) for r in mix)
    expect = {"mix665k/coco": 10, "mix665k/gqa": 3, "mix665k/ocr_vqa": 2, "mix665k/textvqa": 1, "mix665k/vg": 4,
              "mmt": 4, "scienceqa": 4, "chartqa": 4, "ocrbench": 4}
    assert {s: count(s) for s in expect} == expect, {s: count(s) for s in expect}
    assert len(mix) == 36 and len({r["id"] for r in mix}) == 36
    # Val: 10 rows, 2 per top-level source; mix665k's 2 go to its two largest folders.
    val = {s: count(s, "val") for s in expect}
    assert val == {"mix665k/coco": 1, "mix665k/gqa": 0, "mix665k/ocr_vqa": 0, "mix665k/textvqa": 0, "mix665k/vg": 1,
                   "mmt": 2, "scienceqa": 2, "chartqa": 2, "ocrbench": 2}, val
    assert rep["val"] == 10 and all(src[s]["val"] == v for s, v in val.items())
    # Planted leaks: dropped and reported.
    assert src["mix665k/gqa"]["dropped_near_image"] == 1, src["mix665k/gqa"]
    assert src["chartqa"]["dropped_exact_image"] == 1, src["chartqa"]
    assert src["ocrbench"]["dropped_exact_image"] == 1, src["ocrbench"]
    assert src["mmt"]["dropped_exact_image"] == 1, src["mmt"]
    assert src["scienceqa"]["dropped_exact_image"] == 1 and src["scienceqa"]["dropped_same_question"] == 1, src["scienceqa"]
    dropped = sum(st["dropped_exact_image"] + st["dropped_near_image"] for st in src.values())
    assert dropped == 5, f"{dropped} rows dropped, expected only the 5 planted leaks"
    assert all(st["short"] == 0 for st in src.values())
    qs = {r["question"] for r in mix}
    for leak in ["What is in gqa/images/0.jpg?", "A different chart question?", "train ocr leak", "MMT train leak?",
                 "Which animal is shown in figure 0?"]:
        assert leak not in qs, leak
    assert all(r["question"].startswith("train ocr") for r in mix if r["source"] == "ocrbench")  # never the eval shard
    assert rep["eval"]["llava_wild"]["rows"] == 4 and rep["eval"]["scienceqa"]["rows"] == 5
    assert all(os.path.isabs(r["image"]) and os.path.exists(r["image"]) for r in mix)
    assert any(r["image"].startswith(f"{D}/mmt_images/t") for r in mix)  # MMT path rows used in place
    # Deterministic and resumable: a second run over the same folder gives the same mix.
    build_mix(tmp, D, L, out)
    assert json.load(open(f"{out}/mix.json")) == mix, "mix.json changed on rerun"
    # Leaving folders out of --sources renormalises mix665k over the rest.
    build_mix(tmp, D, L, f"{tmp}/mix_sub", "--sources", "coco", "gqa", "vg", "chartqa")
    sub = json.load(open(f"{tmp}/mix_sub/mix.json"))
    got = {s: sum(r["source"] == s for r in sub) for s in {r["source"] for r in sub}}
    assert got == {"mix665k/coco": 12, "mix665k/gqa": 3, "mix665k/vg": 5, "chartqa": 4}, got
    print("build_mix OK:", {s: (st["kept"], st["val"]) for s, st in src.items()})
    return mix


def check_generation(tmp, mix, tiny):
    import torch
    from transformers import AutoProcessor

    from data import LlavaJsonl, collate

    rows = [r for r in mix if r["split"] == "train"][:2] + [r for r in mix if r["split"] == "val"][:1]
    json.dump(rows, open(f"{tmp}/mix3.json", "w"))
    gen = [sys.executable, "data.py", "--json", f"{tmp}/mix3.json", "--out", f"{tmp}/gen/mix.jsonl",
           "--model", f"{tiny}/target", "--device", "cpu", "--batch", "2", "--max_new_tokens", "8"]
    run(gen)
    train = [json.loads(line) for line in open(f"{tmp}/gen/mix.jsonl")]
    val = [json.loads(line) for line in open(f"{tmp}/gen/mix.val.jsonl")]
    assert [r["id"] for r in train] == [r["id"] for r in rows[:2]] and [r["id"] for r in val] == [rows[2]["id"]]
    assert all(r["source"] == m["source"] and r["split"] == m["split"] for r, m in zip(train + val, rows))
    assert all(r["response_ids"] for r in train + val)
    assert "0 to go" in run(gen), "rerun did not resume"
    assert sum(1 for _ in open(f"{tmp}/gen/mix.jsonl")) == 2

    # Old LLaVA-json path, as in the README (image relative to --image_dir, no id).
    legacy = [dict(id="000000000001", image="0.png", conversations=[
        {"from": "human", "value": "<image>\nDescribe the picture."}, {"from": "gpt", "value": "x"}])] * 3
    json.dump(legacy, open(f"{tmp}/llava.json", "w"))
    run([sys.executable, "data.py", "--json", f"{tmp}/llava.json", "--image_dir", f"{tiny}/images",
         "--out", f"{tmp}/gen/train.jsonl", "--start", "0", "--end", "1", "--batch", "4",
         "--model", f"{tiny}/target", "--device", "cpu", "--max_new_tokens", "8"])
    old = [json.loads(line) for line in open(f"{tmp}/gen/train.jsonl")]
    assert len(old) == 1 and old[0]["image"] == f"{tiny}/images/0.png" and "source" not in old[0]
    assert not os.path.exists(f"{tmp}/gen/train.val.jsonl")

    processor = AutoProcessor.from_pretrained(f"{tiny}/target")
    for path in ("mix.jsonl", "mix.val.jsonl", "train.jsonl"):
        ds = LlavaJsonl(f"{tmp}/gen/{path}", processor)
        if len(ds):
            b = collate([ds[i] for i in range(len(ds))], processor.tokenizer.pad_token_id)
            assert b["input_ids"].shape[0] == len(ds) and b["pixel_values"].dim() == 5
            assert torch.all(b["response_start"] < b["lengths"])
        print(f"{path}: {len(ds)} rows load through LlavaJsonl + collate")
    print("data.py OK")


def main():
    tiny = default_out()
    if not os.path.exists(f"{tiny}/target/config.json"):
        build(tiny)
    with tempfile.TemporaryDirectory() as tmp:
        D, L = make_sources(tmp)
        mix = check_mix(tmp, D, L)
        check_generation(tmp, mix, tiny)
    print("SMOKE DATA PASSED")


if __name__ == "__main__":
    main()
