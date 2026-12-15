import argparse
import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"


def chat_prompt(processor, question):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


class LlavaJsonl(Dataset):
    def __init__(self, path, processor, rows=None):
        self.rows = rows if rows is not None else [json.loads(line) for line in open(path)]
        self.rows = [r for r in self.rows if len(r["response_ids"]) > 1]
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = self.processor(images=Image.open(r["image"]).convert("RGB"), text=r["prompt"], return_tensors="pt")
        return dict(
            input_ids=torch.cat([p.input_ids[0], torch.tensor(r["response_ids"])]),
            pixel_values=p.pixel_values[0],
            image_sizes=p.image_sizes[0],
            response_start=p.input_ids.shape[1],
        )


def collate(batch, pad_id):
    B, L = len(batch), max(len(b["input_ids"]) for b in batch)
    P = max(b["pixel_values"].shape[0] for b in batch)
    ids = torch.full((B, L), pad_id)
    mask = torch.zeros(B, L, dtype=torch.long)
    pix = torch.zeros(B, P, *batch[0]["pixel_values"].shape[1:])
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n], mask[i, :n] = b["input_ids"], 1
        pix[i, : b["pixel_values"].shape[0]] = b["pixel_values"]
    return dict(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pix,
        image_sizes=torch.stack([b["image_sizes"] for b in batch]),
        response_start=torch.tensor([b["response_start"] for b in batch]),
        lengths=mask.sum(1),
    )


def read_done(path):
    """Ids already in a jsonl output. Drops a torn last line left by a killed job."""
    if not os.path.exists(path):
        return set()
    lines = open(path).read().splitlines()
    good = []
    for line in lines:
        try:
            good.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if len(good) < len(lines):
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in good)
    return {r.get("id") for r in good}


def to_task(r, i, image_dir):
    """(id, image path, question, extra keys) for a LLaVA json row (conversations,
    image relative to image_dir; id = row index) or a build_mix.py row (absolute
    image, question, source, split)."""
    if "question" in r:
        extra = {k: r[k] for k in ("source", "split") if k in r}
        return r["id"], os.path.join(image_dir, r["image"]), r["question"], extra
    return i, os.path.join(image_dir, r["image"]), r["conversations"][0]["value"].replace("<image>", "").strip(), {}


@torch.no_grad()
def main():
    from transformers import AutoProcessor, LlavaNextForConditionalGeneration

    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="LLaVA json, or build_mix.py's mix.json")
    p.add_argument("--image_dir", default="", help="Root of the LLaVA json's relative image paths")
    p.add_argument("--out", required=True)
    p.add_argument("--val_out", help="Where rows with split=val go (default: <out>.val.jsonl)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=30000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    val_out = args.val_out or os.path.splitext(args.out)[0] + ".val.jsonl"

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = LlavaNextForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    pad = processor.tokenizer.pad_token_id
    rows = json.load(open(args.json))[args.start : args.end]
    tasks = [to_task(r, args.start + i, args.image_dir) for i, r in enumerate(rows)]
    done = read_done(args.out) | read_done(val_out)
    tasks = [t for t in tasks if t[0] not in done]
    print(f"{len(done)} rows already written, {len(tasks)} to go", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    def generate(images, prompts):
        inputs = processor(
            images=[Image.open(x).convert("RGB") for x in images], text=prompts, return_tensors="pt", padding=True
        ).to(args.device, torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        return [[x for x in ids if x != pad] for ids in out[:, inputs.input_ids.shape[1] :].tolist()]

    has_val = any(t[3].get("split") == "val" for t in tasks)
    with open(args.out, "a") as f, open(val_out if has_val else os.devnull, "a") as fval:
        for i in range(0, len(tasks), args.batch):
            chunk = tasks[i : i + args.batch]
            images = [t[1] for t in chunk]
            prompts = [chat_prompt(processor, t[2]) for t in chunk]
            try:
                responses = generate(images, prompts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                responses = [generate([x], [p])[0] for x, p in zip(images, prompts)]
            for (id_, image, _, extra), prompt, ids in zip(chunk, prompts, responses):
                text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                row = dict(image=image, prompt=prompt, response=text, response_ids=ids, id=id_, **extra)
                (fval if extra.get("split") == "val" else f).write(json.dumps(row) + "\n")
            f.flush()
            fval.flush()
            print(f"{len(done) + i + len(chunk)}/{len(done) + len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
