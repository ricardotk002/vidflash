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


@torch.no_grad()
def main():
    from transformers import AutoProcessor, LlavaNextForConditionalGeneration

    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=30000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=512)
    args = p.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"
    model = LlavaNextForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    pad = processor.tokenizer.pad_token_id
    rows = json.load(open(args.json))[args.start : args.end]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    def generate(images, prompts):
        inputs = processor(
            images=[Image.open(x).convert("RGB") for x in images], text=prompts, return_tensors="pt", padding=True
        ).to("cuda", torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        return [[x for x in ids if x != pad] for ids in out[:, inputs.input_ids.shape[1] :].tolist()]

    with open(args.out, "a") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            images = [os.path.join(args.image_dir, r["image"]) for r in chunk]
            prompts = [chat_prompt(processor, r["conversations"][0]["value"].replace("<image>", "").strip()) for r in chunk]
            try:
                responses = generate(images, prompts)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                responses = [generate([x], [p])[0] for x, p in zip(images, prompts)]
            for image, prompt, ids in zip(images, prompts, responses):
                text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps(dict(image=image, prompt=prompt, response=text, response_ids=ids)) + "\n")
            f.flush()
            print(f"{args.start + i + len(chunk)}/{args.end}", flush=True)


if __name__ == "__main__":
    main()
