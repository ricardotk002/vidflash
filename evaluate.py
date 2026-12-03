import argparse
import json
import os
import time

import torch
import wandb
from datasets import load_dataset
from flashmap import FlashMapDraftModel
from PIL import Image
from transformers import AutoProcessor, DynamicCache, LlavaNextForConditionalGeneration

from data import MODEL, chat_prompt
from model import cat_kv, context_kv, draft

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


@torch.no_grad()
def spec_generate(m, target, inputs, K, steps, max_new, eos, image_id):
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    ids, dev = inputs["input_ids"], inputs["input_ids"].device
    P = ids.shape[1]
    with m.target_features(target) as feats:
        cache = DynamicCache()
        out = target(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens, accepted = [out.logits[0, -1].argmax().item()], []
        ctx = context_kv(m, feats(), torch.arange(P, device=dev)[None])
        visible = ids[0] != image_id if m.config.variant == "text" else torch.ones(P, dtype=torch.bool, device=dev)
        while len(tokens) < max_new and tokens[-1] != eos:
            a = P + len(tokens) - 1
            d = draft(m, ctx, visible, tokens[-1], a, E, W, K, steps)
            out = target(input_ids=torch.cat([torch.tensor([[tokens[-1]]], device=dev), d], 1), past_key_values=cache, use_cache=True)
            best = out.logits[0].argmax(-1)
            n = int((d[0] == best[:-1]).cumprod(0).sum())
            new = d[0, :n].tolist() + [best[n].item()]
            tokens += new[: new.index(eos) + 1] if eos in new else new
            accepted.append(n)
            cache.crop(-(cache.get_seq_length() - a - n - 1))
            ctx = cat_kv(ctx, context_kv(m, feats()[:, : n + 1], torch.arange(a, a + n + 1, device=dev)[None]))
            visible = torch.cat([visible, visible.new_ones(n + 1)])
    return tokens[:max_new], accepted


@torch.no_grad()
def divergence(target, inputs, ref, tokens):
    i = next((j for j, (x, y) in enumerate(zip(ref, tokens)) if x != y), None)
    if i is None:
        return min(len(ref), len(tokens)), float("nan")
    ids = torch.cat([inputs["input_ids"], torch.tensor([ref[:i]], dtype=torch.long, device=inputs["input_ids"].device)], 1)
    logits = target(**dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids)), logits_to_keep=1).logits[0, -1].float()
    return i, (logits[ref[i]] - logits[tokens[i]]).item()


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bench", nargs="+", default=list(BENCH), choices=[*BENCH, "val"])
    p.add_argument("--val_data", default="data/train.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 16])
    p.add_argument("--block_size", type=int, nargs="+", default=None)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--project", default="vidflash")
    p.add_argument("--group", default="block-sweep")
    args = p.parse_args()
    torch.manual_seed(0)

    processor = AutoProcessor.from_pretrained(MODEL)
    target = LlavaNextForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    m = FlashMapDraftModel.from_pretrained(args.ckpt, dtype=torch.bfloat16).cuda().eval()
    eos, image_id = processor.tokenizer.eos_token_id, target.config.image_token_id
    sizes = args.block_size or [m.config.block_size]
    name = os.path.basename(args.ckpt.rstrip("/"))
    wandb.init(
        project=args.project, group=args.group, name=f"eval-{name}", job_type="eval",
        config=vars(args) | {"variant": m.config.variant, "train_block_size": m.config.block_size},
    )
    curves = wandb.Table(columns=["bench", "steps", "block_size", "slot", "cond_accept"])

    for bench in args.bench:
        if bench == "val":
            rows = [json.loads(line) for line, _ in zip(open(args.val_data), range(args.n))]
            pairs = [(Image.open(r["image"]), r["prompt"]) for r in rows]
        else:
            path, config, split, question = BENCH[bench]
            pairs = [(r["image"], chat_prompt(processor, question(r))) for r in load_dataset(path, config, split=f"{split}[:{args.n}]")]
        examples = []
        for image, prompt in pairs:
            inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
            inputs = inputs.to("cuda", torch.bfloat16)
            generate = lambda: target.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            if not examples:
                generate(), spec_generate(m, target, inputs, sizes[0], 1, 32, eos, image_id)
            ref, t_ar = timed(generate)
            examples.append((inputs, ref[0, inputs["input_ids"].shape[1] :].tolist(), t_ar))
        for K in sizes:
            for steps in args.steps:
                accepted, exact, t_spec, t_ar, n_tok = [], 0, 0.0, 0.0, 0
                for inputs, ref, ar_time in examples:
                    (tokens, acc), dt = timed(lambda: spec_generate(m, target, inputs, K, steps, args.max_new_tokens, eos, image_id))
                    accepted += acc
                    exact += tokens == ref
                    t_spec, t_ar, n_tok = t_spec + dt, t_ar + ar_time, n_tok + len(tokens)
                    if tokens != ref:
                        i, gap = divergence(target, inputs, ref, tokens)
                        print(f"mismatch at token {i}/{len(ref)} (spec {len(tokens)}), logit gap {gap:.3f}: "
                              f"{processor.tokenizer.decode(ref[max(i - 5, 0) : i + 1])!r} vs {processor.tokenizer.decode(tokens[i : i + 1])!r}")
                acc = torch.tensor(accepted)
                key = f"{bench}/K{K}/steps{steps}"
                log = {
                    f"{key}/accept_len": (acc + 1).float().mean().item(),
                    f"{key}/speedup": t_ar / t_spec,
                    f"{key}/exact_match": exact / len(examples),
                    f"{key}/tokens_per_s": n_tok / t_spec,
                }
                for k in range(K):
                    reached = (acc >= k).sum().item()
                    curves.add_data(bench, steps, K, k + 1, (acc > k).sum().item() / max(reached, 1))
                wandb.log(log)
                wandb.run.summary.update(log)
                print(log, flush=True)
    wandb.log({"cond_accept": curves})
    wandb.finish()


if __name__ == "__main__":
    main()
