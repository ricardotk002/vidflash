"""Benchmark the DREAM drafter (github.com/sai-lab-nyu/dream) on the same benchmarks and metrics as evaluate.py.

DREAM's bundled modeling code targets transformers 4.49, so this runs in its own env (see README).
Two phases so one 40GB A100 suffices: (1) the stock HF model produces the greedy references and
AR timings evaluate.py uses as its baseline, then is freed; (2) DREAM loads and is timed against both
that baseline and its own plain-AR loop (same KV-cache kernels, so that ratio isolates the drafter).
"""
import argparse
import gc
import json
import os

import torch
import wandb
from dream.model.ea_model import EaModel
from dream.model.kv_cache import initialize_past_key_values
from dream.model.utils import evaluate_posterior, initialize_tree, reset_tree_mode, tree_decoding, update_inference_inputs
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

from bench import BENCH, load_pairs, timed
from data import MODEL


def finish(tokens, eos, max_new):
    tokens = tokens[: tokens.index(eos) + 1] if eos in tokens else tokens
    return tokens[:max_new]


@torch.no_grad()
def dream_generate(model, inputs, max_new, eos):
    """DREAM's ea_generate (greedy) without its per-step debug decode and prints, recording accept lengths."""
    input_ids = inputs["input_ids"]
    P, limit = input_ids.shape[1], model.config.max_position_embeddings - model.ea_layer.total_tokens - 10
    model.ea_layer.reset_kv()
    if not hasattr(model, "past_key_values"):
        model.past_key_values, model.past_key_values_data, model.current_length_data = initialize_past_key_values(model.base_model)
    model.current_length_data.zero_()
    reset_tree_mode(model)
    draft_ids, draft, retrieve, tree_mask, tree_pos, *_ = initialize_tree(
        input_ids, model, model.past_key_values, None, model.embed_model, inputs["pixel_values"], inputs["image_sizes"]
    )
    pad, accepted = input_ids.new_full((1, 1), -1), []
    while True:
        model.base_model.model.tree_mask = tree_mask
        logits, hidden, _ = tree_decoding(model, draft.to(input_ids.device), model.past_key_values, tree_pos, input_ids, retrieve)
        candidates = torch.cat((draft, pad), 1)[0, retrieve]
        best, n, sample_p = evaluate_posterior(logits, candidates, None)
        input_ids, draft_ids, draft, retrieve, tree_mask, tree_pos, *_ = update_inference_inputs(
            input_ids, draft_ids, candidates, best, n, retrieve, None, 0,
            model.past_key_values_data, model.current_length_data, model, hidden, sample_p,
        )
        accepted.append(int(n))
        tokens = input_ids[0, P:].tolist()
        if eos in tokens or len(tokens) >= max_new or input_ids.shape[1] > limit:
            return finish(tokens, eos, max_new), accepted


@torch.no_grad()
def dream_ar(model, inputs, max_new, eos):
    for out in model.naive_generate(inputs, max_new_tokens=max_new - 1):
        pass
    return finish(out[0, inputs["input_ids"].shape[1] :].tolist(), eos, max_new)


def first_diff(ref, tokens):
    return next((i for i, (x, y) in enumerate(zip(ref, tokens)) if x != y), min(len(ref), len(tokens)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ea_model", default="HideonBed12138/DREAM-llava-v1.6-vicuna-7b")
    p.add_argument("--bench", nargs="+", default=list(BENCH), choices=[*BENCH, "val"])
    p.add_argument("--val_data", default="data/train.jsonl")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--tree", action="append", default=None, metavar="TOTAL,DEPTH,TOPK",
                   help="draft tree config, repeatable (default: DREAM eval_llava's 60,8,4)")
    p.add_argument("--out", default="results")
    p.add_argument("--project", default="vidflash")
    p.add_argument("--group", default="block-sweep")
    args = p.parse_args()
    trees = [tuple(map(int, t.split(","))) for t in args.tree or ["60,8,4"]]
    torch.manual_seed(0)

    base_path = snapshot_download(MODEL)  # DREAM reads the lm_head straight from local safetensors
    processor = AutoProcessor.from_pretrained(MODEL)
    eos = processor.tokenizer.eos_token_id

    # Phase 1: stock HF greedy decoding, identical to evaluate.py's baseline.
    target = LlavaNextForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    examples = {}
    for bench in args.bench:
        examples[bench] = []
        for image, prompt in load_pairs(bench, processor, args.n, args.val_data):
            inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pt").to("cuda", torch.bfloat16)
            generate = lambda: target.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            if not examples[bench]:
                generate()
            ref, t_hf = timed(generate)
            examples[bench].append(dict(inputs=inputs, ref=ref[0, inputs["input_ids"].shape[1] :].tolist(), t_hf=t_hf))
        print(f"{bench}: HF baseline done ({len(examples[bench])} examples)", flush=True)
    del target
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: DREAM.
    total, depth, topk = trees[0]
    model = EaModel.from_pretrained(
        base_model_path=base_path, ea_model_path=args.ea_model, total_token=total, depth=depth, top_k=topk,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda:0",
    ).eval()

    wandb.init(project=args.project, group=args.group, name="eval-dream", job_type="eval", config=vars(args))
    curves = wandb.Table(columns=["bench", "tree", "slot", "cond_accept"])
    results = {}
    for bench, exs in examples.items():
        first = exs[0]["inputs"]
        dream_ar(model, first, 32, eos)
        for ex in exs:
            ex["ar"], ex["t_ar"] = timed(lambda: dream_ar(model, ex["inputs"], args.max_new_tokens, eos))
        for total, depth, topk in trees:
            model.ea_layer.total_tokens, model.ea_layer.depth, model.ea_layer.top_k = total - 1, depth, topk
            model.ea_layer.init_tree()
            dream_generate(model, first, 32, eos)
            accepted, exact_hf, exact_ar, t_dream, t_hf, t_ar, n_tok = [], 0, 0, 0.0, 0.0, 0.0, 0
            for ex in exs:
                (tokens, acc), dt = timed(lambda: dream_generate(model, ex["inputs"], args.max_new_tokens, eos))
                accepted += acc
                exact_hf += tokens == ex["ref"]
                exact_ar += tokens == ex["ar"]
                t_dream, t_hf, t_ar, n_tok = t_dream + dt, t_hf + ex["t_hf"], t_ar + ex["t_ar"], n_tok + len(tokens)
                if tokens != ex["ref"]:
                    i = first_diff(ex["ref"], tokens)
                    print(f"mismatch vs HF at token {i}/{len(ex['ref'])} (dream {len(tokens)}): "
                          f"{processor.tokenizer.decode(ex['ref'][max(i - 5, 0) : i + 1])!r} vs "
                          f"{processor.tokenizer.decode(tokens[i : i + 1])!r}")
            acc = torch.tensor(accepted)
            key = f"{bench}/dream-t{total}-d{depth}-k{topk}"
            log = {
                f"{key}/accept_len": (acc + 1).float().mean().item(),
                f"{key}/speedup": t_hf / t_dream,
                f"{key}/speedup_vs_dream_ar": t_ar / t_dream,
                f"{key}/exact_match": exact_hf / len(exs),
                f"{key}/exact_match_vs_dream_ar": exact_ar / len(exs),
                f"{key}/tokens_per_s": n_tok / t_dream,
                f"{key}/hf_tokens_per_s": sum(len(e["ref"]) for e in exs) / t_hf,
                f"{key}/dream_ar_tokens_per_s": sum(len(e["ar"]) for e in exs) / t_ar,
            }
            for k in range(depth):
                reached = (acc >= k).sum().item()
                curves.add_data(bench, f"t{total}-d{depth}-k{topk}", k + 1, (acc > k).sum().item() / max(reached, 1))
            wandb.log(log)
            wandb.run.summary.update(log)
            results |= log
            print(log, flush=True)
    wandb.log({"cond_accept": curves})
    wandb.finish()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "dream.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
