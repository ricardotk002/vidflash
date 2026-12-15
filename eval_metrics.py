"""Measure vidflash speculative decoding against plain autoregressive decoding,
on the same prompts and with the same metrics as DREAM's
dream/evaluation/eval_metrics.py, so the two tables can be read side by side.

What is shared with DREAM's script, to keep the comparison fair:
  * benchmark discovery (--datasets-dir with the same file patterns, or
    --data-file), image decoding, prompt construction (chat template, text_first)
  * sampling: drop rows without an image, shuffle with seed 42, take the first
    --num-samples (plus --warmup extra rows from the first benchmark, run and not
    counted), so the counted prompts are the ones DREAM was measured on
  * the AR baseline: one target forward per token after the prefill, as in
    DREAM's naive_generate, timed from the start of the prefill
  * the metrics, computed by the same summarize(): end-to-end and decode-only
    speedup, tokens per step (tau), tokens/s, exact match with AR, and the
    fraction of prompt positions the drafter sees
Decoding is greedy only (DREAM's --temperature 0).

Each SD setting is one drafter checkpoint, a number of flow-map steps and a
choice of which prompt positions the drafter may read:
  trained  as the checkpoint was trained (text variant: no image positions)
  visible  every prompt position, image positions included
  hidden   no image positions
All settings of one sample share its AR run. --verify-k K' adds, per checkpoint,
settings that verify only the first K' of its K draft slots (label .../s1/vK').

Besides DREAM's metrics, each setting in summary.json has the per-slot acceptance
P(slot k accepted | slots before it accepted) ("slot_accept"), the histogram of
accepted drafts per round ("accept_hist", index = accepted count) and a bootstrap
95% CI of tau over prompts ("tau_ci95").

    python eval_metrics.py \
        --base-model-path /path/to/llava-v1.6-vicuna-7b-hf \
        --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
        --datasets-dir /path/to/datasets /path/to/bench --num-samples 50
"""
import argparse
import base64
import glob
import io
import json
import os
import time
from contextlib import nullcontext

import torch
from datasets import load_dataset
from flashmap import FlashMapDraftModel
from PIL import Image
from transformers import AutoProcessor, DynamicCache, LlavaNextForConditionalGeneration

from data import MODEL
import shared_splits
from model import Drafter
from vision_bridge import VisionBridge

# --- Shared with dream/evaluation/eval_metrics.py; keep in sync. -------------

SCIENCEQA_TEST = (
    "hf://datasets/derek-thomas/ScienceQA/data/"
    "test-00000-of-00001-f0e719df791966ff.parquet"
)
BENCHMARK_FILES = {
    "scienceqa": ["ScienceQA/data/test-*.parquet", "ScienceQA/**/test*.parquet"],
    "chartqa": ["ChartQA/data/test-*.parquet", "ChartQA/**/test*.parquet"],
    "mathvista": ["MathVista/data/test-00001-of-00002*.parquet", "MathVista/**/test-*.parquet"],
    "ocrbench": ["OCRBench-v2/data/test-00000-of-00011*.parquet", "OCRBench*/**/test-*.parquet"],
    "mmt": ["processed_data/test.jsonl", "**/processed_data/*test*.jsonl", "mmt.parquet"],
    "seed": ["processed_seed_data/test.jsonl", "processed_seed_data/seed_test.jsonl",
             "**/processed_seed_data/*test*.jsonl", "seed.parquet"],
    "llava_wild": ["llava-bench-in-the-wild/data/train-*.parquet", "llava-bench-in-the-wild/**/*.parquet"],
}
# The five the plan evaluates, in BENCHMARK_FILES order: the first one also gives
# the warmup rows, so keeping scienceqa first keeps its counted prompts as before.
DEFAULT_BENCHMARKS = ["scienceqa", "chartqa", "ocrbench", "mmt", "llava_wild"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")


def find_benchmarks(roots, names):
    found = {}
    for name in names:
        for root, pattern in ((r, p) for r in roots for p in BENCHMARK_FILES[name]):
            files = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
            if files:
                found[name] = (files, os.path.dirname(os.path.dirname(files[0])))
                break
        print(f"{name:<10} " + (", ".join(found[name][0]) if name in found else "NOT FOUND"), flush=True)
    return found


def to_image(value):
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, bytes):
        value = Image.open(io.BytesIO(value))
    elif isinstance(value, str):
        value = Image.open(io.BytesIO(base64.b64decode(value.replace("\n", "") + "===")))
    return value.convert("RGB")


def load_samples(files, count):
    kind = "parquet" if files[0].endswith(".parquet") else "json"
    ds = load_dataset(kind, data_files=files, split="train")
    ds = ds.filter(lambda image: image is not None, input_columns="image")
    ds = ds.shuffle(seed=42)
    return ds.select(range(min(count, len(ds))))


def row_image(row, folder):
    value = row.get("decoded_image") or row["image"]
    if isinstance(value, str) and value.lower().endswith(IMAGE_EXTS):
        value = Image.open(os.path.join(folder, value))
    return to_image(value)


def to_messages(row):
    if "conversation" in row:
        return [row["conversation"][0]]
    question = row["question"] if row.get("question") is not None else row["query"]
    content = [{"type": "image"}, {"type": "text", "text": question}]
    if row.get("text_first"):
        content.reverse()
    return [{"role": "user", "content": content}]


def summarize(records, labels):
    def total(get, key):
        return sum(get(r)[key] for r in records)

    def rate(get, tokens, seconds):
        return total(get, tokens) / total(get, seconds) if total(get, seconds) else 0.0

    ar = lambda r: r["ar"]
    ar_rate, ar_dec = rate(ar, "count", "time"), rate(ar, "decode_tokens", "decode_time")
    summary = {"samples": len(records), "ar_tokens_per_sec": ar_rate, "sd": {}}
    for label in labels:
        sd = lambda r: r["sd"][label]
        sd_rate, sd_dec = rate(sd, "count", "time"), rate(sd, "decode_tokens", "decode_time")
        summary["sd"][label] = {
            "sd_tokens_per_sec": sd_rate,
            "speedup_end_to_end": sd_rate / ar_rate,
            "speedup_decode_only": sd_dec / ar_dec if ar_dec else None,
            "tokens_per_step": total(sd, "raw_count") / total(sd, "steps"),
            "exact_match_rate": sum(sd(r)["match"] for r in records) / len(records),
            "draft_prompt_fraction": total(sd, "draft_prompt_len") / total(sd, "prompt_len"),
        }
    return summary


def overview(results, average, labels):
    names = list(results)
    head = f"{'setting':<34}" + "".join(f"{n[:11]:>14}" for n in names) + f"{'average':>14}"
    rows = ["Speedup / tau", head]
    for label in labels:
        cells = [results[n]["sd"][label] for n in names] + [average[label]]
        rows.append(f"{label:<34}" + "".join(
            f"{c['speedup_end_to_end']:>8.2f}x{c['tokens_per_step']:>5.2f}" for c in cells))
    return "\n".join(rows)


def table(summary):
    rows = [f"AR: {summary['ar_tokens_per_sec']:.1f} tokens/s over {summary['samples']} samples",
            f"{'setting':<34}{'speedup':>9}{'tau':>7}{'tok/s':>8}{'match':>7}{'draft prompt':>14}"]
    for label, m in summary["sd"].items():
        rows.append(f"{label:<34}{m['speedup_end_to_end']:>8.2f}x{m['tokens_per_step']:>7.2f}"
                    f"{m['sd_tokens_per_sec']:>8.1f}{m['exact_match_rate']:>7.0%}"
                    f"{m['draft_prompt_fraction']:>14.0%}")
    return "\n".join(rows)

# --- vidflash ------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", default=MODEL, help="LLaVA-1.6 folder or Hugging Face ID")
    p.add_argument("--ckpt", nargs="+", required=True, help="vidflash drafter folders or Hugging Face IDs")
    p.add_argument("--steps", type=int, nargs="+", default=[1], help="Flow-map steps per draft")
    p.add_argument("--verify-k", type=int, nargs="+", default=[],
                   help="Extra settings per checkpoint that verify only the first K' draft slots")
    p.add_argument("--bridge", nargs="+", default=[], metavar="DRAFTER=SPEC",
                   help="Extra settings with image entries from a vision bridge (vision_bridge.py) for the "
                        "drafter named DRAFTER (its folder name). SPEC is a bridge folder, or "
                        "e0[:pool[:premap]] for the untrained copy of the target's encoder (E0), "
                        "e.g. vidflash-text-K8=e0 or vidflash-text-K8=checkpoints/e1b-text-K8/bridge")
    p.add_argument("--image-positions", nargs="+", default=["trained"], choices=["trained", "visible", "hidden"],
                   help="Which prompt positions the drafter reads (see module docstring)")
    p.add_argument("--data-file", nargs="+", default=[SCIENCEQA_TEST])
    p.add_argument("--datasets-dir", nargs="+",
                   help="Folders with the benchmarks, searched in order; overrides --data-file")
    p.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS, choices=list(BENCHMARK_FILES))
    p.add_argument("--split", help="A shared-splits file (e.g. /scratch/ka3658/vidflash/splits/v1/dev.jsonl or "
                                    "test.jsonl): its rows, as released and in file order, grouped by `dataset`; "
                                    "overrides --data-file/--datasets-dir")
    p.add_argument("--split-datasets", nargs="+", help="With --split: only these `dataset` values")
    p.add_argument("--num-samples", type=int, default=None,
                   help="Per data file (default 100); with --split, the first N rows of each dataset (default all)")
    p.add_argument("--warmup", type=int, default=3,
                   help="Extra samples from the first data file, run first and not counted")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
                   help="Target and drafter dtype (DREAM's script uses float16)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default="results/vidflash_eval")
    return p.parse_args()


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def ar_generate(target, inputs, max_new, eos):
    """Greedy decoding with one target forward per token, like DREAM's naive_generate
    (which also stops once it has more than max_new tokens). Yields after each token."""
    cache = DynamicCache()
    out = target(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
    tokens = []
    while True:
        token = out.logits[:, -1:].argmax(-1)
        out = target(input_ids=token, past_key_values=cache, use_cache=True)
        tokens.append(token.item())
        yield tokens
        if tokens[-1] == eos or len(tokens) > max_new:
            return


@torch.no_grad()
def sd_generate(d, target, inputs, max_new, eos, visible, accepted, bridge=None):
    """Greedy speculative decoding with drafter d, verifying its first d.verify_k
    draft slots. Yields after each verification round, like DREAM's ea_generate,
    the raw tokens so far: they may run past EOS or max_new, and run() trims them.
    Appends each round's accepted count to `accepted`. With a vision bridge, its image
    entries are computed from the prefill and written after the features (timed)."""
    K, P = d.verify_k, inputs["input_ids"].shape[1]
    with d.m.target_features(target) as feats, (bridge.capture(target) if bridge else nullcontext()) as get:
        cache = DynamicCache()
        out = target(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens = [out.logits[0, -1].argmax().item()]
        d.write(feats(), visible)  # clears the image tail, so write_image comes after
        if bridge:
            entries, positions = get(inputs["input_ids"])
            d.write_image(entries, positions, bridge.bias_for(entries.shape[1]))
        if tokens[-1] == eos:  # nothing to draft; count the prefill as the one step
            yield tokens
            return
        while True:
            draft = d.draft(P + len(tokens) - 1, tokens[-1])[:, :K]
            out = target(input_ids=torch.cat([draft.new_tensor([[tokens[-1]]]), draft], 1),
                         past_key_values=cache, use_cache=True)
            d.commit(feats())
            x = torch.cat([draft[0], out.logits[0].argmax(-1)]).tolist()
            n = next((i for i in range(K) if x[i] != x[K + i]), K)
            new = x[:n] + [x[K + n]]
            tokens += new
            accepted.append(n)
            if n < K:  # transformers 4.x reads crop(0) as "keep 0 tokens"
                cache.crop(-(K - n))
            # The cache holds every token but the newest, which is the next anchor.
            assert cache.get_seq_length() == P + len(tokens) - 1, "target cache out of step"
            yield tokens
            if eos in new or len(tokens) >= max_new:
                return


@torch.no_grad()
def tie_gap(target, inputs, ar_tokens, sd_tokens, i):
    """Where SD first differs from AR (position i): the target's logit for AR's token
    minus its logit for SD's, from one plain forward over the prompt and AR's first i
    tokens. A gap near 0 is a near-tie that rounding can flip (bf16 batched verify vs
    one-token AR); a large gap would point to a bug. None if SD stopped early."""
    if i >= len(ar_tokens) or i >= len(sd_tokens):
        return None
    ids = torch.cat([inputs["input_ids"], inputs["input_ids"].new_tensor([ar_tokens[:i]])], 1)
    logits = target(**dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids)), logits_to_keep=1).logits[0, -1]
    return (logits[ar_tokens[i]] - logits[sd_tokens[i]]).float().item()


def run(generate, args, eos_id):
    """Time one generation, as DREAM's run(): the first yield marks the end of the
    first step, whose tokens and time the decode-only rate leaves out."""
    steps, first_time, first_len = 0, 0.0, 0
    sync(args.device)
    start = time.perf_counter()
    for tokens in generate:
        steps += 1
        if steps == 1:
            sync(args.device)
            first_time = time.perf_counter() - start
            first_len = len(tokens)
    sync(args.device)
    total_time = time.perf_counter() - start

    raw = list(tokens)
    tokens = raw[:args.max_new_tokens]
    if eos_id in tokens:
        tokens = tokens[:tokens.index(eos_id) + 1]
    return {
        "tokens": tokens,
        "raw_count": len(raw),
        "steps": steps,
        "time": total_time,
        "decode_tokens": max(len(tokens) - first_len, 0),
        "decode_time": total_time - first_time,
    }


def visibility(mode, variant, input_ids, image_id):
    if mode == "trained":
        mode = "hidden" if variant == "text" else "visible"
    if mode == "hidden":
        return input_ids[0] != image_id
    return torch.ones_like(input_ids[0], dtype=torch.bool)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.split:
        # Shared splits: every row as released, file order, one group per dataset. The
        # warmup reruns the first rows of the first group, uncounted, so all rows count.
        args.split_sha256 = shared_splits.verify(args.split)
        print(f"split {args.split} sha256 {args.split_sha256}", flush=True)
        benchmarks = {}
        for row in shared_splits.load(args.split):
            if not args.split_datasets or row["dataset"] in args.split_datasets:
                benchmarks.setdefault(row["dataset"], ("split", []))[1].append(row)
        if not benchmarks:
            raise SystemExit(f"No rows of {args.split_datasets} in {args.split}")
        print(", ".join(f"{k}: {len(v[1])}" for k, v in benchmarks.items()), flush=True)
    elif args.datasets_dir:
        benchmarks = find_benchmarks(args.datasets_dir, args.benchmarks)
        if not benchmarks:
            raise SystemExit(f"No benchmark files found under {args.datasets_dir}")
    else:
        benchmarks = {os.path.splitext(os.path.basename(f))[0]: ([f], os.path.dirname(f))
                      for f in args.data_file}

    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    processor = AutoProcessor.from_pretrained(args.base_model_path)
    target = LlavaNextForConditionalGeneration.from_pretrained(
        args.base_model_path, dtype=dtype, device_map=args.device).eval()
    drafters = {}
    for ckpt in args.ckpt:
        m = FlashMapDraftModel.from_pretrained(ckpt, dtype=dtype).to(args.device).eval()
        m.check_target(target)
        drafters[os.path.basename(ckpt.rstrip("/"))] = m
    bridges = {}  # drafter name -> {tag: bridge}
    for spec in args.bridge:
        name, _, src = spec.partition("=")
        if name not in drafters:
            raise SystemExit(f"--bridge {spec}: no drafter named {name!r} in --ckpt ({', '.join(drafters)})")
        m = drafters[name]
        if src.split(":")[0] == "e0":
            parts = src.split(":") + [None, None]
            pool, premap = parts[1] or "none", parts[2] or "raw"
            bridge, tag = VisionBridge.from_target(target, m, 0, pool, premap), src.replace(":", "-")
        else:
            bridge, tag = VisionBridge.from_pretrained(src, target, m), os.path.basename(src.rstrip("/"))
            if tag == "bridge":  # checkpoints/<run>/bridge -> <run>
                tag = os.path.basename(os.path.dirname(src.rstrip("/")))
        bridges.setdefault(name, {})[tag] = bridge.to(device=m.device, dtype=m.dtype).eval()
    # (label, drafter name, steps, image positions, verified slots, bridge tag); a mode that
    # equals the checkpoint's trained one (vision drafter + visible) is run once,
    # as trained, and K' = K is the full block.
    settings = []
    for name, m in drafters.items():
        K = m.config.block_size
        trained = "hidden" if m.config.variant == "text" else "visible"
        modes = dict.fromkeys("trained" if mode == trained else mode for mode in args.image_positions)
        for vk in sorted(set(args.verify_k)):
            if vk > K:
                print(f"note: skipping --verify-k {vk} for {name}: above its block size {K}", flush=True)
            elif vk == K:
                print(f"note: --verify-k {vk} for {name} is its full block, run once without /v{vk}", flush=True)
        vks = [K] + [vk for vk in sorted(set(args.verify_k)) if vk < K]
        for tag in [None, *bridges.get(name, {})]:
            settings += [(f"{name}" + (f"+{tag}" if tag else "") + f"/s{steps}" + ("" if vk == K else f"/v{vk}")
                          + ("" if mode == "trained" else f"/{mode}"), name, steps, mode, vk, tag)
                         for vk in vks for steps in args.steps for mode in modes]

    results = {}
    for n, (name, (files, folder)) in enumerate(benchmarks.items()):
        print(f"=== {name}", flush=True)
        results[name] = evaluate(target, processor, drafters, bridges, files, folder, settings, args,
                                 args.warmup if n == 0 else 0, os.path.join(args.out_dir, name))
        print(table(results[name]), flush=True)

    labels = [s[0] for s in settings]
    average = {label: {key: sum(r["sd"][label][key] for r in results.values()) / len(results)
                       for key in ("speedup_end_to_end", "tokens_per_step")}
               for label in labels}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"benchmarks": results, "average": average, "config": vars(args)}, f, indent=2)
    print(overview(results, average, labels))
    bad = [f"{b}: {label} {r['sd'][label]['exact_match_rate']:.0%}" for b, r in results.items()
           for label in labels if r["sd"][label]["exact_match_rate"] < 1]
    print("EXACT MATCH FAILED (greedy SD must reproduce AR): " + "; ".join(bad) if bad
          else "exact match: 100% for every setting")


def evaluate(target, processor, drafters, bridges, files, folder, settings, args, warmup, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    eos_id, image_id = processor.tokenizer.eos_token_id, target.config.image_token_id
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    split = files == "split"
    if split:  # folder holds the rows
        rows = folder[: args.num_samples]
        samples = rows[:warmup] + rows
    else:
        samples = load_samples(files, (args.num_samples or 100) + warmup)
    if len(samples) <= warmup:
        raise SystemExit(f"Only {len(samples)} usable samples in {files}")

    # Build the prompts first: the drafters' buffers are sized for the longest one.
    prompts = []
    for row in samples:
        if split:
            text, img = shared_splits.prompt(processor, row), shared_splits.image(row)
        else:
            text = processor.apply_chat_template(to_messages(row), add_generation_prompt=True)
            img = row_image(row, folder)
        prompts.append(processor(images=img, text=text, return_tensors="pt"))
    K = max(m.config.block_size for m in drafters.values())
    length = max(p["input_ids"].shape[1] for p in prompts) + args.max_new_tokens + 2 * K + 2
    built = {}
    for label, name, steps, _, vk, tag in settings:
        m = drafters[name]
        if (name, steps, vk, tag) not in built:
            # The image tail is sized for the largest image here, so CUDA graphs keep one shape.
            n_image = max(bridges[name][tag].max_entries(p["image_sizes"]) for p in prompts) if tag else 0
            built[name, steps, vk, tag] = Drafter(m, E, W, m.config.block_size, steps, length,
                                                  verify_k=vk, n_image=n_image)

    records = []
    with open(os.path.join(out_dir, "samples.jsonl"), "w") as f:
        for i, inputs in enumerate(prompts):
            inputs = inputs.to(args.device, target.dtype)
            prompt_len = inputs["input_ids"].shape[1]
            ar = run(ar_generate(target, inputs, args.max_new_tokens, eos_id), args, eos_id)
            sds = {}
            for label, name, steps, mode, vk, tag in settings:
                d, accepted = built[name, steps, vk, tag], []
                bridge = bridges[name][tag] if tag else None
                visible = visibility(mode, d.m.config.variant, inputs["input_ids"], image_id)
                sds[label] = run(sd_generate(d, target, inputs, args.max_new_tokens, eos_id, visible, accepted, bridge),
                                 args, eos_id)
                sds[label].update(draft_prompt_len=int(visible.sum()), prompt_len=prompt_len, accepted=accepted)
            if i < warmup:
                continue

            def describe(result):
                tokens = result.pop("tokens")
                return {**result, "count": len(tokens),
                        "text": processor.tokenizer.decode(tokens, skip_special_tokens=True)}, tokens

            record = {"id": i - warmup, "sd": {}}
            if split:  # join results to rows by uid (handoff, section 3)
                record.update(uid=samples[i]["uid"], dataset=samples[i]["dataset"])
            ar_desc, ar_tokens = describe(ar)
            for key, sd in sds.items():
                desc, tokens = describe(sd)
                diff = next((j for j, (a, b) in enumerate(zip(ar_tokens, tokens)) if a != b), None)
                if diff is None and len(ar_tokens) != len(tokens):
                    diff = min(len(ar_tokens), len(tokens))
                record["sd"][key] = {**desc, "match": diff is None, "first_diff": diff,
                                     "diff_gap": None if diff is None else tie_gap(target, inputs, ar_tokens, tokens, diff)}
            record["ar"] = ar_desc
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            line = "  ".join(f"{k}: {v['time']:.2f}s tau {v['raw_count'] / v['steps']:.2f}"
                             for k, v in record["sd"].items())
            print(f"[{len(records)}/{len(prompts) - warmup}] AR {ar_desc['time']:.2f}s  {line}", flush=True)

    summary = summarize(records, [s[0] for s in settings])
    for label, name, steps, _, vk, tag in settings:
        m, sd = summary["sd"][label], [r["sd"][label] for r in records]
        # Of the rounds that reached draft slot k, the share that accepted it.
        acc = torch.tensor([n for r in sd for n in r["accepted"]], dtype=torch.long)
        m["block_size"], m["verify_k"], m["bridge"] = built[name, steps, vk, tag].K, vk, tag
        m["slot_accept"] = [((acc > k).sum() / (acc >= k).sum().clamp_min(1)).item() for k in range(vk)]
        m["accept_hist"] = torch.bincount(acc, minlength=vk + 1).tolist()
        # Bootstrap over prompts: tau of 1000 resamples, 2.5th and 97.5th percentiles.
        raw, n_steps = (torch.tensor([r[k] for r in sd], dtype=torch.float64) for k in ("raw_count", "steps"))
        idx = torch.randint(len(sd), (1000, len(sd)), generator=torch.Generator().manual_seed(0))
        taus = raw[idx].sum(1) / n_steps[idx].sum(1)
        m["tau_ci95"] = torch.quantile(taus, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        gaps = [abs(r["diff_gap"]) for r in sd if r.get("diff_gap") is not None]
        m["mismatch_max_gap"] = max(gaps) if gaps else None  # near 0: rounding ties, not a bug
        if m["exact_match_rate"] < 1:
            ids = [r["id"] for r in records if not r["sd"][label]["match"]]
            print(f"WARNING: {label} differs from AR on samples {ids} (greedy SD must match AR); "
                  f"largest logit gap at the first difference {m['mismatch_max_gap']}", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({**summary, "data_files": args.split if split else files}, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
