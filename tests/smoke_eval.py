"""CPU smoke test for eval_metrics.py on the tiny fixtures (tests/build_tiny.py):

  1. the CLI end to end: text and vision drafters at K16 and K8, --verify-k 4 8 16,
     the tiny bench.parquet laid out as the llava_wild benchmark under --datasets-dir;
  2. the same in process with an oracle drafter (the AR tokens, cut at a random slot),
     so rounds accept several drafts and the K' truncation, cache crop and bonus
     token are exercised: random tiny drafters accept almost nothing;
  3. --bridge: the CLI with E0 and pooled E0 bridges (labels, exact match), and in
     process with a drafter whose drafts depend on its context, that sd_generate's
     image entries reach the draft (logits change) and a -inf bias removes them;
  4. --split: a fake shared-splits release (image-file and base64-line rows,
     SHA256SUMS): rows in file order per dataset, all counted, uid in samples.jsonl,
     sha256 logged; a changed file and a missing image stop the run.

Checks summary.json: every expected setting, exact match 100%, tau <= K'+1,
len(slot_accept) == K', accept_hist sums to the rounds, tau_ci95 brackets tau,
K'=16 skipped for K8. Exits nonzero on failure.

    HF_HUB_OFFLINE=1 python tests/smoke_eval.py
"""
import json
import os
import random
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
import build_tiny  # noqa: E402

TINY = os.environ.get("VIDFLASH_TINY", "/private/tmp/claude-501/s/567455703468/scratchpad/tiny")
CKPTS = ["vidflash-text-K16", "vidflash-vision-K16", "vidflash-text-K8", "vidflash-vision-K8"]
EXPECTED = {  # label -> K'
    "vidflash-text-K16/s1": 16, "vidflash-text-K16/s1/v4": 4, "vidflash-text-K16/s1/v8": 8,
    "vidflash-vision-K16/s1": 16, "vidflash-vision-K16/s1/v4": 4, "vidflash-vision-K16/s1/v8": 8,
    "vidflash-text-K8/s1": 8, "vidflash-text-K8/s1/v4": 4,
    "vidflash-vision-K8/s1": 8, "vidflash-vision-K8/s1/v4": 4,
}
failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)
        print("FAIL", msg, flush=True)


def args(out, datasets, max_new):
    return ["--base-model-path", f"{TINY}/target", "--ckpt", *[f"{TINY}/{c}" for c in CKPTS],
            "--verify-k", "4", "8", "16", "--datasets-dir", datasets, "--benchmarks", "llava_wild",
            "--num-samples", "2", "--warmup", "1", "--max-new-tokens", str(max_new),
            "--dtype", "float32", "--device", "cpu", "--out-dir", out]


def verify(out, name, min_tau=None):
    path = f"{out}/summary.json"
    check(os.path.exists(path), f"{name}: no {path}")
    if not os.path.exists(path):
        return
    sd = json.load(open(path))["benchmarks"]["llava_wild"]["sd"]
    check(set(sd) == set(EXPECTED), f"{name}: settings {sorted(sd)} != {sorted(EXPECTED)}")
    samples = [json.loads(line) for line in open(f"{out}/llava_wild/samples.jsonl")]
    for label, vk in EXPECTED.items():
        m = sd.get(label)
        if m is None:
            continue
        tau, (lo, hi) = m["tokens_per_step"], m["tau_ci95"]
        rounds = sum(len(s["sd"][label]["accepted"]) for s in samples)
        check(m["exact_match_rate"] == 1.0, f"{name} {label}: exact match {m['exact_match_rate']}")
        check(m["verify_k"] == vk, f"{name} {label}: verify_k {m['verify_k']} != {vk}")
        check(tau <= vk + 1, f"{name} {label}: tau {tau} > {vk + 1}")
        check(len(m["slot_accept"]) == vk, f"{name} {label}: {len(m['slot_accept'])} slots != {vk}")
        check(len(m["accept_hist"]) == vk + 1 and sum(m["accept_hist"]) == rounds,
              f"{name} {label}: accept_hist {m['accept_hist']} vs {rounds} rounds")
        check(lo - 1e-9 <= tau <= hi + 1e-9, f"{name} {label}: tau {tau} outside {lo, hi}")
        check(all(max(s["sd"][label]["accepted"], default=0) <= vk for s in samples),
              f"{name} {label}: a round accepted more than {vk}")
        if min_tau:
            check(tau >= min_tau, f"{name} {label}: oracle tau {tau} < {min_tau}")
        print(f"  {label:<28} tau {tau:5.2f} ci [{lo:.2f}, {hi:.2f}] hist {m['accept_hist']}")


def oracle(out, datasets):
    """Run main() in process with Drafter.draft returning the AR continuation,
    correct up to a random slot and wrong after it."""
    import eval_metrics as em
    import model

    ar, prompt_len, rng = [], [0], random.Random(0)
    ar_generate = em.ar_generate

    def ar_record(*a, **k):
        for tokens in ar_generate(*a, **k):
            ar[:] = tokens
            yield tokens

    write = model.Drafter.write

    def write_len(self, feats, visible):
        prompt_len[0] = feats.shape[1]
        return write(self, feats, visible)

    def draft(self, a, anchor):
        t, cut = a - prompt_len[0] + 1, rng.randint(0, self.K)
        right = [ar[t + i] if t + i < len(ar) else 0 for i in range(self.K)]
        x = [tok if i < cut else (tok + 1) % self.W.shape[0] for i, tok in enumerate(right)]
        return torch.tensor([x], device=self.E.device)

    saved = em.ar_generate, model.Drafter.write, model.Drafter.draft
    em.ar_generate, model.Drafter.write, model.Drafter.draft = ar_record, write_len, draft
    sys.argv = ["eval_metrics.py", *args(out, datasets, 48)]
    try:
        em.main()
    finally:  # later checks use the real drafter
        em.ar_generate, model.Drafter.write, model.Drafter.draft = saved


def strong(m):
    """A copy whose drafts depend clearly on its context: open AdaLN gates, larger head
    (as tests/smoke_bridge.py)."""
    from flashmap.modeling_flashmap import FlashMapAdaLayerNorm
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, FlashMapAdaLayerNorm):
                mod.linear.bias[2 * m.config.hidden_size:] = 1
        m.head.weight *= 50
    return m


def bridge_cli(out, datasets):
    names = ["vidflash-text-K8", "vidflash-vision-K16"]
    cmd = [sys.executable, os.path.join(HERE, "eval_metrics.py"), "--base-model-path", f"{TINY}/target",
           "--ckpt", *[f"{TINY}/{c}" for c in names], "--bridge", "vidflash-text-K8=e0",
           "vidflash-text-K8=e0:2x2:norm", "vidflash-vision-K16=e0:base", "--verify-k", "4",
           "--datasets-dir", datasets, "--benchmarks", "llava_wild", "--num-samples", "2", "--warmup", "1",
           "--max-new-tokens", "16", "--dtype", "float32", "--device", "cpu", "--out-dir", out]
    p = subprocess.run(cmd, cwd=HERE, env={**os.environ, "HF_HUB_OFFLINE": "1"}, capture_output=True, text=True)
    check(p.returncode == 0, f"bridge CLI exited {p.returncode}: {p.stderr[-2000:]}")
    if p.returncode:
        return
    sd = json.load(open(f"{out}/summary.json"))["benchmarks"]["llava_wild"]["sd"]
    want = {f"{n}{b}/s1{v}" for n, b in [("vidflash-text-K8", ""), ("vidflash-text-K8", "+e0"),
                                          ("vidflash-text-K8", "+e0-2x2-norm"), ("vidflash-vision-K16", ""),
                                          ("vidflash-vision-K16", "+e0-base")] for v in ("", "/v4")}
    check(set(sd) == want, f"bridge CLI settings {sorted(sd)} != {sorted(want)}")
    for label, m in sd.items():
        check(m["exact_match_rate"] == 1.0, f"bridge CLI {label}: exact match {m['exact_match_rate']}")
        check(m["bridge"] == (label.split("+")[1].split("/")[0] if "+" in label else None),
              f"bridge CLI {label}: bridge key {m['bridge']}")
    print(f"  bridge CLI: {len(sd)} settings, all exact")


def bridge_inproc():
    """First-round draft logits of a context-sensitive drafter: with E0 image entries
    they differ from without; with a -inf bias they are equal. Full decoding with the
    bridge still matches AR."""
    import eval_metrics as em
    from flashmap import FlashMapDraftModel
    from transformers import AutoProcessor, DynamicCache, LlavaNextForConditionalGeneration
    from model import Drafter
    from vision_bridge import VisionBridge

    proc = AutoProcessor.from_pretrained(f"{TINY}/target")
    target = LlavaNextForConditionalGeneration.from_pretrained(f"{TINY}/target", dtype=torch.float32).eval()
    m = strong(FlashMapDraftModel.from_pretrained(f"{TINY}/vidflash-text-K8").eval())
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    row = em.load_samples([f"{TINY}/bench.parquet"], 1)[0]
    text = proc.apply_chat_template(em.to_messages(row), add_generation_prompt=True)
    inputs = proc(images=em.row_image(row, TINY), text=text, return_tensors="pt")
    visible = em.visibility("trained", "text", inputs["input_ids"], target.config.image_token_id)
    eos = proc.tokenizer.eos_token_id
    bridge = VisionBridge.from_target(target, m, 0, "none", "raw").eval()
    n_image = bridge.max_entries(inputs["image_sizes"])
    out = {}
    m.head.register_forward_hook(lambda mod, a, o: out.__setitem__("h", o))

    def first_logits(use_bridge, kill=False):
        d = Drafter(m, E, W, 8, 1, inputs["input_ids"].shape[1] + 64, n_image=n_image)
        if kill:
            bridge.bias.data.fill_(float("-inf"))
        gen = em.sd_generate(d, target, inputs, 32, eos, visible, [], bridge if use_bridge else None)
        next(gen)  # one round
        bridge.bias.data.zero_()
        n_img = int(torch.isfinite(d.tail).sum()) // max(len(d.tail), 1) if use_bridge and not kill else 0
        return out["h"].clone(), n_img

    base, _ = first_logits(False)
    with_img, n_img = first_logits(True)
    killed, _ = first_logits(True, kill=True)
    check(n_img > 0, "bridge: no finite image-tail entries after sd_generate")
    check((with_img - base).abs().max() > 1e-4, "bridge: image entries did not change the draft logits")
    check(torch.allclose(killed, base, atol=1e-6), "bridge: -inf bias does not equal no bridge")
    ar = list(em.ar_generate(target, inputs, 32, eos))[-1]
    d = Drafter(m, E, W, 8, 1, inputs["input_ids"].shape[1] + 64, n_image=n_image)
    sd = list(em.sd_generate(d, target, inputs, 32, eos, visible, [], bridge))[-1]
    trim = lambda t: t[: t.index(eos) + 1] if eos in t else t[:32]
    check(trim(sd)[: len(ar)] == ar[: len(trim(sd))], "bridge: SD with image entries differs from AR")
    i = len(ar) // 2
    other = (ar[i] + 1) % W.shape[0]
    same = em.tie_gap(target, inputs, ar, ar, i)
    worse = em.tie_gap(target, inputs, ar, ar[:i] + [other], i)
    check(same == 0.0, f"tie_gap with equal tokens {same} != 0")
    check(worse is not None and worse > 0, f"tie_gap vs a non-argmax token {worse} not > 0 (AR is greedy)")
    check(em.tie_gap(target, inputs, ar, ar[:i], i) is None, "tie_gap past the shorter sequence is not None")
    print(f"  tie_gap: equal 0, vs non-argmax token {worse:.3g}")
    print(f"  bridge in process: {n_img} image entries, max logit change "
          f"{(with_img - base).abs().max():.3g}, -inf bias diff {(killed - base).abs().max():.1e}")


def fake_release(root):
    """dev.jsonl like splits/v1: mix665k rows with image files, chartqa rows with the
    image as base64 on a line of a JSONL file (image_line)."""
    import base64
    import hashlib
    os.makedirs(f"{root}/images", exist_ok=True)
    rows, lines = [], []
    for i in range(4):
        src = f"{TINY}/images/{i}.png"
        if i < 2:
            os.symlink(src, f"{root}/images/{i}.png")
            rows.append({"uid": f"mix-{i}", "dataset": "mix665k", "prompt": f"Describe picture {i}.",
                         "image_root": "RELEASE", "image": f"images/{i}.png"})
        else:
            lines.append(json.dumps({"image": base64.b64encode(open(src, "rb").read()).decode()}))
            rows.append({"uid": f"chart-{i}", "dataset": "chartqa", "prompt": f"What does chart {i} show?",
                         "image_root": "RELEASE", "image": "bench_images.jsonl", "image_line": len(lines) - 1})
    open(f"{root}/bench_images.jsonl", "w").write("\n".join(lines) + "\n")
    with open(f"{root}/dev.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    digest = hashlib.sha256(open(f"{root}/dev.jsonl", "rb").read()).hexdigest()
    open(f"{root}/SHA256SUMS", "w").write(f"{digest}  dev.jsonl\n")
    return rows, digest


def split_run(root, out, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "eval_metrics.py"), "--base-model-path", f"{TINY}/target",
           "--ckpt", f"{TINY}/vidflash-text-K8", "--bridge", "vidflash-text-K8=e0", "--split", f"{root}/dev.jsonl",
           "--warmup", "1", "--max-new-tokens", "12", "--dtype", "float32", "--device", "cpu", "--out-dir", out, *extra]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "VIDFLASH_SPLIT_ROOTS": json.dumps({"RELEASE": root})}
    return subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)


def split_check(tmp):
    root = f"{tmp}/release"
    rows, digest = fake_release(root)
    p = split_run(root, f"{tmp}/split")
    check(p.returncode == 0, f"--split exited {p.returncode}: {p.stderr[-2000:]}")
    if p.returncode == 0:
        summary = json.load(open(f"{tmp}/split/summary.json"))
        check(list(summary["benchmarks"]) == ["mix665k", "chartqa"], f"--split groups {list(summary['benchmarks'])}")
        check(summary["config"].get("split_sha256") == digest, "--split: sha256 not logged in summary config")
        for ds in ("mix665k", "chartqa"):
            got = [json.loads(line) for line in open(f"{tmp}/split/{ds}/samples.jsonl")]
            want = [r["uid"] for r in rows if r["dataset"] == ds]
            check([g["uid"] for g in got] == want, f"--split {ds}: uids {[g['uid'] for g in got]} != {want}")
            check(all(v["match"] for g in got for v in g["sd"].values()), f"--split {ds}: SD differs from AR")
        print(f"  --split: {len(rows)} rows in 2 datasets, all counted, sha256 logged")
    p = split_run(root, f"{tmp}/split_one", ["--split-datasets", "chartqa", "--num-samples", "1"])
    check(p.returncode == 0 and list(json.load(open(f"{tmp}/split_one/summary.json"))["benchmarks"]) == ["chartqa"],
          "--split-datasets/--num-samples")
    open(f"{root}/SHA256SUMS", "w").write("0" * 64 + "  dev.jsonl\n")
    p = split_run(root, f"{tmp}/split_bad")
    check(p.returncode != 0 and "release changed" in p.stdout + p.stderr, "--split: changed file not caught")
    open(f"{root}/SHA256SUMS", "w").write(f"{digest}  dev.jsonl\n")
    os.remove(f"{root}/images/1.png")
    p = split_run(root, f"{tmp}/split_missing")
    check(p.returncode != 0 and "uid mix-1" in p.stdout + p.stderr, "--split: missing image not reported by uid")
    print("  --split: changed release and missing image stop the run")


def main():
    if not all(os.path.exists(f"{TINY}/{p}") for p in ["target/config.json", "bench.parquet", *CKPTS]):
        build_tiny.build(TINY)
    tmp = tempfile.mkdtemp(prefix="smoke_eval_", dir=os.environ.get("SMOKE_TMP"))
    datasets = f"{tmp}/datasets"
    os.makedirs(f"{datasets}/llava-bench-in-the-wild/data")
    os.symlink(f"{TINY}/bench.parquet", f"{datasets}/llava-bench-in-the-wild/data/train-00000-of-00001.parquet")

    print("== CLI, tiny random drafters", flush=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    p = subprocess.run([sys.executable, os.path.join(HERE, "eval_metrics.py"), *args(f"{tmp}/cli", datasets, 16)],
                       cwd=HERE, env=env, capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-3000:] if p.returncode else "", flush=True)
    check(p.returncode == 0, f"eval_metrics.py exited {p.returncode}")
    check("llava-bench-in-the-wild/data/train-00000-of-00001.parquet" in p.stdout, "llava_wild file not found")
    for ckpt in ("vidflash-text-K8", "vidflash-vision-K8"):
        check(f"skipping --verify-k 16 for {ckpt}" in p.stdout, f"no skip note for K'=16 on {ckpt}")
    check("exact match: 100% for every setting" in p.stdout, "no exact-match confirmation line")
    verify(f"{tmp}/cli", "cli")

    print("== in process, oracle drafter", flush=True)
    oracle(f"{tmp}/oracle", datasets)
    verify(f"{tmp}/oracle", "oracle", min_tau=1.5)

    print("== --bridge (E0)", flush=True)
    bridge_cli(f"{tmp}/bridge", datasets)
    bridge_inproc()

    print("== --split (shared splits)", flush=True)
    split_check(tmp)

    print(f"outputs in {tmp}")
    if failures:
        print(f"{len(failures)} check(s) failed")
        sys.exit(1)
    print("smoke_eval: all checks passed")


if __name__ == "__main__":
    main()
