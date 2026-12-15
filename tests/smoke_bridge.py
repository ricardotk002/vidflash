"""CPU smoke tests of the vision bridge, Drafter's image tail, train_bridge.py and
train.py --init_ckpt, on the tiny fixtures of tests/build_tiny.py. Offline, a few minutes.

    VIDFLASH_TINY=/path/to/tiny HF_HUB_OFFLINE=1 python tests/smoke_bridge.py [OUT]

OUT (default: a temporary folder) receives the training runs. Exits nonzero on failure.
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("WANDB_MODE", "disabled")

from flashmap import FlashMapDraftModel  # noqa: E402
from flashmap.modeling_flashmap import FlashMapAdaLayerNorm  # noqa: E402
from transformers import AutoProcessor, LlavaNextForConditionalGeneration  # noqa: E402

import build_tiny  # noqa: E402
import train_bridge as tb  # noqa: E402
from diagnose import InputEmbeds  # noqa: E402
from model import Drafter, project  # noqa: E402
from vision_bridge import VisionBridge  # noqa: E402

TINY = build_tiny.default_out()
OUT = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="smoke_bridge_")
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def checksum(params):
    return {k: v.detach().double().sum().item() + v.detach().double().square().sum().item() for k, v in params}


def old_model():
    """model.py as committed, before the image tail."""
    src = subprocess.run(["git", "-C", HERE, "show", "HEAD:model.py"], capture_output=True, text=True, check=True).stdout
    path = os.path.join(OUT, "model_head.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("model_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HeadLogits:
    """Keeps the drafter's last head output, to read draft logits."""

    def __init__(self, m, W):
        self.W, self.out = W, None
        m.head.register_forward_hook(lambda mod, a, o: setattr(self, "out", o))

    def logits(self):
        return torch.nn.functional.linear(self.out.to(self.W.dtype), self.W).float()


def strong(m):
    """A copy whose drafts depend clearly on its context: open AdaLN gates, larger head."""
    m = copy.deepcopy(m)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, FlashMapAdaLayerNorm):
                mod.linear.bias[2 * m.config.hidden_size:] = 1
        m.head.weight *= 50
    return m


def drive(d, hook, feats, visible, rounds, steps_seed, image=None):
    """write, (write_image), then draft/commit rounds; returns drafts and logits."""
    torch.manual_seed(steps_seed)
    vk = getattr(d, "verify_k", d.K)  # the committed Drafter has none
    P = visible.shape[0] - rounds * (vk + 1) - 1
    d.write(feats[:, :P], visible[:P])
    if image is not None:
        d.write_image(*image)
    toks, logits, a = [], [], P
    for r in range(rounds):
        toks.append(d.draft(a, 5 + r).clone())
        logits.append(hook.logits())
        d.commit(feats[:, a : a + vk + 1])
        a += vk + 1
    return torch.cat(toks), torch.cat(logits)


def main():
    if not os.path.exists(f"{TINY}/target/config.json"):
        build_tiny.build(TINY)
    torch.manual_seed(0)
    target = LlavaNextForConditionalGeneration.from_pretrained(f"{TINY}/target", dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(f"{TINY}/target")
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    m = strong(FlashMapDraftModel.from_pretrained(f"{TINY}/vidflash-text-K8").eval())
    strong_path = os.path.join(OUT, "strong-text-K8")
    m.save_pretrained(strong_path)
    image_id, K = target.config.image_token_id, m.config.block_size
    hook = HeadLogits(m, W)

    # 1. n_image = 0 drafts exactly as the committed Drafter; an empty tail changes nothing.
    old = old_model()
    L, F_ = 120, m.config.target_hidden_size * len(m.config.target_layer_ids)
    feats = torch.randn(1, L, F_)
    visible = torch.rand(L) > 0.3
    for steps in (1, 2):
        ref = drive(old.Drafter(m, E, W, K, steps, L), hook, feats, visible, 3, 7)
        new = drive(Drafter(m, E, W, K, steps, L), hook, feats, visible, 3, 7)
        check(f"1 n_image=0 identical to HEAD Drafter (steps {steps})", torch.equal(ref[0], new[0]) and torch.equal(ref[1], new[1]))
        tail = drive(Drafter(m, E, W, K, steps, L, n_image=40), hook, feats, visible, 3, 7)
        check(f"1 empty image tail = no tail (steps {steps})", torch.equal(ref[0], tail[0]) and torch.allclose(ref[1], tail[1], atol=1e-5),
              f"max diff {(ref[1] - tail[1]).abs().max():.2e}")
    vk = drive(Drafter(m, E, W, K, 1, L, verify_k=4, n_image=40), hook, feats, visible, 3, 7)
    vk0 = drive(Drafter(m, E, W, K, 1, L, verify_k=4), hook, feats, visible, 3, 7)
    check("1 verify_k works with an image tail", torch.allclose(vk[1], vk0[1], atol=1e-5))

    # 2. E0: the bridge at init reproduces diagnose.py's emb:raw entries, for every fork depth.
    rows = [json.loads(line) for line in open(f"{TINY}/train.jsonl")]
    from PIL import Image
    for r in rows[:4:3]:
        x = processor(images=Image.open(r["image"]).convert("RGB"), text=r["prompt"], return_tensors="pt")
        img = x.input_ids[0] == image_id
        for N in (0, 1, 2):
            b = VisionBridge.from_target(target, m, fork_layers=N, pool="none", premap="raw")
            with torch.no_grad(), b.capture(target) as get, InputEmbeds(target.get_decoder()) as emb:
                target(**x, logits_to_keep=1)
                e, pos = get(x.input_ids)
                want = m.anchor_norm(m.anchor_proj(emb.value[0][img]))
            check(f"2 E0 bridge N={N} = emb:raw ({r['image'][-5:]})", torch.allclose(e[0], want, atol=1e-5) and torch.equal(pos, img.nonzero()[:, 0]),
                  f"max diff {(e[0] - want).abs().max():.2e}, {e.shape[1]} entries")
        for pool in ("base", "2x2"):
            b = VisionBridge.from_target(target, m, fork_layers=1, pool=pool)
            with torch.no_grad(), b.capture(target) as get:
                target(**x, logits_to_keep=1)
                e, pos = get(x.input_ids)
            check(f"2 pool {pool}", e.shape[1] == b.max_entries(x.image_sizes) < img.sum() and bool((pos[1:] >= pos[:-1]).all())
                  and bool(img[pos].all()), f"{e.shape[1]} entries")

    # 3 + 4. Drafting with image entries, and the training loss path = the inference path.
    r = rows[1]
    x = processor(images=Image.open(r["image"]).convert("RGB"), text=r["prompt"], return_tensors="pt")
    ids = torch.cat([x.input_ids, torch.tensor([r["response_ids"]])], 1)
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=x.pixel_values, image_sizes=x.image_sizes,
                 response_start=torch.tensor([x.input_ids.shape[1]]), lengths=torch.tensor([ids.shape[1]]))
    b = VisionBridge.from_target(target, m, fork_layers=1)
    with torch.no_grad():
        b.type_embed.normal_(), b.bias.normal_()  # not the init values, to test them too
        feats, get, _ = tb.target_pass(m, target, b, batch)
        e, pos = get(ids)
    P, n = batch["response_start"].item(), e.shape[1]
    text_visible = ids[0] != image_id
    d = Drafter(m, E, W, K, 1, ids.shape[1] + 2 * K, n_image=n + 7)
    for a in (P, P + 5):
        d.write(feats[:, :a], text_visible[:a])
        plain = d.draft(a, ids[0, a].item()).clone(), hook.logits()
        d.write_image(e, pos, torch.full((len(m.layers),), float("-inf")))
        masked = d.draft(a, ids[0, a].item()).clone(), hook.logits()
        check(f"3 bias -inf = no image entries (anchor {a})", torch.equal(plain[0], masked[0]) and torch.allclose(plain[1], masked[1], atol=1e-5))
        d.write_image(e, pos, b.bias_for(n))
        with_img = d.draft(a, ids[0, a].item()).clone(), hook.logits()
        check(f"3 image entries change the draft logits (anchor {a})", not torch.allclose(plain[1], with_img[1], atol=1e-3))
        with torch.no_grad():
            img_kv = project(m, e, pos[None])
            _, _, _, logits, _ = tb.block_loss(m, batch, feats, E, W, K, 1, 7.0, True, image_id, img_kv, b.bias_for(n),
                                               t=torch.zeros(1, 1), a=torch.tensor([[a]]))
        diff = (logits[0] - with_img[1][0]).abs().max().item()
        check(f"4 teacher-forced logits = Drafter logits (anchor {a})", diff < 1e-4, f"max diff {diff:.2e}")

    # 5. train_bridge.py arms.
    base = ["--data", f"{TINY}/train.jsonl", "--model", f"{TINY}/target", "--device", "cpu", "--workers", "0", "--no_wandb", "--out", OUT]
    common = base + ["--n_val", "2", "--anchors", "4", "--eval_every", "3", "--save_every", "3"]
    t_sum = checksum(target.named_parameters())
    d_sum = checksum(FlashMapDraftModel.from_pretrained(strong_path).named_parameters())
    kl_file = os.path.join(OUT, "kl.jsonl")
    tb.main(common + ["--drafter", strong_path, "--fork_layers", "0", "--kl_out", kl_file])
    check("5 --kl_out wrote a row per example", sum(1 for _ in open(kl_file)) == len(rows))
    arms = {
        "none-N0": ["--fork_layers", "0", "--keep_ratio", "1", "0.5", "--kl_weight", "1", "--kl_file", kl_file],
        "none-N1-verb": ["--fork_layers", "1", "--align", "verb", "--verb_layer", "1", "--kl_weight", "1"],
        "none-N2-dist": ["--fork_layers", "2", "--align", "dist", "--pool", "2x2", "--premap", "norm"],
        "lora-con": ["--fork_layers", "1", "--align", "con", "--pool", "base", "--train_drafter", "lora", "--keep_ratio", "0.75"],
        "full": ["--fork_layers", "1", "--train_drafter", "full"],
    }
    for arm, extra in arms.items():
        res = tb.main(common + ["--drafter", strong_path, "--steps", "3", "--run_name", arm, "--lr_bridge", "1e-3", "--lr_clip", "1e-3",
                                "--lr_drafter", "1e-3"] + extra)
        log = [json.loads(line) for line in open(os.path.join(res["out"], "metrics.jsonl"))]
        ok = len(log) == 3 and all(torch.isfinite(torch.tensor(v["train/loss"])) for v in log) and "val/tau_1step" in log[-1]
        check(f"5 arm {arm} runs", ok, f"loss {log[-1]['train/loss']:.3f}, image share {log[-1]['val/image_share']:.3f}")
        check(f"5 arm {arm}: target unchanged", checksum(res["target"].named_parameters()) == t_sum)
        init = VisionBridge.from_target(res["target"], FlashMapDraftModel.from_pretrained(strong_path), res["bridge"].fork_layers)
        changed = [k for k, v in res["bridge"].state_dict().items() if not torch.equal(v, init.state_dict()[k])]
        check(f"5 arm {arm}: bridge trained", "projector.linear_1.weight" in changed and "bias" in changed
              and (res["bridge"].fork_layers == 0 or any(k.startswith(("layers.", "embed.")) for k in changed)))
        msum = checksum((k.replace(".base.", "."), v) for k, v in res["m"].named_parameters() if ".a" not in k[-2:] and ".b" not in k[-2:])
        if arm.startswith("none"):
            check(f"5 arm {arm}: drafter unchanged", msum == d_sum)
        elif arm.startswith("lora"):
            check(f"5 arm {arm}: base weights unchanged, LoRA trained", msum == d_sum and any(
                v.abs().sum() > 0 for k, v in res["m"].named_parameters() if k.endswith(".b")))
            saved = FlashMapDraftModel.from_pretrained(os.path.join(res["out"], "drafter"))
            ref = dict(FlashMapDraftModel.from_pretrained(strong_path).named_parameters())
            diff = {k for k, v in saved.named_parameters() if not torch.equal(v, ref[k])}
            check(f"5 arm {arm}: merged drafter differs only in cross_attn q/k/v/o", bool(diff) and all(
                ".cross_attn." in k and k.split(".")[-2] in ("q_proj", "k_proj", "v_proj", "o_proj") for k in diff))
        else:
            check(f"5 arm {arm}: drafter trained", msum != d_sum)
        # Reload: same entries as the bridge in memory.
        re = VisionBridge.from_pretrained(os.path.join(res["out"], "bridge"), res["target"], res["m"])
        with torch.no_grad():
            _, get1, _ = tb.target_pass(res["m"], res["target"], res["bridge"], batch)
            _, get2, _ = tb.target_pass(res["m"], res["target"], re, batch)
            check(f"5 arm {arm}: save/reload", torch.equal(get1(ids)[0], get2(ids)[0]))

    # Resume: 3 saved steps, then on to 5.
    res = tb.main(common + ["--drafter", strong_path, "--steps", "5", "--run_name", "lora-con", "--resume", "--fork_layers", "1",
                            "--align", "con", "--pool", "base", "--train_drafter", "lora"])
    log = [json.loads(line)["step"] for line in open(os.path.join(res["out"], "metrics.jsonl"))]
    state = torch.load(os.path.join(res["out"], "state.pt"))
    check("5 resume continues from step 3", log == [1, 2, 3, 4, 5] and state["step"] == 5 and len(state["queue"]) == 5)

    # Overfit 2 rows with the bridge alone: the teacher-forced loss on them falls.
    res = tb.main(base + ["--n_val", "4", "--anchors", "16", "--eval_every", "100", "--save_every", "100",
                          "--drafter", strong_path, "--steps", "30", "--run_name", "overfit", "--fork_layers", "1",
                                 "--lr_bridge", "1e-2", "--lr_clip", "1e-2"])

    def det_loss(bridge):
        ds, total = tb.Rows(f"{TINY}/train.jsonl", processor), 0
        for i in (4, 5):
            bt = tb.collate_rows([ds[i]], processor.tokenizer.pad_token_id)
            with torch.no_grad():
                f, g, _ = tb.target_pass(m, target, bridge, bt)
                e, pos = g(bt["input_ids"])
                s, L = bt["response_start"].item(), bt["lengths"].item()
                a = torch.arange(s, L - 1)[None]
                total += tb.block_loss(m, bt, f, E, W, K, 0, 7.0, True, image_id, project(m, e, pos[None]), bridge.bias_for(e.shape[1]),
                                       t=torch.zeros(1, a.shape[1]), a=a)[0].item()
        return total / 2

    before = det_loss(VisionBridge.from_target(target, m, 1))
    after = det_loss(VisionBridge.from_pretrained(os.path.join(res["out"], "bridge"), target, m))
    check("5 overfit: loss falls over 30 bridge-only steps", after < before - 0.1, f"{before:.3f} -> {after:.3f}")

    # 6. train.py --init_ckpt.
    run = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--data", f"{TINY}/train.jsonl", "--init_ckpt",
                          f"{TINY}/vidflash-text-K8", "--model", f"{TINY}/target", "--device", "cpu", "--workers", "0",
                          "--steps", "3", "--bs", "1", "--anchors", "4", "--n_val", "2", "--eval_every", "3", "--save_every", "3",
                          "--out", OUT, "--run_name", "cdata"], capture_output=True, text=True)
    ok = run.returncode == 0
    if ok:
        saved = FlashMapDraftModel.from_pretrained(os.path.join(OUT, "cdata"))
        init = FlashMapDraftModel.from_pretrained(f"{TINY}/vidflash-text-K8")
        ok = saved.config.block_size == init.config.block_size and checksum(saved.named_parameters()) != checksum(init.named_parameters())
    check("6 train.py --init_ckpt", ok, run.stderr[-500:] if run.returncode else "")

    print(f"\n{len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""), flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
