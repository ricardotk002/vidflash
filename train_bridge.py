"""Train the vision bridge (vision_bridge.py) on a frozen or fine-tuned vidflash drafter:
E1 (bridge only), E2 (+ an alignment loss), E3 (+ the drafter, full or LoRA), as in
PLAN_VISION_ENCODER.md.

The loss is train.py's block_loss with the bridge's image entries appended to every
block's cross-attention context (always visible, plus the per-layer bias of
VisionBridge.bias_for); anchors are drawn in the response only. Batch size 1.

  --keep_ratio r ...   each step drops a random subset of the entries, keeping round(r n),
                       r drawn uniformly from the list; the "auto" bias follows the kept
                       count. Validation keeps all.
  --kl_weight w        token weights 1 + w * d / mean(d), d the image dependence
                       KL(p(.|prefix, image) || p(.|prefix)) of each response token (MMFlash);
                       from --kl_file (jsonl: image, prompt, kl per response token; write one
                       with --kl_out, for --data and --val_data) or, for rows not in it, one
                       extra target pass per step with the image tokens removed.
  --align verb|dist|con on the image entries after anchor_proj'/anchor_norm' (before the type
                       embedding); targets go through the drafter's original, frozen
                       anchor_proj/anchor_norm:
                       verb  1 - cosine to the verbalised entry (layer --verb_layer hidden state
                             at the image token, top-k word mixture, as diagnose.verbalise)
                       dist  |mu - mu_w|^2 + |C - C_w|_F to the anchor-frequency weighted
                             moments of word-embedding anchor entries (moment matching)
                       con   InfoNCE between the mean image entry and the mean response-word
                             entry, negatives from a 4,096-entry queue of past responses
  --train_drafter      none | full | lora (rank --lora_rank, alpha = rank, on cross_attn
                       q/k/v/o or --lora_targets; saved merged)

Frozen always: the target (embedding and LM head included) and CLIP below the fork.
Saves <out>/<run>/bridge (and drafter, LoRA merged, if trained) and state.pt (--resume).

    python train_bridge.py --data data/mix15k.jsonl --val_data data/mix15k.val.jsonl --drafter ricardotk002/vidflash-text-K8 \
        --fork_layers 4 --epochs 2 --keep_ratio 1 0.75 0.5 --kl_weight 1
"""
import argparse
import copy
import json
import math
import os
import random
import time
from collections import Counter
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from flashmap import FlashMapDraftModel
from flashmap.modeling_flashmap import apply_rope, rope_tables
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import shared_splits
from data import LlavaJsonl, collate
from model import anchor_kv, attn, cat_kv, context_kv, project, run, state_inputs
from schedule import tau_inv
from train import NO_WANDB, wandb
from vision_bridge import VisionBridge


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--drafter", default="ricardotk002/vidflash-text-K8")
    p.add_argument("--model", "--base-model-path", dest="model", default="llava-hf/llava-v1.6-vicuna-7b-hf")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fork_layers", type=int, default=4)
    p.add_argument("--pool", choices=["none", "base", "2x2"], default="none")
    p.add_argument("--premap", choices=["raw", "norm"], default="raw")
    p.add_argument("--init_bridge", default=None, help="Bridge folder to start from (E3: the E1b bridge)")
    p.add_argument("--train_drafter", choices=["none", "full", "lora"], default="none")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"],
                   help="cross_attn projections LoRA wraps (route-A ablation: k_proj v_proj)")
    p.add_argument("--lr_bridge", type=float, default=1e-4)
    p.add_argument("--lr_clip", type=float, default=2e-5)
    p.add_argument("--lr_drafter", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=None, help="Default: --epochs over the training rows")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--anchors", type=int, default=16)
    p.add_argument("--kappa", type=float, default=7.0)
    p.add_argument("--keep_ratio", type=float, nargs="+", default=[1.0])
    p.add_argument("--kl_weight", type=float, default=0.0)
    p.add_argument("--kl_file", default=None)
    p.add_argument("--kl_out", default=None, help="Write the image-dependence file for --data and exit")
    p.add_argument("--align", choices=["none", "verb", "dist", "con"], default="none")
    p.add_argument("--align_lambda", type=float, default=0.1)
    p.add_argument("--verb_layer", type=int, default=None, help="Target layer to verbalise (default: middle drafter layer id)")
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--queue", type=int, default=4096)
    p.add_argument("--con_tau", type=float, default=0.07)
    p.add_argument("--val_data", default=None, help="Validation jsonl (gen_mix's *.val.jsonl); else the first --n_val rows of --data")
    p.add_argument("--n_val", type=int, default=64)
    p.add_argument("--manifest", default=None,
                   help="Shared-splits manifest the --data answers were made from (e.g. splits/v1/train_ablation.jsonl): its sha256 is checked and logged")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--project", default="vidflash")
    p.add_argument("--group", default="bridge")
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---- LoRA -------------------------------------------------------------------------

class LoRA(nn.Module):
    """base(x) + (alpha / r) B A x, B zero-initialised."""

    def __init__(self, base, rank, alpha=None):
        super().__init__()
        self.base, self.scale = base, (alpha or rank) / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale

    def merged(self):
        lin = copy.deepcopy(self.base)
        lin.weight.data += self.scale * (self.b @ self.a).to(lin.weight.dtype)
        return lin


def add_lora(m, rank, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    m.requires_grad_(False)
    for layer in m.layers:
        for name in targets:
            setattr(layer.cross_attn, name, LoRA(getattr(layer.cross_attn, name), rank))


def merged(m):
    """A copy of the drafter with LoRA folded into its weights, for save_pretrained."""
    m = copy.deepcopy(m)
    for layer in m.layers:
        for name, mod in list(layer.cross_attn.named_children()):
            if isinstance(mod, LoRA):
                setattr(layer.cross_attn, name, mod.merged())
    return m


# ---- data and target --------------------------------------------------------------

class Rows(LlavaJsonl):
    def __getitem__(self, i):
        return super().__getitem__(i) | {"row": i}


def collate_rows(batch, pad_id):
    return collate(batch, pad_id) | {"row": torch.tensor([b["row"] for b in batch])}


def row_key(r):
    return f"{r['image']}\n{r['prompt']}"


@torch.no_grad()
def target_pass(m, target, bridge, batch, logits_to_keep=1):
    """The target's prefill over prompt + response: drafter features, the bridge's capture,
    and the last logits_to_keep logits."""
    with m.target_features(target) as feats, bridge.capture(target) as get:
        out = target(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                     pixel_values=batch["pixel_values"].to(target.dtype), image_sizes=batch["image_sizes"],
                     logits_to_keep=logits_to_keep, use_cache=False)
        return feats(), get, out.logits


@torch.no_grad()
def image_dependence(target, ids, start, logits_img, image_id):
    """KL(p(.|prefix, image) || p(.|prefix)) per response token (1, L), zero elsewhere;
    logits_img: the image pass's last L - start + 1 logits."""
    L, n = ids.shape[1], ids.shape[1] - start
    ids_t = ids[:, ids[0] != image_id]
    logp_t = target(input_ids=ids_t, logits_to_keep=n + 1).logits[0, :n].float().log_softmax(-1)
    logp_i = logits_img[0, :n].float().log_softmax(-1)
    dep = torch.zeros(1, L, device=ids.device)
    dep[0, start:] = (logp_i.exp() * (logp_i - logp_t)).sum(-1).clamp_min(0)
    return dep


def verbalise(target, W, E, hidden, topk):
    """diagnose.verbalise: the top-k word mixture the target's LM head reads off hidden."""
    norm, out = target.get_decoder().norm, []
    for chunk in hidden.split(512):
        top, idx = F.linear(norm(chunk), W).float().topk(topk, -1)
        out.append(torch.einsum("nk,nkd->nd", top.softmax(-1), E[idx].float()))
    return torch.cat(out)


# ---- loss -------------------------------------------------------------------------

def run_share(m, inputs, t, positions, kv, self_mask, masks, n_img):
    """model.run with the cross-attention written out: also the attention share of the
    last n_img entries, per layer."""
    cond = m.time_embed(t) + m.jump_embed(t)
    rope = rope_tables(positions, m.head_dim, m.config.rope_theta)
    h, shares = m.x_embed(inputs), []
    for layer, (k, v), mask in zip(m.layers, kv, masks):
        x, g = layer.self_attn_adaln(h, layer.self_attn_adaln.modulation(cond))
        h = h + g * attn(layer.self_attn, x, rope, layer.self_attn.project_kv(x, rope), self_mask)
        x, g = layer.cross_attn_adaln(h, layer.cross_attn_adaln.modulation(cond))
        a = layer.cross_attn
        q = apply_rope(a.q_norm(a._heads(a.q_proj(x))), rope).transpose(1, 2)
        p = ((q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1]) + mask).softmax(-1)
        h = h + g * a.o_proj((p.to(v.dtype) @ v).transpose(1, 2).flatten(2))
        shares.append(p[..., p.shape[-1] - n_img:].sum(-1).mean())
        x, g = layer.mlp_adaln(h, layer.mlp_adaln.modulation(cond))
        h = h + g * layer.mlp(x)
    h, _ = m.final_adaln(h, m.final_adaln.modulation(cond))
    return m.head(h), torch.stack(shares)


def block_loss(m, batch, feats, E, W, K, N, kappa, text_only, image_id, img_kv=None, img_bias=None,
               tok_w=None, t=None, a=None, share=False):
    """train.block_loss plus image entries img_kv (per-layer keys/values, visible to every
    block) with per-layer additive bias img_bias, and optional token weights tok_w (B, L).
    Returns loss, match, valid, logits, and the image attention share per layer (share=True)."""
    ids, lengths, starts = batch["input_ids"], batch["lengths"], batch["response_start"]
    (B, L), dev, V = ids.shape, ids.device, W.shape[0]
    if a is None:
        a = starts[:, None] + (torch.rand(B, N, device=dev) * (lengths - 1 - starts).clamp_min(1)[:, None]).long()
    N = a.shape[1]
    k = torch.arange(1, K + 1, device=dev)
    pos = a[..., None] + k
    valid = pos < lengths[:, None, None]
    y = ids.gather(1, pos.clamp(max=L - 1).flatten(1))
    t = tau_inv(torch.rand(B, N, device=dev), V) if t is None else t
    tq = t[..., None].expand(B, N, K).reshape(B, N * K)
    x = (1 - tq)[..., None] * torch.randn(B, N * K, V, device=dev)
    x.scatter_add_(-1, y[..., None], tq[..., None])
    block = torch.arange(N, device=dev).repeat_interleave(K)
    self_mask = (block[:, None] == block[None])[None, None]
    visible = torch.arange(L, device=dev)[None, None] < a[..., None]
    if text_only:
        visible &= (ids != image_id)[:, None]
    own = torch.eye(N, dtype=torch.bool, device=dev).expand(B, N, N)
    cross = torch.cat([visible, own], -1).repeat_interleave(K, 1)[:, None]
    kv = cat_kv(context_kv(m, feats, torch.arange(L, device=dev).expand(B, L)), anchor_kv(m, E[ids.gather(1, a)], a))
    masks, n_img = cross, 0
    if img_kv is not None:
        kv, n_img = cat_kv(kv, img_kv), img_kv[0][0].shape[2]
        base = torch.zeros(cross.shape, device=dev).masked_fill(~cross, float("-inf"))
        masks = [torch.cat([base, b.float().view(1, 1, 1, 1).expand(B, 1, N * K, n_img)], -1) for b in img_bias]
    inputs = state_inputs(m, x, tq, E)
    shares = None
    if share:
        h, shares = run_share(m, inputs, tq, pos.flatten(1), kv, self_mask, masks, n_img)
    else:
        h = run(m, inputs, tq, pos.flatten(1), kv, self_mask, masks)
    logits = F.linear(h, W).float()
    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(B, N, K)
    w = torch.exp(-(k - 1) / kappa) * valid
    if tok_w is not None:
        w = w * tok_w.gather(1, pos.clamp(max=L - 1).flatten(1)).view(B, N, K)
    match = logits.argmax(-1).view(B, N, K) == y.view(B, N, K)
    return (ce * w).sum() / w.sum(), match, valid, logits, shares


def word_stats(E, counts, ref):
    """Anchor-frequency weights over the vocabulary; the weighted mean word-embedding norm
    and the weighted moments of word-embedding anchor entries ref(E) in drafter space."""
    w = torch.zeros(E.shape[0], dtype=torch.float64, device=E.device)
    if counts:
        w[list(counts)] = torch.tensor(list(counts.values()), dtype=torch.float64, device=E.device)
    else:
        w += 1
    w /= w.sum()
    used = w.nonzero()[:, 0]
    wu = w[used]
    norm = (wu @ torch.cat([E[i].float().norm(dim=-1).double() for i in used.split(4096)])).item()
    with torch.no_grad():
        a = torch.cat([ref(E[i].float()).double() for i in used.split(4096)])
    mu = wu @ a
    C = (a * wu[:, None]).T @ a - torch.outer(mu, mu)
    return norm, mu.float(), C.float()


def main(argv=None):
    args = parse_args(argv)
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    torch.manual_seed(args.seed), random.seed(args.seed)
    log_wandb = NO_WANDB if args.no_wandb else wandb

    processor = AutoProcessor.from_pretrained(args.model)
    target = LlavaNextForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16 if cuda else torch.float32, device_map=args.device)
    target.eval().requires_grad_(False)
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    image_id, pad_id = target.config.image_token_id, processor.tokenizer.pad_token_id
    m = FlashMapDraftModel.from_pretrained(args.drafter, dtype=torch.float32).to(dev)
    m.check_target(target)
    m.requires_grad_(False)
    K, text_only, layer_ids = m.config.block_size, m.config.variant == "text", list(m.config.target_layer_ids)
    ref = nn.Sequential(copy.deepcopy(m.anchor_proj), copy.deepcopy(m.anchor_norm)).requires_grad_(False)

    full = Rows(args.data, processor)
    if args.kl_out:
        rows = full.rows + (Rows(args.val_data, processor).rows if args.val_data else [])
        return write_kl(args, Rows(None, processor, rows), m, target, image_id, pad_id, dev)
    if args.val_data:
        train_ds, val_ds = full, Rows(args.val_data, processor)
    else:
        train_ds, val_ds = Rows(None, processor, full.rows[args.n_val:]), Rows(None, processor, full.rows[:args.n_val])
    assert len(train_ds) >= 1, f"{len(full)} rows, {args.n_val} held out for validation: lower --n_val"
    loader = partial(DataLoader, batch_size=1, collate_fn=partial(collate_rows, pad_id=pad_id), num_workers=args.workers)
    train_dl, val_dl = loader(train_ds, shuffle=True, drop_last=True), loader(val_ds)
    steps = args.steps or max(1, int(args.epochs * len(train_ds)))

    counts = Counter(t for r in train_ds.rows for t in r["response_ids"])
    word_norm, mu_w, C_w = word_stats(E, counts, ref)
    if args.init_bridge:
        bridge = VisionBridge.from_pretrained(args.init_bridge, target, m)
    else:
        bridge = VisionBridge.from_target(target, m, args.fork_layers, args.pool, args.premap, word_norm=word_norm)
    bridge.train()
    kl = {}
    if args.kl_weight and args.kl_file:
        kl = {row_key(r): r["kl"] for r in map(json.loads, open(args.kl_file))}
    verb_k = layer_ids.index(args.verb_layer if args.verb_layer is not None else layer_ids[len(layer_ids) // 2])
    H = E.shape[1]

    drafter_params = []
    if args.train_drafter == "full":
        m.requires_grad_(True)
        drafter_params = list(m.parameters())
    elif args.train_drafter == "lora":
        add_lora(m, args.lora_rank, args.lora_targets)
        drafter_params = [p for p in m.parameters() if p.requires_grad]
    clip = [p for mod in (bridge.layers, bridge.embed) if mod is not None for p in mod.parameters()]
    clip_ids = {id(p) for p in clip}
    groups = [dict(params=[p for p in bridge.parameters() if id(p) not in clip_ids], lr=args.lr_bridge)]
    groups += [dict(params=clip, lr=args.lr_clip)] if clip else []
    groups += [dict(params=drafter_params, lr=args.lr_drafter)] if drafter_params else []
    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = int(0.04 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warmup, 1) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(steps - warmup, 1)))
    )

    name = args.run_name or (f"bridge-{m.config.variant}-K{K}-N{bridge.fork_layers}-{bridge.pool}-{bridge.premap}"
                             f"-{args.train_drafter}" + ("" if args.align == "none" else f"-{args.align}"))
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    state_path, start, run_id = os.path.join(out, "state.pt"), 0, None
    queue = torch.zeros(0, m.config.hidden_size, device=dev)
    if args.resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location=dev)
        bridge.load_state_dict(state["bridge"])
        if state["drafter"] is not None:
            m.load_state_dict(state["drafter"])
        opt.load_state_dict(state["opt"]), sched.load_state_dict(state["sched"])
        start, run_id, queue = state["step"], state["wandb_id"], state["queue"].to(dev)
    log_wandb.init(
        project=args.project, group=args.group, name=name, id=run_id, resume="allow" if run_id else None,
        config=vars(args) | {"steps": steps, "trainable": sum(p.numel() for p in trainable)} | {"data_sha256": shared_splits.sha256(args.data),
                             "manifest_sha256": shared_splits.verify(args.manifest) if args.manifest else None},
    )
    metrics = open(os.path.join(out, "metrics.jsonl"), "a")
    loss_args = dict(E=E, W=W, K=K, N=args.anchors, kappa=args.kappa, text_only=text_only, image_id=image_id)
    autocast = partial(torch.autocast, dev.type, dtype=torch.bfloat16, enabled=cuda)

    def entries(batch, train):
        """Target pass, bridge entries (dropped at random in training) and their keys/values,
        token weights and the pieces the alignment losses need."""
        d = kl.get(row_key((train_ds if train else val_ds).rows[batch["row"][0].item()]))
        need_kl = args.kl_weight > 0 and d is None
        keep_logits = batch["lengths"][0].item() - batch["response_start"][0].item() + 1 if need_kl else 1
        feats, get, logits = target_pass(m, target, bridge, batch, keep_logits)
        with autocast():
            enc = get(batch["input_ids"], full=True)
        n = len(enc["positions"])
        keep = torch.arange(n, device=dev)
        r = random.choice(args.keep_ratio) if train else 1.0
        if r < 1:
            keep = torch.randperm(n, device=dev)[:max(1, round(r * n))].sort().values
        ent, pos = enc["entries"][keep], enc["positions"][keep]
        with autocast():
            img_kv = project(m, ent[None], pos[None])
        tok_w = None
        if args.kl_weight > 0:
            ids, s = batch["input_ids"], batch["response_start"][0].item()
            if d is not None:
                dep = torch.zeros(ids.shape, device=dev)
                d = torch.tensor(d, device=dev)
                dep[0, s:s + len(d)] = d[:ids.shape[1] - s]
            else:  # not in --kl_file: one text-only target pass
                dep = image_dependence(target, ids, s, logits, image_id)
            tok_w = 1 + args.kl_weight * dep / dep[0, s:].mean().clamp_min(1e-6)
        return dict(feats=feats, enc=enc, keep=keep, img_kv=img_kv, bias=bridge.bias_for(len(keep)), tok_w=tok_w)

    def align_loss(batch, x):
        nonlocal queue
        pre = x["enc"]["pre"][x["keep"]].float()
        if args.align == "verb":
            img = batch["input_ids"][0] == image_id
            with torch.no_grad():
                v = verbalise(target, W, E, x["feats"][0, img, verb_k * H:(verb_k + 1) * H], args.topk)
                if bridge.pool != "none":
                    v = bridge.reduce(v, x["enc"]["group"], x["enc"]["n"])
                v = ref(v[x["keep"]].to(m.dtype)).float()
            return 1 - F.cosine_similarity(pre, v, dim=-1).mean()
        if args.align == "dist":
            mu = pre.mean(0)
            C = (pre - mu).T @ (pre - mu) / len(pre)
            return (mu - mu_w).square().sum() + (C - C_w).norm()
        if args.align == "con":
            ids = batch["input_ids"][0, batch["response_start"][0]:batch["lengths"][0]]
            with torch.no_grad():
                txt = F.normalize(ref(E[ids].to(m.dtype)).float().mean(0), dim=-1)
            img = F.normalize(pre.mean(0), dim=-1)
            logits = torch.cat([(img * txt).sum()[None], queue @ img]) / args.con_tau
            queue = torch.cat([txt[None], queue])[:args.queue]
            return F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=dev))
        return torch.zeros((), device=dev)

    @torch.no_grad()
    def evaluate():
        m.eval(), bridge.eval()
        losses, matches, valids, shares, counts_ = [], [], [], [], []
        g = torch.random.get_rng_state(), torch.cuda.get_rng_state() if cuda else None
        torch.manual_seed(1)
        for batch in val_dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            x = entries(batch, train=False)
            args_ = dict(img_kv=x["img_kv"], img_bias=x["bias"], tok_w=x["tok_w"])
            with autocast():
                losses.append(block_loss(m, batch, x["feats"], **loss_args, **args_)[0])
                zeros = torch.zeros(1, args.anchors, device=dev)
                _, match, valid, _, share = block_loss(m, batch, x["feats"], **loss_args, **args_, t=zeros, share=True)
            matches.append(match.flatten(0, 1)), valids.append(valid.flatten(0, 1)), shares.append(share.float())
            counts_.append(len(x["keep"]))
        torch.random.set_rng_state(g[0])
        if cuda:
            torch.cuda.set_rng_state(g[1])
        m.train(), bridge.train()
        match, valid, share = torch.cat(matches), torch.cat(valids), torch.stack(shares).mean(0)
        slot_acc = (match & valid).sum(0) / valid.sum(0).clamp_min(1)
        tau_hat = 1 + (match & valid).long().cumprod(1).sum(1).float().mean()
        bias = bridge.bias_for(sum(counts_) / len(counts_))
        log = {"val/loss": torch.stack(losses).mean().item(), "val/tau_1step": tau_hat.item(),
               "val/image_share": share.mean().item(), "val/image_entries": sum(counts_) / len(counts_)}
        log |= {f"val/acc_slot{k + 1}": v.item() for k, v in enumerate(slot_acc)}
        log |= {f"val/image_share_l{i}": v.item() for i, v in enumerate(share)}
        log |= {f"bridge/bias_l{i}": v.item() for i, v in enumerate(bias)}
        log |= {f"bridge/bias_offset_l{i}": v.item() for i, v in enumerate(bridge.bias)}
        return log

    def save(step):
        bridge.save_pretrained(os.path.join(out, "bridge"))
        if args.train_drafter != "none":
            merged(m).save_pretrained(os.path.join(out, "drafter"))
        torch.save(dict(bridge=bridge.state_dict(), drafter=m.state_dict() if args.train_drafter != "none" else None,
                        opt=opt.state_dict(), sched=sched.state_dict(), step=step, queue=queue,
                        wandb_id=getattr(log_wandb.run, "id", None)), state_path)

    def batches():
        while True:
            yield from train_dl

    print(f"{name}: {steps} steps, trainable {sum(p.numel() for p in trainable) / 1e6:.2f}M "
          f"(clip {sum(p.numel() for p in clip) / 1e6:.2f}M, drafter {sum(p.numel() for p in drafter_params) / 1e6:.2f}M)", flush=True)
    m.train()
    bar = tqdm(range(start + 1, steps + 1), initial=start, total=steps)
    for step, batch in zip(bar, batches()):
        tic = time.perf_counter()
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        x = entries(batch, train=True)
        with autocast():
            loss, match, valid, _, _ = block_loss(m, batch, x["feats"], **loss_args, img_kv=x["img_kv"],
                                                  img_bias=x["bias"], tok_w=x["tok_w"])
            align = align_loss(batch, x) if args.align != "none" else torch.zeros((), device=dev)
        (loss + args.align_lambda * align).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        log = {"train/loss": loss.item(), "train/align": align.item(), "train/grad_norm": gnorm.item(),
               "train/lr": sched.get_last_lr()[0], "train/acc": ((match & valid).sum() / valid.sum()).item(),
               "train/image_entries": len(x["keep"]), "train/step_time": time.perf_counter() - tic}
        if cuda:
            log["train/max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        bar.set_postfix(loss=f"{log['train/loss']:.3f}", acc=f"{log['train/acc']:.3f}")
        if step % args.eval_every == 0 or step == steps:
            log |= evaluate()
            print(json.dumps({"step": step} | {k: round(v, 4) for k, v in log.items()}), flush=True)
        if step % args.save_every == 0 or step == steps:
            save(step)
        metrics.write(json.dumps({"step": step} | log) + "\n"), metrics.flush()
        log_wandb.log(log, step=step)
    log_wandb.finish()
    return dict(out=out, m=m, bridge=bridge, target=target)


@torch.no_grad()
def write_kl(args, ds, m, target, image_id, pad_id, dev):
    """Image dependence of every response token of --data, as a jsonl for --kl_file."""
    bridge = VisionBridge.from_target(target, m, 0)
    with open(args.kl_out, "w") as f:
        for i in tqdm(range(len(ds))):
            batch = {k: v.to(dev) for k, v in collate_rows([ds[i]], pad_id).items()}
            s = batch["response_start"][0].item()
            _, _, logits = target_pass(m, target, bridge, batch, batch["lengths"][0].item() - s + 1)
            dep = image_dependence(target, batch["input_ids"], s, logits, image_id)[0, s:]
            r = ds.rows[i]
            f.write(json.dumps(dict(image=r["image"], prompt=r["prompt"], kl=[round(x, 5) for x in dep.tolist()])) + "\n")
    return args.kl_out


if __name__ == "__main__":
    main()
