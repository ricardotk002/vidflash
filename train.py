import argparse
import math
import os
import types
from functools import partial

import torch
import torch.nn.functional as F
from flashmap import FlashMapDraftModel
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

NO_WANDB = types.SimpleNamespace(init=lambda **k: None, log=lambda *a, **k: None, finish=lambda: None, run=types.SimpleNamespace(id=None))
try:
    import wandb
except ImportError:  # CPU tests; with wandb installed, WANDB_MODE=disabled turns logging off
    wandb = NO_WANDB

import shared_splits
from data import MODEL, LlavaJsonl, collate
from model import anchor_kv, cat_kv, context_kv, make_config, new_drafter, run, state_inputs
from schedule import tau_inv


@torch.no_grad()
def target_features(m, target, batch):
    with m.target_features(target) as feats:
        target(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"].to(target.dtype),
            image_sizes=batch["image_sizes"],
            logits_to_keep=1,
        )
        return feats()


def block_loss(m, batch, feats, E, W, K, N, kappa, text_only, image_id, t=None):
    ids, lengths, starts = batch["input_ids"], batch["lengths"], batch["response_start"]
    (B, L), dev, V = ids.shape, ids.device, W.shape[0]
    a = starts[:, None] + (torch.rand(B, N, device=dev) * (lengths - 1 - starts).clamp_min(1)[:, None]).long()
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
    logits = F.linear(run(m, state_inputs(m, x, tq, E), tq, pos.flatten(1), kv, self_mask, cross), W).float()
    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(B, N, K)
    w = torch.exp(-(k - 1) / kappa) * valid
    match = logits.argmax(-1).view(B, N, K) == y.view(B, N, K)
    return (ce * w).sum() / w.sum(), match, valid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--block_size", type=int, default=16)
    p.add_argument("--variant", choices=["vision", "text"], default="vision")
    p.add_argument("--hidden_size", type=int, default=2048)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--anchors", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--kappa", type=float, default=7.0)
    p.add_argument("--n_val", type=int, default=64)
    p.add_argument("--manifest", default=None,
                   help="Shared-splits manifest the --data answers were made from (e.g. splits/v1/train_ablation.jsonl): its sha256 is checked and logged")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--project", default="vidflash")
    p.add_argument("--group", default="block-sweep")
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_ckpt", default=None, help="Start from this drafter (its block size and variant win)")
    p.add_argument("--model", "--base-model-path", dest="model", default=MODEL)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.init_ckpt:
        init = FlashMapDraftModel.from_pretrained(args.init_ckpt, dtype=torch.float32)
        args.block_size, args.variant = init.config.block_size, init.config.variant
    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    name = args.run_name or f"{args.variant}-K{args.block_size}"
    out = os.path.join(args.out, name)
    torch.manual_seed(0)

    processor = AutoProcessor.from_pretrained(args.model)
    target = LlavaNextForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16 if cuda else torch.float32, device_map=args.device)
    target.eval().requires_grad_(False)
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    image_id, pad_id = target.config.image_token_id, processor.tokenizer.pad_token_id
    if args.init_ckpt:
        m = init.to(dev)
        m.check_target(target)
    else:
        m = new_drafter(make_config(target, args.block_size, args.hidden_size, args.layers, args.heads, variant=args.variant)).to(dev)

    full = LlavaJsonl(args.data, processor)
    train_ds, val_ds = LlavaJsonl(None, processor, full.rows[args.n_val :]), LlavaJsonl(None, processor, full.rows[: args.n_val])
    assert len(train_ds) >= args.bs, f"{len(full)} rows, {args.n_val} held out for validation: lower --n_val"
    loader = partial(DataLoader, batch_size=args.bs, collate_fn=partial(collate, pad_id=pad_id), num_workers=args.workers)
    train_dl, val_dl = loader(train_ds, shuffle=True, drop_last=True), loader(val_ds)

    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = int(0.04 * args.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(warmup, 1) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1)))
    )
    state_path, start, run_id = os.path.join(out, "state.pt"), 0, None
    if args.resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location=dev)
        m.load_state_dict(state["model"]), opt.load_state_dict(state["opt"]), sched.load_state_dict(state["sched"])
        start, run_id = state["step"], state["wandb_id"]
    wandb.init(
        project=args.project, group=args.group, name=name, id=run_id, resume="allow" if run_id else None,
        config=vars(args) | {"params": sum(x.numel() for x in m.parameters())} | {"data_sha256": shared_splits.sha256(args.data),
                             "manifest_sha256": shared_splits.verify(args.manifest) if args.manifest else None},
    )
    loss_args = dict(E=E, W=W, K=args.block_size, N=args.anchors, kappa=args.kappa, text_only=args.variant == "text", image_id=image_id)

    def batches():
        while True:
            yield from train_dl

    @torch.no_grad()
    def evaluate():
        m.eval()
        losses, matches, valids = [], [], []
        g = torch.random.get_rng_state(), torch.cuda.get_rng_state() if cuda else None
        torch.manual_seed(1)
        for batch in val_dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            feats = target_features(m, target, batch)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
                losses.append(block_loss(m, batch, feats, **loss_args)[0])
                zeros = torch.zeros(batch["input_ids"].shape[0], args.anchors, device=dev)
                _, match, valid = block_loss(m, batch, feats, **loss_args, t=zeros)
            matches.append(match.flatten(0, 1)), valids.append(valid.flatten(0, 1))
        torch.random.set_rng_state(g[0])
        if cuda:
            torch.cuda.set_rng_state(g[1])
        m.train()
        match, valid = torch.cat(matches), torch.cat(valids)
        slot_acc = (match & valid).sum(0) / valid.sum(0).clamp_min(1)
        tau_hat = 1 + (match & valid).long().cumprod(1).sum(1).float().mean()
        log = {"val/loss": torch.stack(losses).mean().item(), "val/tau_1step": tau_hat.item()}
        return log | {f"val/acc_slot{k + 1}": v.item() for k, v in enumerate(slot_acc)}

    m.train()
    bar = tqdm(range(start + 1, args.steps + 1), initial=start, total=args.steps)
    for step, batch in zip(bar, batches()):
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        feats = target_features(m, target, batch)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
            loss, match, valid = block_loss(m, batch, feats, **loss_args)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        log = {"train/loss": loss.item(), "train/grad_norm": gnorm.item(), "train/lr": sched.get_last_lr()[0]}
        log["train/acc"] = ((match & valid).sum() / valid.sum()).item()
        bar.set_postfix(loss=f"{log['train/loss']:.3f}", acc=f"{log['train/acc']:.3f}")
        if step % args.eval_every == 0 or step == args.steps:
            log |= evaluate()
        if step % args.save_every == 0 or step == args.steps:
            m.save_pretrained(out)
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, wandb_id=wandb.run.id), state_path)
        wandb.log(log, step=step)
    wandb.finish()


if __name__ == "__main__":
    main()
