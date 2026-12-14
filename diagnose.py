"""Phase 1a diagnostics (PLAN.md): how well do LLaVA's image embeddings fit the
drafter, and which way of feeding them in is worth a timed run?

For every dev prompt the target generates its greedy answer, and the drafter is
then scored teacher-forced on that answer: every answer position is an anchor,
and the next K tokens are drafted in one step, as in decoding. Because greedy
speculative decoding reproduces the target's answer, this offline tau is close to
the tau of a real run, at a fraction of the cost and without timing noise.

Each arm is one way of giving the drafter the image:
  base           as trained (text-K8: no image positions; vision-K8: all positions)
  feat           text-K8 reading the target features at image positions
  feat-rms       the same, image-position features rescaled to text-position scale
  emb:<map>      plus the image embeddings (LLaVA's projector output) as extra
                 key/value entries through anchor_proj/anchor_norm, at their positions
  replace:<map>  vision-K8 with image-position features swapped for embeddings
Maps that bring the image embeddings toward the word embeddings anchor_proj knows:
  raw     none
  norm    rescale each to the typical (anchor-frequency weighted) word-embedding norm
  ot      Gaussian optimal-transport map from image- to word-embedding statistics
  verbL   decode the target's layer-L hidden state at each image position through its
          final norm and LM head, take the top-k mixture of word embeddings
Each emb/replace arm runs once per --betas value: an additive attention bias on the
image entries ("auto" = -log(image entries / 32)).

Reported per arm: offline tau, per-slot accuracy, accuracy by quartile of image
dependence KL(p(.|prefix, image) || p(.|prefix)) (MMFlash), and the share of
cross-attention on the anchor, text features, image features and image embeddings.
Per map: norm ratio to word embeddings, cosine to their mean, cosine to the nearest
word, and the Frechet distance to word-embedding anchor entries inside the drafter.

Dev prompts are rows --skip onward of each benchmark in eval_metrics.py's shuffled
order, so they never overlap the evaluated rows (the first --num-samples + warmup);
the next --calib rows calibrate the ot and feat-rms statistics.

    python diagnose.py --base-model-path /path/to/llava-v1.6-vicuna-7b-hf \
        --ckpt ricardotk002/vidflash-text-K8 ricardotk002/vidflash-vision-K8 \
        --datasets-dir /path/to/datasets /path/to/bench
"""
import argparse
import json
import math
import os
from collections import Counter

import torch
import torch.nn.functional as F
from flashmap import FlashMapDraftModel
from flashmap.modeling_flashmap import apply_rope, rope_tables
from transformers import AutoProcessor, LlavaNextForConditionalGeneration

import eval_metrics as em
from model import anchor_kv, attn, context_kv, state_inputs

GROUPS = ("anchor", "text_feat", "image_feat", "image_emb")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", default=em.MODEL)
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--data-file", nargs="+", default=[em.SCIENCEQA_TEST])
    p.add_argument("--datasets-dir", nargs="+")
    p.add_argument("--benchmarks", nargs="+", default=list(em.BENCHMARK_FILES), choices=list(em.BENCHMARK_FILES))
    p.add_argument("--skip", type=int, default=200, help="Rows to skip, past those eval_metrics.py evaluates")
    p.add_argument("--num-samples", type=int, default=16, help="Dev prompts per benchmark")
    p.add_argument("--calib", type=int, default=8, help="Calibration prompts per benchmark")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--maps", nargs="+", default=["raw", "norm", "ot", "verb15", "verb22"])
    p.add_argument("--betas", nargs="+", default=["0", "auto"])
    p.add_argument("--topk", type=int, default=16, help="Words mixed per verbalised image token")
    p.add_argument("--shrink", type=float, default=0.1, help="Covariance shrinkage for ot")
    p.add_argument("--anchor-data", default="data/train.jsonl",
                   help="jsonl with response_ids: the drafters' training anchors, for word-embedding statistics")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="results/diagnose.json")
    return p.parse_args()


class InputEmbeds:
    """Keeps the embeddings the language model receives: word embeddings with
    LLaVA's projected image features at the image positions."""

    def __init__(self, decoder):
        self.decoder, self.value = decoder, None

    def __enter__(self):
        def hook(module, args, kwargs):
            self.value = kwargs["inputs_embeds"]

        self.handle = self.decoder.register_forward_pre_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def text_only(messages):
    out = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, str):
            content = content.replace("<image>", "").strip()
        else:
            content = [c for c in content if c.get("type") != "image"]
        out.append({**msg, "content": content})
    return out


@torch.no_grad()
def extract(target, processor, drafter, row, folder, args):
    """Target-side tensors of one prompt and its greedy answer."""
    dev, eos = args.device, processor.tokenizer.eos_token_id
    messages = em.to_messages(row)
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=em.row_image(row, folder), text=prompt, return_tensors="pt").to(dev, target.dtype)
    for ref in em.ar_generate(target, inputs, args.max_new_tokens, eos):
        pass
    ref = ref[:args.max_new_tokens]
    if eos in ref:
        ref = ref[:ref.index(eos) + 1]
    R = torch.tensor([ref], device=dev)
    P, n = inputs["input_ids"].shape[1], len(ref)
    ids = torch.cat([inputs["input_ids"], R], 1)
    with drafter.target_features(target) as feats, InputEmbeds(target.get_decoder()) as embeds:
        out = target(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=inputs["pixel_values"],
                     image_sizes=inputs["image_sizes"], logits_to_keep=n + 1)
        h, e = feats(), embeds.value
    logp_img = out.logits[0, :n].float().log_softmax(-1)
    prompt_t = processor.apply_chat_template(text_only(messages), add_generation_prompt=True)
    ids_t = processor(text=prompt_t, return_tensors="pt")["input_ids"].to(dev)
    ids_t = torch.cat([ids_t, R], 1)
    logp_txt = target(input_ids=ids_t, logits_to_keep=n + 1).logits[0, :n].float().log_softmax(-1)
    image = ids[0] == target.config.image_token_id
    return {
        "ids": ids[0], "P": P, "image": image, "feats": h,
        "embeds": e[0][image],
        # Image dependence of answer token j (predicted at position P - 1 + j).
        "dep": (logp_img.exp() * (logp_img - logp_txt)).sum(-1),
    }


def weighted_stats(x, w):
    x = x.double()
    mu = w @ x
    return mu, (x * w[:, None]).T @ x - torch.outer(mu, mu)


def sqrtm_psd(C, inverse=False):
    lam, U = torch.linalg.eigh((C + C.T) / 2)
    lam = lam.clamp_min(1e-12)
    return (U * (lam.rsqrt() if inverse else lam.sqrt())) @ U.T


def gaussian_ot(mu_s, C_s, mu_t, C_t, shrink):
    """The linear map moving N(mu_s, C_s) onto N(mu_t, C_t) with least squared displacement."""
    eye = torch.eye(C_s.shape[0], dtype=C_s.dtype, device=C_s.device)
    C_s = C_s + shrink * C_s.trace() / C_s.shape[0] * eye
    C_t = C_t + shrink * C_t.trace() / C_t.shape[0] * eye
    s_half, s_ihalf = sqrtm_psd(C_s), sqrtm_psd(C_s, inverse=True)
    A = s_ihalf @ sqrtm_psd(s_half @ C_t @ s_half) @ s_ihalf
    return lambda v: ((v.double() - mu_s) @ A + mu_t).to(v.dtype)


def frechet(mu1, C1, mu2, C2):
    s1 = sqrtm_psd(C1)
    cross = torch.linalg.eigvalsh(s1 @ C2 @ s1).clamp_min(0).sqrt().sum()
    return ((mu1 - mu2).square().sum() + C1.trace() + C2.trace() - 2 * cross).item()


class Moments:
    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0

    def add(self, x):
        x = x.double()
        self.n, self.s, self.ss = self.n + len(x), self.s + x.sum(0), self.ss + x.T @ x

    def get(self):
        mu = self.s / self.n
        return mu, self.ss / self.n - torch.outer(mu, mu)


def verbalise(target, W, E, hidden, topk, words=None):
    norm, out = target.get_decoder().norm, []
    for chunk in hidden.split(512):
        top, idx = F.linear(norm(chunk), W).float().topk(topk, -1)
        out.append(torch.einsum("nk,nkd->nd", top.softmax(-1), E[idx].float()))
        if words is not None:
            words.update(idx[:, 0].tolist())
    return torch.cat(out).to(E.dtype)


def run_diag(m, inputs, t, positions, kv, self_mask, bias, group_cols):
    """model.run, with the cross-attention written out to measure where it goes."""
    cond = m.time_embed(t) + m.jump_embed(t)
    rope = rope_tables(positions, m.head_dim, m.config.rope_theta)
    h, masses = m.x_embed(inputs), []
    for layer, (k, v) in zip(m.layers, kv):
        x, g = layer.self_attn_adaln(h, layer.self_attn_adaln.modulation(cond))
        h = h + g * attn(layer.self_attn, x, rope, layer.self_attn.project_kv(x, rope), self_mask)
        x, g = layer.cross_attn_adaln(h, layer.cross_attn_adaln.modulation(cond))
        a = layer.cross_attn
        q = apply_rope(a.q_norm(a._heads(a.q_proj(x))), rope).transpose(1, 2)
        p = ((q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1]) + bias).softmax(-1)
        h = h + g * a.o_proj((p.to(v.dtype) @ v).transpose(1, 2).flatten(2))
        masses.append((p.mean((0, 1)) @ group_cols).sum(0))  # summed over queries
        x, g = layer.mlp_adaln(h, layer.mlp_adaln.modulation(cond))
        h = h + g * layer.mlp(x)
    h, _ = m.final_adaln(h, m.final_adaln.modulation(cond))
    return m.head(h), torch.stack(masses)


@torch.no_grad()
def score(m, E, W, s, arm, image_entries, rms, chunk=32):
    """Teacher-forced drafting from every answer position. Returns matches
    (anchors, K), validity, cross-attention mass per layer and group, and the drafts."""
    ids, P, image, K, dev = s["ids"], s["P"], s["image"], m.config.block_size, E.device
    L = ids.shape[0]
    feats = s["feats"]
    if arm["rms"]:
        feats = feats.clone()
        feats[0, image] *= rms.to(feats.dtype)
    visible = torch.ones(L, dtype=torch.bool, device=dev) if arm["image_feat"] else ~image
    positions = torch.arange(L, device=dev)
    kv_feat = context_kv(m, feats, positions[None])
    n_img = 0
    if arm["map"]:
        img_pos = image.nonzero()[:, 0]
        kv_img, n_img = anchor_kv(m, image_entries[None], img_pos[None]), len(img_pos)
        beta = -math.log(n_img / 32) if arm["beta"] == "auto" else float(arm["beta"])
    blank = state_inputs(m, torch.zeros(1, 1, W.shape[0], device=dev), torch.zeros(1, 1, device=dev), E)
    matches, valids, preds, mass = [], [], [], 0
    for A in torch.arange(P, L - 1, device=dev).split(chunk):
        n = len(A)
        pos = A[:, None] + torch.arange(1, K + 1, device=dev)
        valid = pos < L
        y = ids[pos.clamp(max=L - 1)]
        kv_anchor = anchor_kv(m, E[ids[A]][None], A[None])
        keys = [kv_feat, kv_anchor] + ([kv_img] if n_img else [])
        kv = [tuple(torch.cat([part[i][j] for part in keys], 2) for j in range(2)) for i in range(len(m.layers))]
        bias = torch.full((n, L + n + n_img), float("-inf"), device=dev)
        bias[:, :L].masked_fill_((positions[None] < A[:, None]) & visible, 0)
        bias[:, L:L + n].masked_fill_(torch.eye(n, dtype=torch.bool, device=dev), 0)
        if n_img:
            bias[:, L + n:] = beta
        bias = bias.repeat_interleave(K, 0)[None, None]
        block = torch.arange(n, device=dev).repeat_interleave(K)
        self_mask = (block[:, None] == block[None])[None, None]
        cols = torch.zeros(L + n + n_img, len(GROUPS), device=dev)
        cols[L:L + n, 0] = 1
        cols[:L, 1], cols[:L, 2] = (~image).float(), image.float()
        cols[L + n:, 3] = 1
        t = torch.zeros(1, n * K, device=dev)
        out, layer_mass = run_diag(m, blank.expand(1, n * K, -1), t, pos.flatten()[None], kv, self_mask, bias, cols)
        pred = F.linear(out.to(W.dtype), W).argmax(-1).view(n, K)
        matches.append(pred == y), valids.append(valid), preds.append(pred)
        mass = mass + layer_mass
    return torch.cat(matches), torch.cat(valids), mass / ((L - 1 - P) * K), torch.cat(preds)


def arms_for(variant, maps, betas):
    arm = lambda name, image_feat, rms=False, map_=None, beta=None: dict(
        name=name, image_feat=image_feat, rms=rms, map=map_, beta=beta)
    trained = variant == "vision"
    out = [arm("base", trained)]
    out += [arm("feat", True), arm("feat-rms", True, True)] if not trained else [arm("feat-rms", True, True)]
    for mp in maps:
        for b in betas:
            out.append(arm(f"emb:{mp}/b{b}", trained, map_=mp, beta=b))
            if trained:
                out.append(arm(f"replace:{mp}/b{b}", False, map_=mp, beta=b))
    return out


@torch.no_grad()
def main():
    args = parse_args()
    if args.datasets_dir:
        benchmarks = em.find_benchmarks(args.datasets_dir, args.benchmarks)
    else:
        benchmarks = {os.path.splitext(os.path.basename(f))[0]: ([f], os.path.dirname(f)) for f in args.data_file}
    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    processor = AutoProcessor.from_pretrained(args.base_model_path)
    target = LlavaNextForConditionalGeneration.from_pretrained(
        args.base_model_path, dtype=dtype, device_map=args.device).eval()
    E, W = target.get_input_embeddings().weight, target.get_output_embeddings().weight
    drafters = {}
    for ckpt in args.ckpt:
        m = FlashMapDraftModel.from_pretrained(ckpt, dtype=dtype).to(args.device).eval()
        m.check_target(target)
        drafters[os.path.basename(ckpt.rstrip("/"))] = m
    any_m = next(iter(drafters.values()))
    layer_ids, H = list(any_m.config.target_layer_ids), E.shape[1]
    for mp in args.maps:
        if mp.startswith("verb") and int(mp[4:]) not in layer_ids:
            raise SystemExit(f"{mp}: layer must be one of the drafter's target layers {layer_ids}")

    rows = {}
    for name, (files, folder) in benchmarks.items():
        ds = em.load_samples(files, args.skip + args.num_samples + args.calib)
        r = list(range(args.skip, len(ds)))
        rows[name] = (ds, folder, r[:args.num_samples], r[args.num_samples:])
        print(f"{name}: {len(rows[name][2])} dev, {len(rows[name][3])} calibration rows", flush=True)
        if len(r) < args.num_samples + args.calib:
            print(f"  warning: {name} has {len(ds)} rows, fewer than --skip + --num-samples + --calib", flush=True)

    # Word-embedding statistics, weighted by how often each token was a training anchor.
    counts = Counter()
    if os.path.exists(args.anchor_data):
        for line in open(args.anchor_data):
            counts.update(json.loads(line)["response_ids"])
    w = torch.zeros(E.shape[0], dtype=torch.float64, device=args.device)
    if counts:
        w[list(counts)] = torch.tensor(list(counts.values()), dtype=torch.float64, device=args.device)
    else:
        w += 1
    w /= w.sum()
    used = w.nonzero()[:, 0]
    mu_t, C_t = weighted_stats(E[used], w[used])
    word_norm = (w[used] @ E[used].double().norm(dim=-1)).item()
    E_unit = F.normalize(E.float(), dim=-1)

    # Calibration: image-embedding moments and feature scales at image vs text positions.
    img_m, chunk_rms = Moments(), torch.zeros(2, len(layer_ids), device=args.device, dtype=torch.float64)
    for name, (ds, folder, _, calib) in rows.items():
        for i in calib:
            s = extract(target, processor, any_m, ds[i], folder, args)
            img_m.add(s["embeds"])
            f = s["feats"][0].double().view(-1, len(layer_ids), H)
            chunk_rms[0] += f[~s["image"]].square().mean((0, 2))
            chunk_rms[1] += f[s["image"]].square().mean((0, 2))
    mu_v, C_v = img_m.get()
    ot = gaussian_ot(mu_v, C_v, mu_t, C_t, args.shrink)
    rms = (chunk_rms[0] / chunk_rms[1]).sqrt().repeat_interleave(H)
    print("image/text feature RMS per target layer:", dict(zip(layer_ids, (1 / (chunk_rms[0] / chunk_rms[1]).sqrt()).tolist())))

    # Word-embedding anchor entries inside each drafter, for the Frechet distance.
    anchor_stats = {}
    for name, m in drafters.items():
        a = m.anchor_norm(m.anchor_proj(E[used].to(m.dtype)))
        anchor_stats[name] = weighted_stats(a, w[used])

    arms = {name: arms_for(m.config.variant, args.maps, args.betas) for name, m in drafters.items()}
    results = {name: {a["name"]: {"match": [], "valid": [], "dep": [], "mass": 0, "bench": []} for a in arms[name]}
               for name in drafters}
    geometry = {mp: {"norm_ratio": [], "cos_mean": [], "cos_nearest": [],
                     **{name: Moments() for name in drafters}} for mp in args.maps}
    words = {mp: Counter() for mp in args.maps if mp.startswith("verb")}

    for bench, (ds, folder, dev, _) in rows.items():
        for count, i in enumerate(dev):
            s = extract(target, processor, any_m, ds[i], folder, args)
            img = s["image"]
            entries = {}
            for mp in args.maps:
                if mp == "raw":
                    e = s["embeds"]
                elif mp == "norm":
                    e = s["embeds"] * (word_norm / s["embeds"].float().norm(dim=-1, keepdim=True)).to(E.dtype)
                elif mp == "ot":
                    e = ot(s["embeds"])
                else:
                    k = layer_ids.index(int(mp[4:]))
                    e = verbalise(target, W, E, s["feats"][0, img, k * H:(k + 1) * H], args.topk,
                                  words[mp] if count < 2 else None)
                entries[mp] = e
                g = geometry[mp]
                ef = e.float()
                g["norm_ratio"].append((ef.norm(dim=-1).mean() / word_norm).item())
                g["cos_mean"].append(F.cosine_similarity(ef, mu_t.float()[None]).mean().item())
                sample = ef[torch.randperm(len(ef), device=ef.device)[:256]]
                g["cos_nearest"].append((F.normalize(sample, dim=-1) @ E_unit.T).max(-1).values.mean().item())
                for name, m in drafters.items():
                    g[name].add(m.anchor_norm(m.anchor_proj(e.to(m.dtype))))
            for name, m in drafters.items():
                for arm in arms[name]:
                    match, valid, mass, _ = score(m, E, W, s, arm, entries.get(arm["map"]), rms)
                    r = results[name][arm["name"]]
                    r["match"].append(match.cpu()), r["valid"].append(valid.cpu())
                    r["dep"].append(s["dep"][1:1 + len(match)].cpu())  # anchor j's first draft is answer token j + 1
                    r["mass"] = r["mass"] + mass.cpu()
                    r["bench"] += [bench] * len(match)
            print(f"{bench} {count + 1}/{len(dev)}", flush=True)

    summary = {"config": vars(args), "drafters": {}, "geometry": {}}
    for name in drafters:
        table = {}
        for arm_name, r in results[name].items():
            match, valid, dep = torch.cat(r["match"]), torch.cat(r["valid"]), torch.cat(r["dep"])
            run_len = (match & valid).long().cumprod(1).sum(1).float()
            slot = ((match & valid).sum(0) / valid.sum(0).clamp_min(1)).tolist()
            q = torch.quantile(dep, torch.tensor([0.25, 0.5, 0.75]))
            quart = torch.bucketize(dep, q)
            by_q = [match[quart == j, 0].float().mean().item() for j in range(4)]
            bench = {b: 1 + run_len[torch.tensor([x == b for x in r["bench"]])].mean().item()
                     for b in dict.fromkeys(r["bench"])}
            mass = r["mass"] / len(r["match"])
            table[arm_name] = {"tau_offline": 1 + run_len.mean().item(), "slot_acc": slot,
                               "slot1_acc_by_dependence_quartile": by_q, "tau_offline_by_benchmark": bench,
                               "attention_mass": {g: mass[:, j].tolist() for j, g in enumerate(GROUPS)}}
        summary["drafters"][name] = table
    for mp, g in geometry.items():
        out = {k: sum(g[k]) / len(g[k]) for k in ("norm_ratio", "cos_mean", "cos_nearest")}
        for name in drafters:
            out[f"frechet_to_word_anchors/{name}"] = frechet(*g[name].get(), *anchor_stats[name])
        summary["geometry"][mp] = out
    summary["verbalised_words"] = {mp: [(processor.tokenizer.decode([t]), c) for t, c in cnt.most_common(30)]
                                   for mp, cnt in words.items()}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'map':<8}{'norm/word':>11}{'cos mean':>10}{'cos near':>10}" +
          "".join(f"{'FD ' + n[:14]:>20}" for n in drafters))
    for mp, g in summary["geometry"].items():
        print(f"{mp:<8}{g['norm_ratio']:>11.2f}{g['cos_mean']:>10.3f}{g['cos_nearest']:>10.3f}" +
              "".join(f"{g[f'frechet_to_word_anchors/{n}']:>20.1f}" for n in drafters))
    for name, table in summary["drafters"].items():
        print(f"\n{name}\n{'arm':<22}{'tau':>7}{'slot1':>7}{'Q1':>7}{'Q4':>7}   last-layer attention "
              + "/".join(GROUPS))
        for arm_name, r in table.items():
            q = r["slot1_acc_by_dependence_quartile"]
            last = [r["attention_mass"][g][-1] for g in GROUPS]
            print(f"{arm_name:<22}{r['tau_offline']:>7.2f}{r['slot_acc'][0]:>7.2f}{q[0]:>7.2f}{q[3]:>7.2f}   "
                  + " ".join(f"{x:.2f}" for x in last))
    for mp, ws in summary["verbalised_words"].items():
        print(f"\n{mp} top words:", ", ".join(f"{w!r}" for w, _ in ws[:20]))


if __name__ == "__main__":
    main()
