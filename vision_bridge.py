"""Vision bridge (PLAN_VISION_ENCODER.md, "The bridge, step by step"): turns the image
into extra cross-attention entries for a vidflash drafter.

    target CLIP hidden state before its top N layers (hooked during the target's own prefill)
      -> trainable copies of those N CLIP layers -> projector copy -> AnyRes packing (the
      target's pack_image_features, with a trainable image_newline copy) -> compression
      -> pre-map -> copies of the drafter's anchor_proj / anchor_norm -> + type embedding

fork_layers N counts the modules below the feature layer (vision_feature_layer -2: 23 of
CLIP-L's 24 layers) that the bridge recomputes: N = 0 forks at the projector input; N up
to the 23 used layers forks inside the encoder; N = 23 + 1 (= 24, "full CLIP") also copies
the patch embedding and pre-LayerNorm and hooks the pixels. The tiny test CLIP uses 1
layer, so N in {0, 1, 2}. At init every copy is exact: entries equal
anchor_norm(anchor_proj(projector output)), diagnose.py's emb:raw.

pool:   "none" all entries (up to 2,880 + newlines); "base" the 576 base-tile entries;
        "2x2" 2x2 mean pool of the base tile and of the unpadded AnyRes grid (one newline
        entry per pooled row). A pooled entry's position is the rounded mean of its tokens'.
premap: "raw" none; "norm" each projector output rescaled to word_norm (mean word-
        embedding norm, anchor-frequency weighted if from_target gets word_norm).
bias:   attention bias of the image entries in drafter layer l is
        -log(n / 32) + bias[l]: the "auto" term of diagnose.py, recomputed for the number of
        entries n actually written (so dropping entries keeps their total attention share
        comparable), plus a learned per-layer offset (zero init). bias_for(n) gives it.

Interface (used by eval_metrics.py / diagnose.py):

    bridge = VisionBridge.from_target(target, drafter, fork_layers=4, pool="none", premap="raw")
    bridge = VisionBridge.from_pretrained(path, target, drafter); bridge.save_pretrained(path)
    d = Drafter(drafter, E, W, K, steps, length, n_image=bridge.max_entries(inputs["image_sizes"]))
    with drafter.target_features(target) as feats, bridge.capture(target) as get:
        out = target(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
        d.write(feats(), visible)
        entries, positions = get(inputs["input_ids"])     # (1, n, hidden), (n,) long
        d.write_image(entries, positions, bridge.bias_for(entries.shape[1]))
        ...  # draft / verify / commit as before

The bridge sits on the drafter's device and dtype; batch size 1.
"""
import copy
import json
import math
import os
from contextlib import contextmanager

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers.models.llava_next.modeling_llava_next import image_size_to_num_patches

AUTO_REF = 32  # bias "auto" = -log(n / AUTO_REF), as diagnose.py


class VisionBridge(nn.Module):
    def __init__(self, target, drafter, fork_layers=4, pool="none", premap="raw", word_norm=None):
        super().__init__()
        assert pool in ("none", "base", "2x2") and premap in ("raw", "norm")
        cfg, vt = target.config, target.model.vision_tower
        assert isinstance(cfg.vision_feature_layer, int) and cfg.vision_feature_select_strategy == "default"
        n_vit = len(vt.encoder.layers)
        self.used = cfg.vision_feature_layer % (n_vit + 1)  # encoder layers below the feature
        assert 0 <= fork_layers <= self.used + 1, f"fork_layers <= {self.used + 1}"
        self.fork_layers, self.pool, self.premap = fork_layers, pool, premap
        n = min(fork_layers, self.used)
        self.layers = nn.ModuleList(copy.deepcopy(layer) for layer in vt.encoder.layers[self.used - n : self.used])
        self.embed = nn.Sequential(copy.deepcopy(vt.embeddings), copy.deepcopy(vt.pre_layrnorm)) if fork_layers > self.used else None
        self.projector = copy.deepcopy(target.model.multi_modal_projector)
        self.image_newline = nn.Parameter(target.model.image_newline.detach().clone())
        self.anchor_proj, self.anchor_norm = copy.deepcopy(drafter.anchor_proj), copy.deepcopy(drafter.anchor_norm)
        self.type_embed = nn.Parameter(torch.zeros(drafter.config.hidden_size))
        self.bias = nn.Parameter(torch.zeros(drafter.config.num_hidden_layers))
        if word_norm is None:
            word_norm = target.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
        self.register_buffer("word_norm", torch.tensor(float(word_norm)))
        for mod in self.modules():
            mod._forward_hooks.clear(), mod._forward_pre_hooks.clear()
        object.__setattr__(self, "target", target)  # not a submodule: not saved or moved
        self._layouts = {}
        self.requires_grad_(True).to(drafter.device, drafter.dtype)

    @classmethod
    def from_target(cls, target, drafter, fork_layers=4, pool="none", premap="raw", word_norm=None):
        return cls(target, drafter, fork_layers, pool, premap, word_norm)

    def config(self):
        return dict(fork_layers=self.fork_layers, pool=self.pool, premap=self.premap, word_norm=self.word_norm.item())

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "bridge_config.json"), "w") as f:
            json.dump(self.config(), f, indent=2)
        save_file({k: v.detach().contiguous() for k, v in self.state_dict().items()}, os.path.join(path, "bridge.safetensors"))

    @classmethod
    def from_pretrained(cls, path, target, drafter):
        with open(os.path.join(path, "bridge_config.json")) as f:
            bridge = cls(target, drafter, **json.load(f))
        bridge.load_state_dict(load_file(os.path.join(path, "bridge.safetensors"), device=str(drafter.device)))
        return bridge

    def bias_for(self, n):
        """Per-layer attention bias (layers,) for n image entries."""
        return self.bias - math.log(max(n, 1) / AUTO_REF)

    def max_entries(self, image_sizes):
        """Entries one image of each size yields (before keep-ratio dropping): the Drafter's n_image."""
        return max(int(self.layout(s.view(1, 2))[2]) for s in torch.as_tensor(image_sizes).view(-1, 2))

    # ---- capture -----------------------------------------------------------------

    @contextmanager
    def capture(self, target=None):
        """Hooks the target's vision forward. Yields get(input_ids) -> (entries (1, n, hidden),
        positions (n,)); get(input_ids, full=True) -> the dict of encode()."""
        target = target or self.target
        vt, store = target.model.vision_tower, {}

        def keep_out(module, args, output):
            store["x"] = output[0] if isinstance(output, tuple) else output

        def keep_pixels(module, args, kwargs):
            store["x"] = args[0] if args else kwargs["pixel_values"]

        def keep_sizes(module, args, kwargs):
            if kwargs.get("pixel_values") is not None:
                store["sizes"] = kwargs["image_sizes"]

        if self.fork_layers > self.used:
            hook = vt.register_forward_pre_hook(keep_pixels, with_kwargs=True)
        elif self.fork_layers == self.used:
            hook = vt.pre_layrnorm.register_forward_hook(keep_out)
        else:
            hook = vt.encoder.layers[self.used - self.fork_layers - 1].register_forward_hook(keep_out)
        hooks = [hook, target.model.register_forward_pre_hook(keep_sizes, with_kwargs=True)]

        def get(input_ids, full=False):
            out = self.encode(store["x"], store["sizes"], input_ids)
            return out if full else (out["entries"][None], out["positions"])

        try:
            yield get
        finally:
            for h in hooks:
                h.remove()

    # ---- forward -----------------------------------------------------------------

    def layout(self, image_sizes):
        """For one image: per packed token, the pooled entry it goes to (-1: dropped), the
        number of tiles, and the number of entries. Cached per image size."""
        key = tuple(image_sizes.view(-1).tolist())
        if key not in self._layouts:
            cfg = self.target.config
            side = cfg.vision_config.image_size // cfg.vision_config.patch_size
            tiles = image_size_to_num_patches(list(key), cfg.image_grid_pinpoints, cfg.vision_config.image_size)
            # Pack the patch indices themselves: the order the target puts the patches in.
            idx = torch.arange(tiles * side * side, dtype=torch.float32).view(tiles, side * side, 1)
            src = self.target.model.pack_image_features([idx], torch.tensor([key]), "default", torch.tensor([-1.0]))[0][0][:, 0]
            group = torch.arange(len(src))
            if self.pool == "base":
                group = torch.where(group < side * side, group, -1)
            elif self.pool == "2x2":
                keys, row, col = [], 0, 0
                for i, s in enumerate(src.tolist()):
                    if i < side * side:  # base tile, side x side, no newlines
                        keys.append(("base", i // side // 2, i % side // 2))
                    elif s < 0:  # newline: ends a row of the unpadded grid
                        keys.append(("grid", row // 2, "nl"))
                        row, col = row + 1, 0
                    else:
                        keys.append(("grid", row // 2, col // 2))
                        col += 1
                order = {}
                group = torch.tensor([order.setdefault(k, len(order)) for k in keys])
            self._layouts[key] = (group, tiles, int(group.max()) + 1)
        return self._layouts[key]

    @staticmethod
    def reduce(x, group, n):
        """Mean of the rows of x (tokens, ...) per group; group -1 rows are dropped."""
        keep = group >= 0
        g = group[keep].to(x.device)
        out = torch.zeros(n, *x.shape[1:], device=x.device, dtype=torch.float32).index_add_(0, g, x[keep].float())
        count = torch.zeros(n, device=x.device).index_add_(0, g, torch.ones_like(g, dtype=torch.float32))
        return (out / count.view(-1, *[1] * (x.dim() - 1))).to(x.dtype)

    def encode(self, x, image_sizes, input_ids):
        """Captured CLIP state (or pixels) -> dict(entries (n, hidden), positions (n,),
        pre: entries before the type embedding, group / n: the compression, from packed
        image tokens to entries)."""
        assert len(image_sizes) == 1, "batch size 1"
        x = x.to(self.word_norm.device, self.type_embed.dtype)
        if self.embed is not None:
            x = self.embed(x)
        for layer in self.layers:
            x = layer(x, None)
            x = x[0] if isinstance(x, tuple) else x
        x = self.projector(x[:, 1:])
        group, tiles, n = self.layout(image_sizes)
        assert x.shape[0] == tiles, f"{x.shape[0]} tiles captured, {tiles} expected"
        x = self.target.model.pack_image_features([x], image_sizes, "default", self.image_newline)[0][0]
        positions = (input_ids.view(-1) == self.target.config.image_token_id).nonzero()[:, 0]
        assert len(positions) == len(x), f"{len(positions)} image tokens, {len(x)} image features"
        if self.pool != "none":
            x = self.reduce(x, group, n)
            positions = self.reduce(positions.float()[:, None], group, n)[:, 0].round().long()
        if self.premap == "norm":
            x = x * (self.word_norm / x.float().norm(dim=-1, keepdim=True)).to(x.dtype)
        pre = self.anchor_norm(self.anchor_proj(x))
        return dict(entries=pre + self.type_embed, positions=positions, pre=pre, group=group, n=n)
