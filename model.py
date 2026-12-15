import torch
import torch.nn.functional as F
from flashmap import FlashMapConfig, FlashMapDraftModel
from flashmap.modeling_flashmap import FlashMapAdaLayerNorm, apply_rope, rope_tables

from schedule import grid


def make_config(target, block_size, hidden_size=2048, layers=6, heads=16, layer_ids=(1, 8, 15, 22, 29), variant="vision"):
    V, H = target.get_output_embeddings().weight.shape
    assert target.get_input_embeddings().weight.shape[0] == V
    return FlashMapConfig(
        target_model=target.config._name_or_path,
        target_hidden_size=H,
        vocab_size=V,
        target_layer_ids=layer_ids,
        block_size=block_size,
        hidden_size=hidden_size,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        intermediate_size=4 * hidden_size,
        jump_grids={str(n): grid(n, V) for n in (1, 2, 4, 8, 16)},
        variant=variant,
    )


def new_drafter(config):
    m = FlashMapDraftModel(config)
    for mod in m.modules():
        if isinstance(mod, FlashMapAdaLayerNorm):
            torch.nn.init.zeros_(mod.linear.weight)
            torch.nn.init.zeros_(mod.linear.bias)
    return m


def attn(a, x, rope, kv, mask):
    q = apply_rope(a.q_norm(a._heads(a.q_proj(x))), rope).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, *kv, attn_mask=mask)
    return a.o_proj(out.transpose(1, 2).flatten(2))


def project(m, h, positions):
    rope = rope_tables(positions, m.head_dim, m.config.rope_theta)
    return [layer.cross_attn.project_kv(h, rope) for layer in m.layers]


def context_kv(m, feats, positions):
    return project(m, m.hidden_norm(m.fc(feats.to(m.dtype))), positions)


def anchor_kv(m, embeds, positions):
    return project(m, m.anchor_norm(m.anchor_proj(embeds.to(m.dtype))), positions)


def cat_kv(a, b):
    return [(torch.cat([ka, kb], 2), torch.cat([va, vb], 2)) for (ka, va), (kb, vb) in zip(a, b)]


def state_inputs(m, x, t, E):
    post = (x.float() * (t / (1 - t).clamp_min(1e-3) ** 2)[..., None]).softmax(-1)
    return m.state_norm((post.to(E.dtype) @ E).to(m.dtype))


def run(m, inputs, t, positions, kv, self_mask, cross_mask):
    """cross_mask: one mask for every layer, or a list with one per layer."""
    cond = m.time_embed(t) + m.jump_embed(t)
    rope = rope_tables(positions, m.head_dim, m.config.rope_theta)
    h = m.x_embed(inputs)
    masks = cross_mask if isinstance(cross_mask, (list, tuple)) else [cross_mask] * len(kv)
    for layer, ctx, cross_mask in zip(m.layers, kv, masks):
        x, g = layer.self_attn_adaln(h, layer.self_attn_adaln.modulation(cond))
        h = h + g * attn(layer.self_attn, x, rope, layer.self_attn.project_kv(x, rope), self_mask)
        x, g = layer.cross_attn_adaln(h, layer.cross_attn_adaln.modulation(cond))
        h = h + g * attn(layer.cross_attn, x, rope, ctx, cross_mask)
        x, g = layer.mlp_adaln(h, layer.mlp_adaln.modulation(cond))
        h = h + g * layer.mlp(x)
    h, _ = m.final_adaln(h, m.final_adaln.modulation(cond))
    return m.head(h)


class Drafter:
    """Drafts K slots per round; verify_k <= K of them go to the target (default K), so
    each commit writes verify_k + 1 positions.

    n_image > 0 adds a tail of n_image key/value slots after `length` for image entries
    (vision_bridge.py): write_image fills it once per prompt, after write. Tail slots are
    visible to every draft, with an additive per-layer attention bias; unused ones are
    masked. With n_image = 0 drafting is unchanged."""

    @torch.no_grad()
    def __init__(self, m, E, W, K, steps, length, verify_k=None, n_image=0):
        c, dev = m.config, E.device
        self.m, self.E, self.W, self.K, self.grid = m, E, W, K, grid(steps, W.shape[0])
        self.verify_k = K if verify_k is None else verify_k
        assert 1 <= self.verify_k <= K
        self.length, self.n_image = length, n_image
        self.kv = torch.zeros(c.num_hidden_layers, 2, 1, c.num_attention_heads, length + n_image, m.head_dim, device=dev, dtype=m.dtype)
        # Additive attention bias of each tail slot, per layer; -inf = empty.
        self.tail = torch.full((c.num_hidden_layers, n_image), float("-inf"), device=dev, dtype=m.dtype)
        self.feats = torch.zeros(1, self.verify_k + 1, c.target_hidden_size * len(c.target_layer_ids), device=dev, dtype=E.dtype)
        self.visible, self.ar = torch.zeros(length, dtype=torch.bool, device=dev), torch.arange(length, device=dev)
        self.a, self.anchor = torch.zeros((), dtype=torch.long, device=dev), torch.zeros(1, dtype=torch.long, device=dev)
        self.blank = state_inputs(m, torch.zeros(1, K, W.shape[0], device=dev), torch.zeros(1, K, device=dev), E)
        self._draft_fn, self._commit_fn = self._graph(self._draft), self._graph(self._commit)

    def _graph(self, fn):
        if self.ar.device.type != "cuda":
            return fn
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        return lambda: (g.replay(), out)[1]

    def _put(self, idx, kvs):
        for kv, (k, v) in zip(self.kv, kvs):
            kv[0].index_copy_(2, idx, k), kv[1].index_copy_(2, idx, v)

    def _draft(self):
        m, K, a = self.m, self.K, self.a
        self._put(a.view(1), anchor_kv(m, self.E.index_select(0, self.anchor)[None], a.view(1, 1)))
        mask = ((self.visible | (self.ar == a)) & (self.ar <= a)).view(1, 1, 1, -1)
        if self.n_image:
            base = torch.zeros(mask.shape, device=a.device, dtype=m.dtype).masked_fill(~mask, float("-inf"))
            mask = [torch.cat([base, b.view(1, 1, 1, -1)], -1) for b in self.tail]
        kv, pos, x, inputs = [(t[0], t[1]) for t in self.kv], (a + 1 + self.ar[:K])[None], None, self.blank
        for s, nxt in zip(self.grid[:-1], self.grid[1:]):
            t = torch.full((1, K), s, device=a.device)
            if s > 0:
                inputs = state_inputs(m, x, t, self.E)
            logits = F.linear(run(m, inputs, t, pos, kv, None, mask).to(self.W.dtype), self.W).float()
            if nxt < 1:
                x = ((1 - nxt) * (torch.randn_like(logits) if x is None else x) + (nxt - s) * logits.softmax(-1)) / (1 - s)
        return logits.argmax(-1)

    def _commit(self):
        idx = self.a + self.ar[: self.verify_k + 1]
        self._put(idx, context_kv(self.m, self.feats, idx[None]))
        self.visible.index_fill_(0, idx, True)

    @torch.no_grad()
    def write(self, feats, visible):
        n = feats.shape[1]
        self._put(self.ar[:n], context_kv(self.m, feats, self.ar[:n][None]))
        self.visible[:n] = visible
        self.tail.fill_(float("-inf"))

    @torch.no_grad()
    def write_image(self, entries, positions, bias):
        """Image entries (1, n, hidden), n <= n_image, already in the drafter's space, at
        RoPE positions (n,); bias: a float, one per layer (layers,), or (layers, n)."""
        n = entries.shape[1]
        assert n <= self.n_image, f"{n} image entries, room for {self.n_image}"
        idx = self.length + torch.arange(n, device=self.kv.device)
        self._put(idx, project(self.m, entries.to(self.m.dtype), positions.view(1, -1).to(self.kv.device)))
        b = torch.as_tensor(bias, device=self.kv.device, dtype=self.tail.dtype)
        self.tail.fill_(float("-inf"))
        self.tail[:, :n] = b.reshape(-1, 1).expand(len(self.tail), n) if b.dim() < 2 else b

    @torch.no_grad()
    def draft(self, a, anchor):
        self.a.fill_(a), self.anchor.fill_(anchor)
        return self._draft_fn()

    @torch.no_grad()
    def commit(self, feats):
        self.feats.copy_(feats)
        self._commit_fn()
