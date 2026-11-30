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
    cond = m.time_embed(t) + m.jump_embed(t)
    rope = rope_tables(positions, m.head_dim, m.config.rope_theta)
    h = m.x_embed(inputs)
    for layer, ctx in zip(m.layers, kv):
        x, g = layer.self_attn_adaln(h, layer.self_attn_adaln.modulation(cond))
        h = h + g * attn(layer.self_attn, x, rope, layer.self_attn.project_kv(x, rope), self_mask)
        x, g = layer.cross_attn_adaln(h, layer.cross_attn_adaln.modulation(cond))
        h = h + g * attn(layer.cross_attn, x, rope, ctx, cross_mask)
        x, g = layer.mlp_adaln(h, layer.mlp_adaln.modulation(cond))
        h = h + g * layer.mlp(x)
    h, _ = m.final_adaln(h, m.final_adaln.modulation(cond))
    return m.head(h)


@torch.no_grad()
def draft(m, ctx_kv, visible, anchor_id, a, E, W, K, steps, generator=None):
    dev, V = E.device, W.shape[0]
    pos = torch.tensor([[a]], device=dev)
    kv = cat_kv(ctx_kv, anchor_kv(m, E[anchor_id].view(1, 1, -1), pos))
    cross = torch.cat([visible, visible.new_ones(1)]).view(1, 1, 1, -1)
    positions = a + 1 + torch.arange(K, device=dev)[None]
    x = torch.randn(1, K, V, device=dev, generator=generator)
    g = grid(steps, V)
    for s, nxt in zip(g[:-1], g[1:]):
        t = torch.full((1, K), s, device=dev)
        logits = F.linear(run(m, state_inputs(m, x, t, E), t, positions, kv, None, cross).to(W.dtype), W).float()
        x = ((1 - nxt) * x + (nxt - s) * logits.softmax(-1)) / (1 - s)
    return logits.argmax(-1)
