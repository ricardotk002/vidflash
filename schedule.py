import functools

import torch

_Z = torch.linspace(-12, 20, 40001, dtype=torch.float64)
_W = torch.exp(-_Z**2 / 2) / torch.exp(-_Z**2 / 2).sum()


def p_err(t, V):
    t = torch.as_tensor(t, dtype=torch.float64)[..., None]
    c = t / (1 - t).clamp_min(1e-300)
    return 1 - (_W * torch.exp((V - 1) * torch.special.log_ndtr(_Z + c))).sum(-1)


@functools.lru_cache
def _table(V):
    t = torch.cat([torch.linspace(0, 1, 20001, dtype=torch.float64), 1 - torch.logspace(-9, 0, 20001, dtype=torch.float64)])
    t = t[t < 1].unique()
    p = torch.cat([p_err(c, V) for c in t.split(2000)])
    tau = torch.cummax(1 - p / p[0], 0).values
    return torch.cat([t, t.new_ones(1)]), torch.cat([tau, tau.new_ones(1)])


def tau(t, V):
    return 1 - p_err(t, V) / p_err(0.0, V)


def tau_inv(u, V):
    t, tau_ = (x.to(u.device) for x in _table(V))
    u64 = u.double().clamp(0, 1)
    i = torch.searchsorted(tau_, u64).clamp(1, len(t) - 1)
    lo, hi = tau_[i - 1], tau_[i]
    w = ((u64 - lo) / (hi - lo).clamp_min(1e-30)).clamp(0, 1)
    return (t[i - 1] + w * (t[i] - t[i - 1])).to(u.dtype if u.is_floating_point() else torch.float32)


def grid(n, V):
    g = tau_inv(torch.arange(n + 1, dtype=torch.float64) / n, V).tolist()
    return [0.0] + g[1:-1] + [1.0]


if __name__ == "__main__":
    for V in (151936, 32064):
        print(V, {n: [round(x, 4) for x in grid(n, V)] for n in (2, 3, 4)})
    ts = torch.linspace(0, 0.999, 200)
    taus = tau(ts, 32064)
    assert abs(taus[0]) < 1e-9 and (taus.diff() >= -1e-9).all() and tau(1 - 1e-9, 32064) > 0.999
