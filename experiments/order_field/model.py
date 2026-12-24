"""Causal language model with a complex field across the available history lengths.

For each of 8 history lengths, the field controls a normalized mixture of
6 discrete next-token distributions. Only the likelihood evaluation reads y.
"""

import math

import numpy as np
import torch
from torch import nn

V, H, F, P = 50257, 8, 18, 6
FLOOR = 1e-6
SCALE = [8, 6, 1, 1, 5, 1] * 2 + [4, 4, 1, 5, 3, 1]


def examples(path):
    raw = np.memmap(path, dtype="<f4", mode="r")
    return raw.reshape(-1, H, F + P)


def separate(z):
    return z[:, :, :F].contiguous(), z[:, :, F:].contiguous()


def smooth(prob):
    return (1.0 - FLOOR) * prob + FLOOR / V


def prior(x, cache=True):
    """Fixed interpolated KN-style weights and an active expert mask.

    Use continuation counts at lower orders and raw counts at the highest.
    The input stores the removed fraction at each order. Missing contexts
    back off entirely. The root gives its mass to continuation unigrams.
    """
    has = x[:, :, 0] > 0
    local = (x[:, :, 12] > 0) & cache
    mask = torch.stack([has] * 4 + [local] * 2, dim=-1)
    removed = torch.cat((x[:, :-1, 11], x[:, -1:, 5]), dim=1)
    removed = torch.where(has, removed, 1.0)
    back = torch.flip(torch.cumprod(torch.flip(removed[:, 1:], [1]), dim=1), [1])
    residual = torch.cat((back, torch.ones_like(back[:, :1])), dim=1)
    kn = x.new_zeros((len(x), H, P))
    kn[:, 0, 2] = residual[:, 0]
    kn[:, 1:-1, 3] = residual[:, 1:-1] * (1.0 - removed[:, 1:-1])
    kn[:, -1, 1] = 1.0 - removed[:, -1]
    return kn, mask


def initial(x, kn, mask):
    # A nonzero share for every available distribution allows the field
    # to learn mixtures outside the fixed recursion.
    a = 0.12 * mask[:, 0, 5].to(x.dtype)
    weights = (0.92 - a[:, None, None]) * kn
    weights = weights + 0.08 * mask / mask.sum((1, 2), keepdim=True)
    weights[:, 0, 5] += a
    return weights


def evolve(re, im, mode):
    """One local reaction/diffusion/reaction step with reflecting ends.

    Depth indexes suffix orders at the same prediction time. There is no
    operation across independent examples, batch time or future tokens.
    """

    def reaction(r, i):
        power = r.square() + i.square()
        gain = 1.0 + 0.20 * power * (1.3 - power)
        twist = 0.20 * 0.7 * power
        return gain * r - twist * i, gain * i + twist * r

    def diffuse(z):
        edge = 0.17 * (z[:, 1:] - z[:, :-1])
        return torch.cat(
            (
                z[:, :1] + edge[:, :1],
                z[:, 1:-1] + (edge[:, 1:] - edge[:, :-1]),
                z[:, -1:] - edge[:, -1:],
            ),
            dim=1,
        )

    if mode == "point":
        return re, im
    if mode == "diffusion":
        return diffuse(re), diffuse(im)
    if mode != "cgl":
        raise ValueError(mode)
    re, im = reaction(re, im)
    return reaction(diffuse(re), diffuse(im))


class OrderField(nn.Module):
    def __init__(self, mode="cgl", width=12, cache=True):
        super().__init__()
        self.mode = mode
        self.cache = cache
        self.width = width
        self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float32))
        self.register_buffer("length", torch.eye(H, dtype=torch.float32))
        self.inlet = nn.Linear(F + H, 2 * width)
        self.head = nn.Linear(3 * width, P)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def weights(self, features):
        x = features
        if not self.cache:
            x = x.clone()
            x[:, :, 12:] = 0
        kn, mask = prior(x, self.cache)
        base = initial(x, kn, mask)
        order = self.length.expand(len(x), -1, -1)
        v = torch.cat((x / self.scale, order), dim=-1)
        re, im = torch.tanh(self.inlet(v)).chunk(2, dim=-1)
        re, im = evolve(re, im, self.mode)
        power = re.square() + im.square()
        change = self.head(torch.cat((re, im, power), dim=-1))
        logits = torch.log(base.clamp_min(1e-18)) + change
        return logits.masked_fill(~mask, -torch.inf).flatten(1).softmax(1).reshape_as(base)

    def forward(self, features, likelihood):
        mix = self.weights(features)
        return smooth((mix * likelihood).sum(dim=(1, 2)))


def scores(model, x, p):
    kn, mask = prior(x, True)
    base = (kn * p).sum((1, 2))
    yield "unigram", smooth(p[:, 0, 0])
    yield "fixed_kn", smooth(base)
    yield "fixed_kn_recent", smooth(0.88 * base + 0.12 * p[:, 0, 5])
    yield "initial_mix", smooth((initial(x, kn, mask) * p).sum((1, 2)))
    yield model.mode, model(x, p)


@torch.no_grad()
def evaluate(model, data, batch=2048):
    result = {}
    model.eval()
    for lo in range(0, len(data), batch):
        x, p = separate(torch.from_numpy(data[lo : lo + batch].copy()))
        for key, prob in scores(model, x, p):
            if not ((prob > 0) & (prob <= 1.0 + 1e-5) & prob.isfinite()).all():
                raise ValueError(key)
            result[key] = result.get(key, 0.0) - prob.double().log().sum().item()
    return {k: math.exp(nll / len(data)) for k, nll in result.items()}
