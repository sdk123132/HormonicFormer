"""Independent float64 implementation of the learned weights. No PyTorch needed."""

import json

import numpy as np

V, H, F, P = 50257, 8, 18, 6


def read_weights(folder):
    cfg = json.loads((folder / "config.json").read_text())["architecture"]
    with np.load(folder / "weights.npz", allow_pickle=False) as f:
        layers = {k: f[k].astype("f8") for k in f}
    return cfg, layers


def weights(x, model):
    cfg, w = model
    x = x.astype("f8")
    if not cfg["cache"]:
        x[:, :, 12:] = 0
    active = np.repeat((x[:, :, [0, 6, 12]] > 0), 2, axis=2)
    recent = active[:, 0, 5] * 0.12
    a = active * (0.08 / active.sum((1, 2), keepdims=True))
    a[:, 0, 5] += recent
    remainder = 0.92 - recent
    for d in reversed(range(1, H)):
        channel = 1 if d == H - 1 else 3
        back = np.where(active[:, d, channel], x[:, d, 5 if channel == 1 else 11], 1.0)
        a[:, d, channel] += remainder * (1 - back)
        remainder *= back
    a[:, 0, 2] += remainder
    history = np.broadcast_to(np.eye(H), (len(x), H, H))
    features = np.concatenate((x / w["scale"], history), axis=2)
    r, i = np.split(np.tanh(features @ w["inlet.weight"].T + w["inlet.bias"]), 2, axis=2)
    z = r + 1j * i

    def half(state):
        power = np.abs(state) ** 2
        return state * (1 + 0.2 * power * (1.3 - power + 0.7j))

    if cfg["mode"] == "cgl":
        z = half(z)
    if cfg["mode"] != "point":
        z = z + 0.17 * np.diff(np.pad(z, ((0, 0), (1, 1), (0, 0)), mode="edge"), n=2, axis=1)
    if cfg["mode"] == "cgl":
        z = half(z)
    out = np.concatenate([z.real, z.imag, np.abs(z) ** 2], axis=2)
    shift = out @ w["head.weight"].T + w["head.bias"]
    correction = np.exp(shift - shift.max((1, 2), keepdims=True))
    raw = a * correction
    return raw / raw.sum((1, 2), keepdims=True)


def probability(p):
    return p * (1 - 1e-6) + 1e-6 / V


def columns(path, model):
    data = np.fromfile(path, dtype="<f4")
    x = data[: H * F].reshape(1, H, F)
    p = data[H * F :].reshape(H, P, V)
    alpha = weights(x, model)[0]
    totals = p.sum(axis=2, dtype="f8")
    np.testing.assert_allclose(totals[totals > 0], 1, atol=2e-7, rtol=0)
    assert np.isfinite(p).all() and (p >= 0).all() and (totals[alpha > 0] > 0).all()
    dist = probability(alpha.ravel() @ p.reshape(-1, V))
    np.testing.assert_allclose(dist.sum(), 1, atol=2e-7, rtol=0)
    return x[0], p, dist
