import sys, os, time, math
sys.path.insert(0, os.path.dirname(__file__))
import torch
import torch.nn.functional as F
from rescue_lm import CausalGatedLinearAttn

torch.manual_seed(0)
dev = "cuda"

# ---- equivalence check: chunk-parallel vs naive loop ----
m = CausalGatedLinearAttn(d=128, n_heads=4, chunk=64, use_cgl=False).to(dev).eval()
x = torch.randn(8, 256, 128, device=dev)
with torch.no_grad():
    y = m(x)
    B, S, D = x.shape
    H, dh = m.h, m.dh
    qkv = m.w_qkv(x).view(B, S, 3, H, dh)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    log_lam = F.logsigmoid(m.w_decay(x))
    q = F.elu(q) + 1.0
    k = F.elu(k) + 1.0
    M = x.new_zeros(B, H, dh, dh)
    z = x.new_zeros(B, H, dh)
    ys = []
    for t in range(S):
        lam = log_lam[:, t].exp()
        kt, vt, qt = k[:, t], v[:, t], q[:, t]
        M = lam[:, :, None, None] * M + kt[..., :, None] * vt[..., None, :]
        z = lam[:, :, None] * z + kt
        num = torch.einsum("bhk,bhkv->bhv", qt, M) / math.sqrt(dh)
        den = torch.einsum("bhk,bhk->bh", qt, z).clamp_min(1e-6)
        ys.append(num / den[..., None])
    y_ref = m.w_out(torch.stack(ys, dim=1).reshape(B, S, D))
    y_ref = m.extra2(F.gelu(m.extra1(y_ref)))
print("equivalence max_abs_diff =", (y - y_ref).abs().max().item())
print("y_ref finite:", torch.isfinite(y_ref).all().item(), "y finite:", torch.isfinite(y).all().item())

# ---- causality check ----
m.train()
x2 = x.clone()
x2[:, 100:] = torch.randn_like(x2[:, 100:])
with torch.no_grad():
    ya = m(x); yb = m(x2)
print("causality max diff on positions <100 =", (ya[:, :100] - yb[:, :100]).abs().max().item())
print("max diff on positions >=100 =", (ya[:, 100:] - yb[:, 100:]).abs().max().item())

# ---- params + speed ----
for arm in ("gla_pm", "gla_cgl"):
    from rescue_lm import CharLM
    model = CharLM(283, 128, 4, 4, arm, 256).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xb = torch.randint(0, 283, (64, 256), device=dev)
    yb = torch.randint(0, 283, (64, 256), device=dev)
    # warmup
    for _ in range(2):
        loss = F.cross_entropy(model(xb).reshape(-1, 283), yb.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(5):
        loss = F.cross_entropy(model(xb).reshape(-1, 283), yb.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(arm, "params", npar, "sec/step", round((time.time() - t0) / 5, 4), "loss", round(loss.item(), 3))
