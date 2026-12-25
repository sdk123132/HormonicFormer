import sys, math
sys.path.insert(0, r"C:\Users\MR\Desktop\论文\04_流形神经\experiments\rescue")
import torch, torch.nn.functional as F
from rescue_lm import CausalGatedLinearAttn

torch.manual_seed(0)
dev = "cuda"
S = 128
for C in (128, 64):
    m = CausalGatedLinearAttn(d=128, n_heads=4, chunk=C, use_cgl=False).to(dev).eval()
    x = torch.randn(4, S, 128, device=dev)
    with torch.no_grad():
        y = m(x)
        B = 4; H, dh = m.h, m.dh
        qkv = m.w_qkv(x).view(B, S, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        log_lam = F.logsigmoid(m.w_decay(x))
        q = F.elu(q) + 1.0; k = F.elu(k) + 1.0
        M = x.new_zeros(B, H, dh, dh); z = x.new_zeros(B, H, dh); ys = []
        for t in range(S):
            lam = log_lam[:, t].exp()
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            M = lam[:, :, None, None] * M + kt[..., :, None] * vt[..., None, :]
            z = lam[:, :, None] * z + kt
            num = torch.einsum("bhk,bhkv->bhv", qt, M) / math.sqrt(dh)
            den = torch.einsum("bhk,bhk->bh", qt, z).clamp_min(1e-6)
            ys.append(num / den[..., None])
        y_ref = m.w_out(torch.stack(ys, dim=1).reshape(B, S, -1))
        y_ref = m.extra2(F.gelu(m.extra1(y_ref)))
        err = (y - y_ref).abs().amax(dim=(0, 2))
        print("C=%d max=%.3e | first positions:" % (C, err.max().item()), [round(v, 5) for v in err[:4].tolist()], "around boundary:", [round(v, 5) for v in err[C-2:C+3].tolist()], "last:", round(err[-1].item(), 5))
