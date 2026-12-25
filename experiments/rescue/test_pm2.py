import sys, torch, torch.nn.functional as F
sys.path.insert(0, r"C:\Users\MR\Desktop\论文\04_流形神经\experiments\rescue")
from rescue_lm import CharLM
dev = "cuda"
for arm in ("gla_pm2", "gla_cgl"):
    torch.manual_seed(0)
    m = CharLM(283, 128, 4, 4, arm, 256).to(dev).eval()
    npar = sum(p.numel() for p in m.parameters())
    x = torch.randint(0, 283, (4, 256), device=dev)
    x2 = x.clone(); x2[:, 100:] = torch.randint(0, 283, (4, 156), device=dev)
    with torch.no_grad():
        a = m(x); b = m(x2)
    print(arm, "params", npar, "causal_pre100_maxdiff", (a[:, :100] - b[:, :100]).abs().max().item(), "post100", (a[:, 100:] - b[:, 100:]).abs().max().item(), "finite", torch.isfinite(a).all().item())
