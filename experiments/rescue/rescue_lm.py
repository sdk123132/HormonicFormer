"""Rescue experiment 001: causal CGL field mixer vs causal attention on char-level LM.

Arms
  attn      : causal Transformer (abs pos emb) baseline
  attn_cgl  : Transformer + causal CGL field residual branch
  attn_conv : Transformer + causal depthwise-conv branch (cheap local-mixing control)
  attn_conv_pm : same as attn_conv but two-layer pointwise MLP, params matched to attn_cgl
  conv_pm   : attention-free conv, params matched to cgl
  cgl_dil   : attention-free CGL with dilated causal diffusion (strides 1..128, full 256 reach)
  conv_dil_pm : attention-free dilated causal conv over offsets {0,1,2,...,128} + 2-layer MLP
  gla_pm    : attention-free gated linear attention / Hebbian fast weights, param-matched control
  gla_cgl   : same, with CGL field modulating decay, q/k phase and output amplitude
  cgl       : attention-free; causal CGL field mixer is the only token mixer
  conv      : attention-free; causal depthwise conv is the only token mixer

Design notes
  - Every arm is strictly causal (attention masked; conv pads left; CGL diffusion uses
    only psi_{i-1} -> psi_i, i.e. upwind causal stencil).
  - The CGL branch follows the original v6.1 block: complex field psi, cubic reaction
    (alpha - |psi|^2)psi + i(omega - beta|psi|^2)psi, diffusion along the sequence,
    additive input drive F_i = W_in h_i, several integration micro-steps.
  - CPU threads pinned to 2 so background jobs on the same machine are not disturbed.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_chars(path, val_frac=0.05):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(len(data) * (1.0 - val_frac))
    return data[:n], data[n:], len(chars)


def make_eval_batches(val, seq, n_windows=48, bs=16):
    windows = []
    for k in range(n_windows):
        s = k * seq
        if s + seq + 1 > len(val):
            break
        windows.append(val[s:s + seq + 1])
    chunk = torch.stack(windows)  # (N, seq+1)
    batches = []
    for i in range(0, chunk.shape[0], bs):
        c = chunk[i:i + bs]
        batches.append((c[:, :-1].contiguous(), c[:, 1:].contiguous()))
    return batches


# ----------------------------------------------------------------------------- model pieces
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.dh = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, S, self.h, self.dh).transpose(1, 2)
        k = k.view(B, S, self.h, self.dh).transpose(1, 2)
        v = v.view(B, S, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.proj(y)


class CausalConvMixer(nn.Module):
    """Depthwise causal conv + pointwise linear: local-mixing baseline.

    hidden=0 -> single linear (cheap conv); hidden=2 -> two-layer pointwise MLP whose
    parameter count matches CausalCGLMixer (param-matched control conv_pm).
    """

    def __init__(self, d, k=9, hidden=0):
        super().__init__()
        self.k = k
        self.hidden = hidden
        self.dw = nn.Conv1d(d, d, kernel_size=k, groups=d)
        if hidden:
            self.pw1 = nn.Linear(d, hidden * d)
            self.pw2 = nn.Linear(hidden * d, d, bias=False)
            nn.init.normal_(self.pw2.weight, std=0.02)
        else:
            self.pw = nn.Linear(d, d, bias=False)
            nn.init.normal_(self.pw.weight, std=0.02)

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        y = self.dw(y).transpose(1, 2)
        if self.hidden:
            return self.pw2(F.gelu(self.pw1(F.gelu(y))))
        return self.pw(F.gelu(y))


class CausalCGLMixer(nn.Module):
    """Causal Complex Ginzburg-Landau field mixer.

    Complex field psi_i in C^d on each position. Each macro-step:
      1) causal upwind diffusion:  psi_i <- psi_i + a_c * (psi_{i-1} - psi_i)
      2) CGL reaction (dt=0.25):   dpsi/dt = (alpha - |psi|^2) psi
                                             + i (omega - beta |psi|^2) psi
      3) input drive:              psi_i <- psi_i + dt * g * F_i,  F = W_in h
    Per-channel a_c = sigmoid(log_D) spans slow..fast diffusion (multi-scale memory),
    omega is a learned rotation (phase precession), amplitude saturates after reaction.
    Output: W_out [Re psi, Im psi].
    """

    def __init__(self, d, n_steps=8, dt=0.25, dilated=False):
        super().__init__()
        self.d = d
        self.n_steps = n_steps
        self.dt = dt
        self.dilated = dilated
        self.w_in = nn.Linear(d, 2 * d)
        self.w_out = nn.Linear(2 * d, d, bias=False)
        if dilated:
            self.log_D = nn.Parameter(torch.linspace(-2.0, 2.0, d))
        else:
            self.log_D = nn.Parameter(torch.linspace(-4.0, 1.0, d))
        self.omega = nn.Parameter(torch.randn(d) * 0.5)
        self.log_alpha = nn.Parameter(torch.full((d,), 0.5413))  # softplus -> ~1.0
        self.beta = nn.Parameter(torch.zeros(d))
        self.log_gain = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.w_out.weight, std=0.02)

    def forward(self, x):
        return self.evolve(x)[0]

    def evolve(self, x):
        B, S, d = x.shape
        F_in = self.w_in(x).view(B, S, d, 2)
        psi = torch.zeros_like(F_in)
        a = torch.sigmoid(self.log_D)
        a4 = a.view(1, 1, d, 1)
        alpha = F.softplus(self.log_alpha).view(1, 1, d)
        gain = torch.sigmoid(self.log_gain).view(1, 1, d, 1)
        omega = self.omega.view(1, 1, d)
        beta = self.beta.view(1, 1, d)
        dt = self.dt
        for k in range(self.n_steps):
            stride = (1 << k) if self.dilated else 1
            if stride < S:
                prev = torch.cat([torch.zeros_like(psi[:, :stride]), psi[:, :-stride]], dim=1)
            else:
                prev = torch.zeros_like(psi)
            psi = psi + a4 * (prev - psi)
            re, im = psi[..., 0], psi[..., 1]
            s = re * re + im * im
            rot = omega - beta * s
            dr = (alpha - s) * re - rot * im
            di = (alpha - s) * im + rot * re
            psi = torch.stack([re + dt * dr, im + dt * di], dim=-1)
            psi = psi + dt * gain * F_in
        return self.w_out(psi.reshape(B, S, 2 * d)), psi


class CausalDilatedConvMixer(nn.Module):
    """Causal conv with taps at offsets {0,1,2,4,...,128} (same reach as cgl_dil)
    followed by a two-layer pointwise MLP (params matched to CausalCGLMixer)."""

    def __init__(self, d, offsets=(0, 1, 2, 4, 8, 16, 32, 64, 128), hidden=2):
        super().__init__()
        self.offsets = offsets
        self.taps = nn.Parameter(torch.randn(d, len(offsets)) * 0.02)
        self.pw1 = nn.Linear(d, hidden * d)
        self.pw2 = nn.Linear(hidden * d, d, bias=False)
        nn.init.normal_(self.pw2.weight, std=0.02)

    def forward(self, x):
        B, S, D = x.shape
        y = torch.zeros_like(x)
        for k, o in enumerate(self.offsets):
            w = self.taps[:, k].view(1, 1, D)
            if o == 0:
                y = y + x * w
            elif o < S:
                y = torch.cat([y[:, :o], y[:, o:] + x[:, :S - o] * w], dim=1)
        return self.pw2(F.gelu(self.pw1(F.gelu(y))))


class CausalGatedLinearAttn(nn.Module):
    """Hebbian fast-weight memory with causal data-dependent decay (chunk-parallel).

    State (per head):  M_t = lam_t * M_{t-1} + phi(k_t) outer phi(v_t)
                       z_t = lam_t * z_{t-1} + phi(k_t)
                       y_t = (phi(q_t) @ M_t) / (phi(q_t) . z_t)
    lam_t = sigmoid(W_decay h_t) is a learned forget gate ("Hebbian decay").
    phi = elu + 1 keeps the normaliser positive.

    use_cgl=True: a CausalCGLMixer field modulates the memory:
      - decay logits += field_decay(y_field)
      - q, k are phase-rotated per head by the field phase angle
      - output is scaled by sigmoid(1 + field_amp(y_field))
    use_cgl=False: parameter-matched control (extra 2-layer pointwise MLP instead).
    """

    def __init__(self, d, n_heads=4, chunk=64, use_cgl=False, gate=False):
        super().__init__()
        self.h = n_heads
        self.dh = d // n_heads
        self.chunk = chunk
        self.use_cgl = use_cgl
        self.gate = gate
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.w_out = nn.Linear(d, d, bias=False)
        self.w_decay = nn.Linear(d, n_heads)
        nn.init.constant_(self.w_decay.bias, 2.0)
        self.register_buffer("decay_offset", torch.zeros(()))
        nn.init.normal_(self.w_out.weight, std=0.02)
        if use_cgl:
            self.field = CausalCGLMixer(d)
            self.field_decay = nn.Linear(d, n_heads)
            self.field_amp = nn.Linear(d, d)
            nn.init.zeros_(self.field_amp.bias)
        else:
            self.extra1 = nn.Linear(d, 2 * d)
            self.extra2 = nn.Linear(2 * d, d, bias=False)
            nn.init.normal_(self.extra2.weight, std=0.02)
            if gate:
                self.extra_gate = nn.Linear(d, d)
                nn.init.zeros_(self.extra_gate.bias)

    def _rotate(self, t, cos, sin):
        # t: (B, S, H, dh); cos/sin: (B, S, H, 1)
        t1, t2 = t[..., 0::2], t[..., 1::2]
        return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1).flatten(-2)

    def forward(self, x):
        B, S, D = x.shape
        H, dh, C = self.h, self.dh, self.chunk
        y_field = psi = None
        if self.use_cgl:
            y_field, psi = self.field.evolve(x)
        qkv = self.w_qkv(x).view(B, S, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        decay_logits = self.w_decay(x) + self.decay_offset
        if self.use_cgl:
            decay_logits = decay_logits + self.field_decay(y_field)
            pr = psi[..., 0].view(B, S, H, dh).mean(-1)
            pi = psi[..., 1].view(B, S, H, dh).mean(-1)
            theta = torch.atan2(pi, pr)
            cos = torch.cos(theta)[..., None]
            sin = torch.sin(theta)[..., None]
            q = self._rotate(q, cos, sin)
            k = self._rotate(k, cos, sin)
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        log_lam = F.logsigmoid(decay_logits)  # (B,S,H) <= 0

        NC = S // C
        q = q.view(B, NC, C, H, dh).permute(0, 1, 3, 2, 4)  # (B,NC,H,C,dh)
        k = k.view(B, NC, C, H, dh).permute(0, 1, 3, 2, 4)
        v = v.view(B, NC, C, H, dh).permute(0, 1, 3, 2, 4)
        G = log_lam.view(B, NC, C, H).permute(0, 1, 3, 2).cumsum(-1)  # (B,NC,H,C)
        mask = torch.triu(torch.ones(C, C, device=x.device, dtype=torch.bool), diagonal=1)
        W = (G[..., :, None] - G[..., None, :]).masked_fill(mask, float("-inf")).exp()
        scale = 1.0 / math.sqrt(dh)
        att = (q @ k.transpose(-1, -2)) * scale * W     # (B,NC,H,C,C)
        y_intra = att @ v                               # (B,NC,H,C,dh)
        z_intra = W @ k                                 # (B,NC,H,C,dh)
        expG = G.exp()
        y = torch.empty_like(y_intra)
        M = x.new_zeros(B, H, dh, dh)
        zprev = x.new_zeros(B, H, dh)
        for c in range(NC):
            qc = q[:, c] * expG[:, c, :, :, None]
            kc, vc, Gc = k[:, c], v[:, c], G[:, c]
            y_inter = torch.einsum("bhck,bhkv->bhcv", qc, M) * scale
            denom = (qc * zprev[:, :, None, :]).sum(-1) + (q[:, c] * z_intra[:, c]).sum(-1)
            y[:, c] = (y_intra[:, c] + y_inter) / denom.clamp_min(1e-6).unsqueeze(-1)
            g_last = Gc[:, :, -1].exp()                  # (B,H)
            d = (Gc[:, :, -1:] - Gc).exp()               # (B,H,C)
            kd = kc * d[..., None]
            M = M * g_last[..., None, None] + torch.einsum("bhck,bhcv->bhkv", kd, vc)
            zprev = zprev * g_last[..., None] + kd.sum(dim=2)
        y = y.permute(0, 1, 3, 2, 4).reshape(B, S, H, dh).reshape(B, S, D)
        y = self.w_out(y)
        if self.use_cgl:
            return y * torch.sigmoid(self.field_amp(y_field) + 1.0)
        y = self.extra2(F.gelu(self.extra1(y)))
        if self.gate:
            y = y * torch.sigmoid(self.extra_gate(x) + 1.0)
        return y


class Block(nn.Module):
    def __init__(self, d, n_heads, arm):
        super().__init__()
        self.norm_b = nn.LayerNorm(d)
        self.norm_m = nn.LayerNorm(d)
        self.norm_f = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads) if arm in ("attn", "attn_cgl", "attn_conv", "attn_conv_pm") else None
        self.linear_mixer = None
        if arm == "gla_pm":
            self.linear_mixer = CausalGatedLinearAttn(d, n_heads, use_cgl=False)
        elif arm == "gla_pm2":
            self.linear_mixer = CausalGatedLinearAttn(d, n_heads, use_cgl=False, gate=True)
        elif arm == "gla_cgl":
            self.linear_mixer = CausalGatedLinearAttn(d, n_heads, use_cgl=True)
        self.branch = None
        if arm in ("cgl", "attn_cgl"):
            self.branch = CausalCGLMixer(d)
        elif arm == "cgl_dil":
            self.branch = CausalCGLMixer(d, dilated=True)
        elif arm in ("conv", "attn_conv"):
            self.branch = CausalConvMixer(d, hidden=0)
        elif arm in ("conv_pm", "attn_conv_pm"):
            self.branch = CausalConvMixer(d, hidden=2)
        elif arm == "conv_dil_pm":
            self.branch = CausalDilatedConvMixer(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        if self.branch is not None:
            x = x + self.branch(self.norm_b(x))
        if self.attn is not None:
            x = x + self.attn(self.norm_m(x))
        if self.linear_mixer is not None:
            x = x + self.linear_mixer(self.norm_m(x))
        x = x + self.ffn(self.norm_f(x))
        return x


class CharLM(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, arm, seq_len, dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d, n_heads, arm) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, idx):
        B, S = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(S, device=idx.device))[None]
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.lnf(x))


# ----------------------------------------------------------------------------- train / eval
def evaluate(model, batches):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in batches:
            xb, yb = xb.to(DEV), yb.to(DEV)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            tot += loss.item() * yb.numel()
            n += yb.numel()
    model.train()
    avg = tot / n
    return avg, math.exp(min(avg, 20.0))


def train_one(arm, seed, args, train, val, vocab):
    torch.manual_seed(seed)
    random.seed(seed)
    model = CharLM(vocab, args.d, args.layers, args.heads, arm, args.seq).to(DEV)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd,
                            betas=(0.9, 0.95))
    eval_batches = [(x.to(DEV), y.to(DEV)) for x, y in make_eval_batches(val, args.seq)]
    n = len(train) - args.seq - 2

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    history = []
    t0 = time.time()
    tox = 0
    loss_acc = 0.0
    n_acc = 0
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_at(step)
        starts = torch.randint(0, n, (args.bs,))
        idx = starts[:, None] + torch.arange(args.seq + 1)[None, :]
        chunk = train[idx]
        xb = chunk[:, :-1].to(DEV, non_blocking=True)
        yb = chunk[:, 1:].to(DEV, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_acc += loss.item()
        n_acc += 1
        tox += yb.numel()
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            vl, vp = evaluate(model, eval_batches)
            history.append({"step": step + 1, "train_loss": loss_acc / n_acc,
                            "val_loss": vl, "val_ppl": vp,
                            "elapsed": time.time() - t0})
            print("[%s s%d] step %4d | train %.4f | val %.4f | val_ppl %.3f | %.1fs"
                  % (arm, seed, step + 1, loss_acc / n_acc, vl, vp, time.time() - t0), flush=True)
            loss_acc, n_acc = 0.0, 0
    elapsed = time.time() - t0
    res = {"arm": arm, "seed": seed, "params": nparams, "steps": args.steps,
           "d": args.d, "layers": args.layers, "heads": args.heads, "bs": args.bs,
           "seq": args.seq, "lr": args.lr, "elapsed_s": round(elapsed, 2),
           "tok_per_s": int(tox / max(elapsed, 1e-9)), "history": history}
    print("DONE %s seed %d params %d final_ppl %.3f" % (arm, seed, nparams, history[-1]["val_ppl"]), flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="attn,attn_cgl,attn_conv,cgl,conv")
    p.add_argument("--seeds", default="0")
    p.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "data", "tinyshakespeare.txt"))
    p.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "runs"))
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tag", default="pilot")
    p.add_argument("--resume", action="store_true", help="skip (arm,seed) pairs already in results json")
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    res_path = os.path.join(args.outdir, "results_%s.json" % args.tag)
    results = []
    seen = set()
    if args.resume and os.path.exists(res_path):
        results = json.load(open(res_path, encoding="utf-8"))
        seen = {(r["arm"], r["seed"]) for r in results}
    train, val, vocab = load_chars(args.data)
    print("data: train=%d val=%d vocab=%d dev=%s threads=%d"
          % (len(train), len(val), vocab, DEV, torch.get_num_threads()), flush=True)
    for arm in args.arms.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            if (arm, seed) in seen:
                continue
            r = train_one(arm, seed, args, train, val, vocab)
            results.append(r)
            json.dump(results, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved ->", res_path, flush=True)


if __name__ == "__main__":
    main()
